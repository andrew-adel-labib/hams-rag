#!/usr/bin/env python
"""Fine-tune the bilingual embedding model (BGE-M3) for knowledge-bank retrieval.

    python scripts/train_embeddings.py --preset l4                 # target GPU
    python scripts/train_embeddings.py --preset t4 --push          # free Kaggle/Colab T4, push checkpoints
    python scripts/train_embeddings.py --preset smoke              # 2-minute pipeline check
    python scripts/train_embeddings.py --preset l4 --eval-base     # also evaluate the base model on test

Method (all configurable in configs/training_config.yaml, section `embedder`):
  * full fine-tuning of the XLM-R encoder, word-embedding matrix frozen (LoRA = ablation);
  * loss: CachedMultipleNegativesRankingLoss (InfoNCE, in-batch + hard negatives, GradCache)
    wrapped in MatryoshkaLoss (1024/512/256) so serving can truncate vectors;
  * hard negatives: designed confusers + BM25 negatives (from prepare_data) + negatives mined
    here with the BASE model (ranks range_min..range_max, relative margin, fact-id exclusion);
  * fact-aware batches: no two rows sharing a fact/positive in one batch (no false in-batch negatives);
  * model selection: macro-average validation nDCG@10 over language buckets.
Requires: sentence-transformers>=3.1, transformers, datasets, torch (GPU recommended).
"""
import argparse
import json
import logging
import random
import time
from collections import defaultdict
from pathlib import Path

import _bootstrap
import numpy as np

from hams_rag.index.chunk_store import ChunkStore
from hams_rag.text.normalize import normalize_for_dense
from hams_rag.training.common import (
    filter_kwargs,
    gpu_summary,
    last_checkpoint,
    load_training_config,
    mark_final_on_hub,
    precision_flags,
    read_jsonl,
    seed_everything,
)

log = logging.getLogger("train_embeddings")
ROOT = Path(_bootstrap.ROOT)


# ---------------------------------------------------------------------------- data
def load_corpus(store_path: Path) -> dict[str, str]:
    store = ChunkStore(store_path)
    return {c.chunk_id: normalize_for_dense(c.embedding_text()) for c in store.iter_chunks()}


def mine_negatives(model, examples: list[dict], corpus: dict[str, str], cfg: dict) -> dict[str, list[str]]:
    """Base-model mining: candidates at ranks [range_min, range_max), score < (1-margin)*positive,
    never a chunk that shares a fact with the positives. Returns query_id -> chunk ids."""
    m = cfg["mining"]
    ids = list(corpus)
    log.info("mining: encoding %d chunks and %d queries", len(ids), len(examples))
    c_emb = model.encode([corpus[i] for i in ids], batch_size=64, normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=True)
    q_emb = model.encode([normalize_for_dense(e["query"]) for e in examples], batch_size=128,
                         normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
    pos_index = {cid: i for i, cid in enumerate(ids)}
    fact_chunks = defaultdict(set)
    for e in examples:
        for f in e["fact_ids"]:
            fact_chunks[f] |= set(e["positive_chunk_ids"])
    out = {}
    for qi, e in enumerate(examples):
        scores = c_emb @ q_emb[qi]
        pos = [pos_index[c] for c in e["positive_chunk_ids"] if c in pos_index]
        if not pos:
            continue
        pos_score = float(np.max(scores[pos]))
        unsafe = set(e["positive_chunk_ids"]) | {c for f in e["fact_ids"] for c in fact_chunks[f]}
        order = np.argsort(-scores)[m["range_min"] : m["range_max"]]
        picked = [ids[j] for j in order
                  if ids[j] not in unsafe and scores[j] < (1 - m["relative_margin"]) * pos_score]
        out[e["query_id"]] = picked[: m["num_negatives"]]
    return out


def build_rows(examples, corpus, mined, n_neg, rng):
    rows, conflict = [], {}
    all_ids = list(corpus)
    for e in examples:
        pos_ids = [p for p in e["positive_chunk_ids"] if p in corpus][:2]
        if not pos_ids:
            continue
        unsafe = set(e["positive_chunk_ids"])
        negs = []
        for c in (e.get("designed_negative_chunk_ids", []) + mined.get(e["query_id"], [])
                  + e.get("bm25_negative_chunk_ids", [])):
            if c in corpus and c not in unsafe and c not in negs:
                negs.append(c)
        while len(negs) < n_neg:  # pad with random chunks (rare: tiny corpora)
            c = rng.choice(all_ids)
            if c not in unsafe and c not in negs:
                negs.append(c)
        for p in pos_ids:
            row = {"anchor": normalize_for_dense(e["query"]), "positive": corpus[p]}
            for k in range(n_neg):
                row[f"negative_{k + 1}"] = corpus[negs[k]]
            rows.append(row)
            conflict[corpus[p]] = list(set(e["fact_ids"]) | set(e["positive_chunk_ids"]))
    return rows, conflict


def load_public(paths, caps) -> dict[str, list[dict]]:
    out = {}
    for p in paths or []:
        rows = read_jsonl(ROOT / p)
        name = Path(p).stem
        if rows:
            out[name] = rows[: caps.get(name, len(rows))]
            log.info("public data %s: %d rows", name, len(out[name]))
        else:
            log.warning("public data %s not found (run scripts/download_public_data.py); skipping", p)
    return out


# ---------------------------------------------------------------------------- evaluation
def build_ir_evaluators(examples, corpus, prefix: str, truncate_dim=None):
    from sentence_transformers.evaluation import InformationRetrievalEvaluator

    by_bucket = defaultdict(list)
    for e in examples:
        if not e.get("aug_type"):
            by_bucket[e["bucket"]].append(e)
    evaluators = {}
    for bucket, exs in sorted(by_bucket.items()):
        queries = {e["query_id"]: normalize_for_dense(e["query"]) for e in exs}
        relevant = {e["query_id"]: set(e["positive_chunk_ids"]) for e in exs}
        kwargs = dict(queries=queries, corpus=corpus, relevant_docs=relevant, name=f"{prefix}_{bucket}",
                      show_progress_bar=False, batch_size=64, mrr_at_k=[10], ndcg_at_k=[10],
                      accuracy_at_k=[1, 5, 10, 20], precision_recall_at_k=[1, 5, 10, 20], map_at_k=[10],
                      truncate_dim=truncate_dim)
        evaluators[bucket] = InformationRetrievalEvaluator(**filter_kwargs(InformationRetrievalEvaluator, kwargs))
    return evaluators


def make_macro_evaluator(evaluators: dict):
    from sentence_transformers.evaluation import SentenceEvaluator

    class MacroIREvaluator(SentenceEvaluator):
        """Macro-average nDCG@10 over buckets, so the large Arabic bucket cannot hide a
        cross-lingual regression. Primary metric for checkpoint selection."""

        def __init__(self):
            super().__init__()
            self.primary_metric = "macro_ndcg@10"

        def __call__(self, model, output_path=None, epoch=-1, steps=-1):
            out, nd = {}, []
            for ev in evaluators.values():
                res = ev(model, output_path=output_path, epoch=epoch, steps=steps)
                out.update(res)
                nd += [v for k, v in res.items() if k.endswith("ndcg@10")][:1]
            out["macro_ndcg@10"] = float(np.mean(nd)) if nd else 0.0
            return out

    return MacroIREvaluator()


# ---------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/training_config.yaml")
    ap.add_argument("--preset", default=None, help="t4 | l4 | smoke")
    ap.add_argument("--chunk-store", default="data/prep_index/kb.sqlite")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--push", action="store_true", help="push checkpoints + final model to the HF Hub")
    ap.add_argument("--eval-base", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import torch
    from datasets import Dataset, DatasetDict
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers import losses as st_losses
    from sentence_transformers.training_args import BatchSamplers, MultiDatasetBatchSamplers
    from transformers import EarlyStoppingCallback

    from hams_rag.training.samplers import FactAwareBatchSampler

    cfg = load_training_config(ROOT / args.config, "embedder", args.preset)
    seed_everything(cfg["seed"])
    rng = random.Random(cfg["seed"])
    log.info("hardware: %s | preset=%s", gpu_summary(), args.preset)
    smoke = args.preset == "smoke"

    corpus = load_corpus(ROOT / args.chunk_store)
    train = read_jsonl(ROOT / args.data_dir / "train.jsonl")
    val = read_jsonl(ROOT / args.data_dir / "validation.jsonl")
    test = read_jsonl(ROOT / args.data_dir / "test.jsonl")
    if smoke:
        train, val = train[:64], val[:20]
    log.info("corpus=%d chunks train=%d val=%d test=%d", len(corpus), len(train), len(val), len(test))

    model = SentenceTransformer(cfg["base_model"])
    model.max_seq_length = cfg["max_seq_length"]

    mined = {}
    if cfg.get("mine_hard_negatives"):
        t0 = time.time()
        mined = mine_negatives(model, train, corpus, cfg)
        log.info("mined negatives for %d queries in %.0fs", len(mined), time.time() - t0)

    rows, conflict = build_rows(train, corpus, mined, cfg["num_hard_negatives"], rng)
    datasets = {"kb": Dataset.from_list(rows)}
    for name, prow in load_public(cfg.get("public_data"), cfg.get("public_max_rows", {})).items():
        datasets[name] = Dataset.from_list([{"anchor": normalize_for_dense(r["anchor"]),
                                             "positive": normalize_for_dense(r["positive"]),
                                             "negative_1": normalize_for_dense(r["negative"])} for r in prow])
    train_ds = datasets["kb"] if len(datasets) == 1 else DatasetDict(datasets)
    log.info("training rows: %s", {k: len(v) for k, v in datasets.items()})

    # ------------------------------------------------------------------ model surgery
    if cfg.get("freeze_word_embeddings"):
        model[0].auto_model.embeddings.word_embeddings.weight.requires_grad_(False)
    if cfg.get("method") == "lora":
        from peft import LoraConfig, TaskType

        lc = cfg["lora"]
        model.add_adapter(LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=lc["r"], lora_alpha=lc["alpha"],
                                     lora_dropout=lc["dropout"], target_modules=["query", "key", "value", "dense"]))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log.info("trainable parameters: %.1fM / %.1fM", trainable / 1e6, total / 1e6)

    # ------------------------------------------------------------------ loss
    if cfg["loss"] == "cached_mnrl":
        base_loss = st_losses.CachedMultipleNegativesRankingLoss(model, scale=cfg["scale"],
                                                                 mini_batch_size=cfg["mini_batch_size"])
    elif cfg["loss"] == "gist":
        guide = SentenceTransformer(cfg["base_model"])
        base_loss = st_losses.CachedGISTEmbedLoss(model, guide, mini_batch_size=cfg["mini_batch_size"])
    else:
        base_loss = st_losses.MultipleNegativesRankingLoss(model, scale=cfg["scale"])
    loss = st_losses.MatryoshkaLoss(model, base_loss, matryoshka_dims=cfg["matryoshka_dims"]) \
        if cfg.get("matryoshka_dims") else base_loss

    evaluator = make_macro_evaluator(build_ir_evaluators(val, corpus, "val"))
    log.info("base model validation: %s", {k: round(v, 4) for k, v in evaluator(model).items() if "ndcg" in k})

    # ------------------------------------------------------------------ trainer
    cached = cfg["loss"] in ("cached_mnrl", "gist")
    hub_id = f"{cfg['hf_namespace']}/{cfg['hub_model_id']}" if cfg.get("hf_namespace") else cfg["hub_model_id"]
    targs = dict(
        output_dir=str(ROOT / cfg["output_dir"]), num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch_size"], per_device_eval_batch_size=64,
        learning_rate=cfg["learning_rate"], warmup_ratio=cfg["warmup_ratio"], weight_decay=cfg["weight_decay"],
        lr_scheduler_type=cfg["lr_scheduler"], **precision_flags(),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing")) and not cached,  # GradCache already saves memory
        eval_strategy="steps", eval_steps=cfg["eval_steps"], save_strategy="steps", save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"], load_best_model_at_end=True,
        save_only_model=bool(cfg.get("save_only_model")),
        metric_for_best_model="eval_macro_ndcg@10", greater_is_better=True, logging_steps=10,
        seed=cfg["seed"], report_to="none", batch_sampler=BatchSamplers.NO_DUPLICATES,
        multi_dataset_batch_sampler=MultiDatasetBatchSamplers.PROPORTIONAL, dataloader_drop_last=True,
        push_to_hub=args.push, hub_model_id=hub_id, hub_strategy="checkpoint", hub_private_repo=True,
    )
    training_args = SentenceTransformerTrainingArguments(**filter_kwargs(
        SentenceTransformerTrainingArguments, targs, aliases={"eval_strategy": "evaluation_strategy"}))

    class FactAwareTrainer(SentenceTransformerTrainer):
        def get_batch_sampler(self, dataset, batch_size, drop_last, *a, **kw):
            if cfg.get("fact_aware_sampler") and "positive" in dataset.column_names and \
                    dataset.num_rows and dataset[0]["positive"] in conflict:
                keys = [conflict.get(p, [p[:80]]) for p in dataset["positive"]]
                return FactAwareBatchSampler(keys, batch_size, drop_last, seed=cfg["seed"])
            return super().get_batch_sampler(dataset, batch_size, drop_last, *a, **kw)

    trainer = FactAwareTrainer(model=model, args=training_args, train_dataset=train_ds, loss=loss,
                               evaluator=evaluator,
                               callbacks=[EarlyStoppingCallback(cfg["early_stopping_patience"])])
    resume = None if args.no_resume else last_checkpoint(ROOT / cfg["output_dir"])
    if resume:
        log.info("resuming from %s", resume)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume)
    train_minutes = (time.time() - t0) / 60

    final_dir = ROOT / cfg["output_dir"] / "final"
    model.save_pretrained(str(final_dir))

    # ------------------------------------------------------------------ test evaluation per dim
    report = {"config": cfg, "hardware": gpu_summary(), "train_minutes": round(train_minutes, 1),
              "trainable_params_m": round(trainable / 1e6, 1), "rows": {k: len(v) for k, v in datasets.items()},
              "test": {}}
    for dim in cfg.get("matryoshka_dims") or [None]:
        ev = make_macro_evaluator(build_ir_evaluators(test, corpus, "test", truncate_dim=dim))
        report["test"][str(dim or "full")] = {k: round(float(v), 4) for k, v in ev(model).items()}
    if args.eval_base:
        base = SentenceTransformer(cfg["base_model"])
        base.max_seq_length = cfg["max_seq_length"]
        ev = make_macro_evaluator(build_ir_evaluators(test, corpus, "test"))
        report["test_base"] = {k: round(float(v), 4) for k, v in ev(base).items()}
    out = ROOT / "results" / "train_logs" / f"embedder_{args.preset or 'default'}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (final_dir / "training_info.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("test macro nDCG@10 per dim: %s", {d: r.get("macro_ndcg@10") for d, r in report["test"].items()})
    if args.push:
        # the Trainer already created the repo (push_to_hub=True): upload into it
        model.push_to_hub(hub_id, **filter_kwargs(model.push_to_hub, {"private": True, "exist_ok": True,
                                                                       "commit_message": "final fine-tuned model"}))
        mark_final_on_hub(hub_id, final_dir / "training_info.json")
        log.info("pushed to https://huggingface.co/%s", hub_id)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
