#!/usr/bin/env python
"""Fine-tune the cross-encoder reranker (bge-reranker-v2-m3).

    python scripts/train_reranker.py --preset l4
    python scripts/train_reranker.py --preset t4 --push
    python scripts/train_reranker.py --preset smoke

Candidates per training query come from the SAME hybrid retrieval used at inference
(BM25 + the FINE-TUNED embedder, RRF), so the reranker learns on the distribution it will
see in production. Negatives = designed confusers first, then the highest-ranked
non-positive candidates (never a chunk sharing a fact with the positives).

Losses: bce (pointwise, pos_weight = #negatives), lambda (listwise, optimizes nDCG),
mnrl (cross-encoder InfoNCE). Selection metric: validation nDCG@10.
Then run scripts/calibrate_reranker.py to fit Platt scaling and the abstention threshold.
Requires sentence-transformers>=4.0 (CrossEncoderTrainer).
"""
import argparse
import json
import logging
import random
import time
from pathlib import Path

import _bootstrap
import numpy as np

from hams_rag.config import load_settings
from hams_rag.index.chunk_store import ChunkStore
from hams_rag.index.keyword import KeywordIndex
from hams_rag.search.hybrid import rrf_fuse
from hams_rag.text.analyzer import query_terms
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

log = logging.getLogger("train_reranker")
ROOT = Path(_bootstrap.ROOT)


def candidates_for(examples, corpus_ids, c_emb, q_emb, keyword, boosts, pool):
    out = []
    for i, e in enumerate(examples):
        scores = c_emb @ q_emb[i]
        dense = [corpus_ids[j] for j in np.argsort(-scores)[:pool]]
        bm25 = [h.chunk_id for h in keyword.search(query_terms(e["query"]), pool, boosts)]
        out.append([cid for cid, _ in rrf_fuse({"bm25": bm25, "dense": dense}, {}, 60)][:pool])
    return out


def negatives_for(e, cands, n_neg, corpus, rng):
    unsafe = set(e["positive_chunk_ids"])
    negs = []
    for c in e.get("designed_negative_chunk_ids", []) + cands + e.get("bm25_negative_chunk_ids", []):
        if c in corpus and c not in unsafe and c not in negs:
            negs.append(c)
    ids = list(corpus)
    while len(negs) < n_neg:
        c = rng.choice(ids)
        if c not in unsafe and c not in negs:
            negs.append(c)
    return negs[:n_neg]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/training_config.yaml")
    ap.add_argument("--preset", default=None)
    ap.add_argument("--prep-index", default="data/prep_index")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    _bootstrap.single_gpu("train_reranker.py")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import torch
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.cross_encoder import (
        CrossEncoder,
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
    )
    from sentence_transformers.cross_encoder import losses as ce_losses
    from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
    from transformers import EarlyStoppingCallback

    cfg = load_training_config(ROOT / args.config, "reranker", args.preset)
    seed_everything(cfg["seed"])
    rng = random.Random(cfg["seed"])
    smoke = args.preset == "smoke"
    log.info("hardware: %s | preset=%s", gpu_summary(), args.preset)

    store = ChunkStore(ROOT / args.prep_index / "kb.sqlite")
    keyword = KeywordIndex(ROOT / args.prep_index / "keyword")
    corpus = {c.chunk_id: normalize_for_dense(c.embedding_text()) for c in store.iter_chunks()}
    corpus_ids = list(corpus)
    train = read_jsonl(ROOT / args.data_dir / "train.jsonl")
    val = [e for e in read_jsonl(ROOT / args.data_dir / "validation.jsonl") if not e.get("aug_type")]
    if smoke:
        train, val = train[:48], val[:16]

    # ------------------------------------------------------------------ candidate mining
    emb_path = ROOT / cfg["embedder_for_mining"] / "final"
    emb_name = str(emb_path) if emb_path.exists() else cfg["embedder_for_mining"]
    if not emb_path.exists() and not Path(emb_name).exists():
        log.warning("fine-tuned embedder not found at %s; mining with base BAAI/bge-m3", emb_path)
        emb_name = "BAAI/bge-m3"
    embedder = SentenceTransformer(emb_name)
    c_emb = embedder.encode([corpus[c] for c in corpus_ids], batch_size=64, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=True)
    boosts = load_settings(profile="mock").quick_search.boosts
    t0 = time.time()
    tr_q = embedder.encode([normalize_for_dense(e["query"]) for e in train], batch_size=128,
                           normalize_embeddings=True, convert_to_numpy=True)
    va_q = embedder.encode([normalize_for_dense(e["query"]) for e in val], batch_size=128,
                           normalize_embeddings=True, convert_to_numpy=True)
    tr_c = candidates_for(train, corpus_ids, c_emb, tr_q, keyword, boosts, cfg["candidate_pool"])
    va_c = candidates_for(val, corpus_ids, c_emb, va_q, keyword, boosts, cfg["candidate_pool"])
    del embedder
    torch.cuda.empty_cache()
    log.info("candidate mining done in %.0fs", time.time() - t0)

    # ------------------------------------------------------------------ datasets
    n_neg = cfg["num_negatives"]
    rows = []
    for e, cands in zip(train, tr_c):
        pos = [p for p in e["positive_chunk_ids"] if p in corpus]
        if not pos:
            continue
        q = normalize_for_dense(e["query"])
        negs = negatives_for(e, cands, n_neg, corpus, rng)
        if cfg["loss"] == "bce":
            rows.append({"query": q, "passage": corpus[pos[0]], "label": 1.0})
            rows += [{"query": q, "passage": corpus[n], "label": 0.0} for n in negs]
        elif cfg["loss"] == "lambda":
            rows.append({"query": q, "docs": [corpus[pos[0]]] + [corpus[n] for n in negs],
                         "labels": [1] + [0] * len(negs)})
        else:  # mnrl
            rows.append({"query": q, "positive": corpus[pos[0]],
                         **{f"negative_{k + 1}": corpus[n] for k, n in enumerate(negs)}})
    if cfg["loss"] == "bce":
        rng.shuffle(rows)
    train_ds = Dataset.from_list(rows)
    log.info("training rows: %d (%s)", len(rows), cfg["loss"])

    samples = []
    for e, cands in zip(val, va_c):
        pos = [corpus[p] for p in e["positive_chunk_ids"] if p in corpus]
        negs = [corpus[c] for c in cands if c not in set(e["positive_chunk_ids"])]
        if pos:
            samples.append({"query": normalize_for_dense(e["query"]), "positive": pos, "negative": negs})
    evaluator = CrossEncoderRerankingEvaluator(**filter_kwargs(CrossEncoderRerankingEvaluator, dict(
        samples=samples, at_k=10, name="val", always_rerank_positives=True, show_progress_bar=False)))

    # ------------------------------------------------------------------ model + loss
    model = CrossEncoder(cfg["base_model"], num_labels=1, max_length=cfg["max_length"])
    log.info("base reranker validation: %s", evaluator(model))
    if cfg["loss"] == "bce":
        loss = ce_losses.BinaryCrossEntropyLoss(model, **filter_kwargs(
            ce_losses.BinaryCrossEntropyLoss, {"pos_weight": torch.tensor(float(n_neg))}))
        per_device = cfg["batch_size"] * (1 + n_neg)
    elif cfg["loss"] == "lambda":
        loss = ce_losses.LambdaLoss(model)
        per_device = cfg["batch_size"]
    else:
        loss = ce_losses.MultipleNegativesRankingLoss(model)
        per_device = cfg["batch_size"]

    hub_id = f"{cfg['hf_namespace']}/{cfg['hub_model_id']}" if cfg.get("hf_namespace") else cfg["hub_model_id"]
    targs = dict(
        output_dir=str(ROOT / cfg["output_dir"]), num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=per_device, per_device_eval_batch_size=64,
        learning_rate=cfg["learning_rate"], warmup_ratio=cfg["warmup_ratio"], weight_decay=cfg["weight_decay"],
        **precision_flags(), gradient_checkpointing=bool(cfg.get("gradient_checkpointing")),
        eval_strategy="steps", eval_steps=cfg["eval_steps"], save_strategy="steps", save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"], load_best_model_at_end=True,
        save_only_model=bool(cfg.get("save_only_model")),
        metric_for_best_model="eval_val_ndcg@10", greater_is_better=True, logging_steps=10, seed=cfg["seed"],
        report_to="none", push_to_hub=args.push, hub_model_id=hub_id, hub_strategy="checkpoint",
        hub_private_repo=True, dataloader_drop_last=False,
    )
    training_args = CrossEncoderTrainingArguments(**filter_kwargs(
        CrossEncoderTrainingArguments, targs, aliases={"eval_strategy": "evaluation_strategy"}))
    trainer = CrossEncoderTrainer(model=model, args=training_args, train_dataset=train_ds, loss=loss,
                                  evaluator=evaluator, callbacks=[EarlyStoppingCallback(3)])
    resume = None if args.no_resume else last_checkpoint(ROOT / cfg["output_dir"])
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume)

    final_dir = ROOT / cfg["output_dir"] / "final"
    model.save_pretrained(str(final_dir))
    report = {"config": cfg, "hardware": gpu_summary(), "train_minutes": round((time.time() - t0) / 60, 1),
              "rows": len(rows), "validation_after": {k: round(float(v), 4) for k, v in evaluator(model).items()}}
    out = ROOT / "results" / "train_logs" / f"reranker_{args.preset or 'default'}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (final_dir / "training_info.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("validation after training: %s", report["validation_after"])
    if args.push:
        model.push_to_hub(hub_id, **filter_kwargs(model.push_to_hub, {"private": True, "exist_ok": True}))
        mark_final_on_hub(hub_id, final_dir / "training_info.json")
    log.info("next: python scripts/calibrate_reranker.py --profile finetuned")


if __name__ == "__main__":
    main()
