#!/usr/bin/env python
"""LoRA / QLoRA fine-tuning of the generator (grounded answering) or the query rewriter.

    python scripts/train_lora.py --task generator --preset l4          # Qwen3-4B QLoRA on the L4 (BF16)
    python scripts/train_lora.py --task generator --preset t4 --push   # free T4: Qwen3-4B QLoRA, FP16
    python scripts/train_lora.py --task rewriter  --preset l4          # Qwen3-1.7B LoRA (BF16)
    python scripts/train_lora.py --task generator --preset smoke       # Qwen3-0.6B, minutes

Format: each example is rendered with the model's OWN chat template exactly as vLLM renders it
at inference (``add_generation_prompt=True, enable_thinking=False``); the target + EOS is the
completion. Loss is computed on completion tokens only (TRL prompt-completion datasets).

Serving (no merge needed): vLLM `--enable-lora --lora-modules hams-rag=<adapter dir>` on the
official AWQ/FP8 base. Optional: `--merge` writes merged BF16 weights for AWQ quantization
with scripts/quantize_awq.py.
Requires: transformers, peft, trl>=0.20 (prompt-completion), bitsandbytes (QLoRA), torch.
"""
import argparse
import json
import logging
import time
from pathlib import Path

import _bootstrap

from hams_rag.training.common import (
    compute_dtype,
    dtype_kwarg,
    filter_kwargs,
    gpu_summary,
    last_checkpoint,
    load_training_config,
    mark_final_on_hub,
    precision_flags,
    prepare_for_fp16_amp,
    read_jsonl,
    seed_everything,
)

log = logging.getLogger("train_lora")
ROOT = Path(_bootstrap.ROOT)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["generator", "rewriter"], required=True)
    ap.add_argument("--config", default="configs/training_config.yaml")
    ap.add_argument("--preset", default=None)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--merge", action="store_true", help="also save merged BF16 weights")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    _bootstrap.single_gpu("train_lora.py")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    section = "generator_lora" if args.task == "generator" else "rewriter_lora"
    cfg = load_training_config(ROOT / args.config, section, args.preset)
    seed_everything(cfg["seed"])
    log.info("hardware: %s | base=%s | preset=%s", gpu_summary(), cfg["base_model"], args.preset)

    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def render(rows):
        out = []
        for r in rows:
            prompt = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
            out.append({"prompt": prompt, "completion": r["target"].strip() + tok.eos_token})
        return out

    train_rows = read_jsonl(ROOT / cfg["train_file"])
    eval_rows = read_jsonl(ROOT / cfg["eval_file"])
    if not train_rows:
        raise SystemExit(f"{cfg['train_file']} is empty: run scripts/build_sft_data.py first")
    if args.preset == "smoke":
        train_rows, eval_rows = train_rows[:32], eval_rows[:8]
    train_ds, eval_ds = Dataset.from_list(render(train_rows)), Dataset.from_list(render(eval_rows))
    lengths = [len(tok(r["prompt"] + r["completion"]).input_ids) for r in train_ds.select(range(min(200, len(train_ds))))]
    log.info("train=%d eval=%d | token length p50=%d max=%d (limit %d)", len(train_ds), len(eval_ds),
             sorted(lengths)[len(lengths) // 2], max(lengths), cfg["max_length"])

    dtype = compute_dtype()
    quant = None
    if cfg.get("quantization") == "4bit":
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], quantization_config=quant, **dtype_kwarg(dtype),
                                                 device_map={"": 0} if torch.cuda.is_available() else None)
    model.config.use_cache = False
    if quant is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lc = cfg["lora"]
    peft_cfg = LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                          target_modules=lc["target_modules"], task_type="CAUSAL_LM", bias="none")

    hub_id = f"{cfg['hf_namespace']}/{cfg['hub_model_id']}" if cfg.get("hf_namespace") else cfg["hub_model_id"]
    sft_kwargs = dict(
        output_dir=str(ROOT / cfg["output_dir"]), num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch_size"], per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"], learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler"], warmup_ratio=cfg["warmup_ratio"], logging_steps=5,
        eval_strategy="steps", eval_steps=cfg["eval_steps"], save_strategy="steps", save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"], load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, **precision_flags(), gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, optim=cfg["optim"], max_length=cfg["max_length"],
        packing=False, completion_only_loss=True, report_to="none", seed=cfg["seed"],
        push_to_hub=args.push, hub_model_id=hub_id, hub_strategy="checkpoint", hub_private_repo=True,
    )
    sft_args = SFTConfig(**filter_kwargs(SFTConfig, sft_kwargs, aliases={"eval_strategy": "evaluation_strategy",
                                                                       "max_length": "max_seq_length"}))
    trainer = SFTTrainer(**filter_kwargs(SFTTrainer, dict(
        model=model, args=sft_args, train_dataset=train_ds, eval_dataset=eval_ds, peft_config=peft_cfg,
        processing_class=tok), aliases={"processing_class": "tokenizer"}))
    if precision_flags()["fp16"]:   # T4: FP32 master weights for the LoRA adapters, nothing left in BF16
        log.info("fp16 AMP: %d tensors re-typed", prepare_for_fp16_amp(trainer.model))
    trainer.model.print_trainable_parameters()
    resume = None if args.no_resume else last_checkpoint(ROOT / cfg["output_dir"])
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume)

    final_dir = ROOT / cfg["output_dir"] / "final"
    trainer.model.save_pretrained(str(final_dir))
    tok.save_pretrained(str(final_dir))

    # quick qualitative check on a few validation prompts
    trainer.model.eval()
    samples = []
    for r in eval_rows[:5]:
        ids = tok.apply_chat_template(r["messages"], add_generation_prompt=True, enable_thinking=False,
                                      return_tensors="pt").to(trainer.model.device)
        with torch.no_grad():
            gen = trainer.model.generate(ids, max_new_tokens=120, do_sample=False)
        samples.append({"target": r["target"], "output": tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True)})
    report = {"task": args.task, "config": cfg, "hardware": gpu_summary(),
              "train_minutes": round((time.time() - t0) / 60, 1), "train_rows": len(train_ds),
              "final_eval": trainer.evaluate(), "samples": samples}
    out = ROOT / "results" / "train_logs" / f"{args.task}_lora_{args.preset or 'default'}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    for s in samples:
        log.info("TARGET: %s\nOUTPUT: %s", s["target"], s["output"])
    if args.push:
        trainer.model.push_to_hub(hub_id, private=True)
        tok.push_to_hub(hub_id, private=True)
        (final_dir / "training_info.json").write_text(out.read_text(encoding="utf-8"), encoding="utf-8")
        mark_final_on_hub(hub_id, final_dir / "training_info.json")
    if args.merge:
        base = AutoModelForCausalLM.from_pretrained(cfg["base_model"], **dtype_kwarg(torch.bfloat16))
        from peft import PeftModel

        merged = PeftModel.from_pretrained(base, str(final_dir)).merge_and_unload()
        merged.save_pretrained(str(ROOT / cfg["output_dir"] / "merged"), safe_serialization=True)
        tok.save_pretrained(str(ROOT / cfg["output_dir"] / "merged"))
        log.info("merged weights -> %s (quantize with scripts/quantize_awq.py)", ROOT / cfg["output_dir"] / "merged")


if __name__ == "__main__":
    main()
