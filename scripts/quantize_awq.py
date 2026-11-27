#!/usr/bin/env python
"""(Optional) AWQ W4A16 quantization of merged generator weights, calibrated on in-domain prompts.

    python scripts/train_lora.py --task generator --preset l4 --merge
    python scripts/quantize_awq.py --model models/hams-qwen3-rag-lora/merged --out models/hams-qwen3-rag-awq

Calibrating on our Arabic/English RAG prompts (data/sft/generator_train.jsonl) instead of a
generic English corpus protects Arabic quality. The output (compressed-tensors format) is
served by vLLM directly: `vllm serve models/hams-qwen3-rag-awq`.
The simpler default path needs no quantization step: serve the official Qwen3 AWQ base with
the LoRA adapter (`--enable-lora`). Compare both in the optimization log (experiment O1).
Requires: llmcompressor (pip install llmcompressor).
"""
import argparse
from pathlib import Path

import _bootstrap

from hams_rag.training.common import read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-file", default="data/sft/generator_train.jsonl")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--max-len", type=int, default=2048)
    args = ap.parse_args()

    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.awq import AWQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    rows = read_jsonl(Path(_bootstrap.ROOT) / args.calib_file)[: args.samples]
    texts = [tok.apply_chat_template(r["messages"] + [{"role": "assistant", "content": r["target"]}],
                                     tokenize=False, enable_thinking=False) for r in rows]
    ds = Dataset.from_dict({"text": texts}).map(
        lambda x: tok(x["text"], truncation=True, max_length=args.max_len, add_special_tokens=False),
        remove_columns=["text"])
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto")
    recipe = [AWQModifier(ignore=["lm_head"], scheme="W4A16_ASYM", targets=["Linear"])]
    oneshot(model=model, dataset=ds, recipe=recipe, max_seq_length=args.max_len, num_calibration_samples=len(rows))
    model.save_pretrained(args.out, save_compressed=True)
    tok.save_pretrained(args.out)
    print(f"saved AWQ model -> {args.out}")


if __name__ == "__main__":
    main()
