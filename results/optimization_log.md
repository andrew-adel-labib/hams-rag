# Optimization log

One entry per experiment (README §6.5). Rules: change one thing against the current best; same 200-query
latency set and validation quality set; median of 3 runs; record rejected attempts too.

| ID | Technique | Result | Decision |
|---|---|---|---|
| O1 | Generator AWQ INT4 vs FP8 (BF16 quality reference) | _fill_ | _fill_ |
| O2 | Qwen3-4B vs 8B | | |
| O3 | n-gram speculative decoding | | |
| O4 | Prefix caching (TTFT turn 1 vs 3) | | |
| O5 | Chunked prefill under 8/16 users | | |
| O6 | Matryoshka 1024 / 512 / 256 | | |
| O7 | Qdrant float32 vs INT8 vs binary + rescoring | | |
| O8 | HNSW ef 64 / 128 / 256 | | |
| O9 | TEI FP16 vs in-process ONNX | | |
| O10 | Rerank 10 / 20 / 40 candidates | | |
| O11 | Sentence-level context trimming vs raw cut | | |
| O12 | Response + rewrite caches | | |
| O13 | Rewrite gate vs always rewrite | | |
| O14 | Precomputed vs LLM follow-ups | | |
| O15 | Quick Search snippet precomputation | | |
| O16 | Parallel vs sequential BM25 + dense | | |
| O17 | Answer cap 120 vs 200 tokens | | |
| O18 | CPU-only full pipeline (llama.cpp GGUF) | | |

## Entry template
### O3 — n-gram speculative decoding
- Hypothesis:
- Setup (model, flags, query set, runs):
- Result (latency + quality, with numbers):
- Decision and reason:
