# Optimization log

One entry per technique (README section 6.5). Measurements come from the Kaggle 2× T4 runs (`environment_*.json`),
**single runs**: the "median of 3" rule from the plan did not fit the GPU budget. Run-to-run variance of the
identical base stack reached 43% in Smart AI p95 (5.15 s vs 7.36 s in process), so latency differences below
that are not called improvements here. Techniques that were not run are listed as such.

| ID | Technique | Result | Decision |
|---|---|---|---|
| O1 | Generator AWQ INT4 vs FP8 vs BF16 | Not comparable on T4: AWQ-Marlin and FP8 need Ampere+. The T4 stack serves FP16 so that the LoRA can be merged (O19). | L4 path: AWQ-Marlin (unchanged). T4: FP16. |
| O2 | Qwen3-4B vs 8B | Not run (8B FP16 does not fit one T4 next to its KV cache). | 4B |
| O3 | n-gram speculative decoding | Not run. | — |
| O4 | Prefix caching | **Not possible on T4**: vLLM 0.9.2's Triton prefix-prefill kernel fails to compile on Turing (`PassManager::run failed`, first request → HTTP 500). | Off on T4 (`--no-enable-prefix-caching`), on for the L4 path |
| O5 | Chunked prefill under load | Same kernel as O4: not possible on T4. | Off on T4, on for the L4 path |
| O6 | Matryoshka 1024 / 512 dims | Fine-tuned embedder, test nDCG@10: 0.8668 at 1024 dims, 0.8685 at 512 dims (training log, `hams-bge-m3-ft/training_logs`). No loss at 512. | Candidate for halving vector memory; the index stays at 1024 (not re-benchmarked end to end) |
| O7 | Qdrant float32 vs INT8 vs binary | Not run (167-chunk index; the 100k corpus sweep used the default settings). | — |
| O8 | HNSW ef 64 / 128 / 256 | Not run. | — |
| O9 | TEI vs in-process embedder/reranker | T4 path runs both in-process in FP16 (no Docker); no A/B. | — |
| O10 | Rerank 10 / 20 / 40 candidates | Retrieval + rerank p95 at 50 per leg (base): 63 ms / 117 ms / 211 ms (`latency_base.md`, top-k sweep). Quality not swept per k, but the reranker is already at the fused top-20 recall ceiling (error analysis R5). | Keep 20; raise the candidate recall first (R5) |
| O11 | Sentence-level context trimming | Not A/B tested. | Kept (design) |
| O12 | Response + rewrite caches | With a repeated-query workload and the cache warm, Smart AI at 16 users reached 141.8 q/s, p95 0.17 s; with the cache bypassed it is 2.35 q/s, p95 17.1 s (base, Kaggle versions 4 and 6). | Keep in production; benchmarks bypass it (`no_cache`) and report the cache-hit rate |
| O13 | Rewrite gate vs always rewrite | Interactive, in process: rewrite stage p50 0.07 ms (the gate skips self-contained turns) vs p95 0.27–0.29 s when it rewrites. Quality: rewriting hurts retrieval compared with the raw query (error analysis R3). | Keep the gate; make it stricter and fuse raw + rewritten retrieval |
| O14 | Precomputed vs LLM follow-ups | Not A/B tested. | Precomputed (design) |
| O15 | Quick Search snippet precomputation | Not A/B tested. Quick Search p95: 4.4–4.7 ms in process, 7.3–7.5 ms over HTTP, 27.5 ms at 100k chunks. | Kept |
| O16 | Parallel vs sequential BM25 + dense | Not A/B tested (implemented with `asyncio.gather`). | Kept |
| O17 | Answer cap 120 vs 200 tokens | Not run (cap 160). The fine-tuned generator's shorter answers coincide with a lower Smart AI p95 (3.99–4.62 s vs 5.04–7.36 s), which suggests the cap matters on T4. | Next experiment |
| O18 | CPU-only full pipeline (llama.cpp GGUF) | Not run. | — |
| O19 | Merged LoRA vs runtime LoRA (T4) | Runtime LoRA cannot start on T4 (vLLM's punica Triton kernels fail to compile on Turing). The adapters are merged into the FP16 training base (`scripts/merge_lora.py`); the merged model matches the PEFT model to FP16 rounding (CPU check, max |Δlogit| 1e-4). Throughput is unchanged (16 users: 2.35 vs 2.38 q/s). | Merge on T4; runtime LoRA on the L4 path |
| O20 | Platt calibration solver | Plain Newton diverged on well-separated reranker scores (a = 2.2e6, b = −1.8e12), which made every relevance 0 and disabled the reranker order and the abstention gate. Replaced by Platt's smoothed targets with damped Newton: a = 0.457, b = −1.65, ECE 0.038 → 0.012 (base). | Fixed (tests added) |
