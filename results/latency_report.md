# Latency report

Before fine-tuning = profile `base`; after = profile `finetuned`. Same hardware, code, settings and test split (README sections 7.1 and 12). Full pipeline per request: preprocessing, retrieval, rerank, prompt construction, generation, citation extraction and serialization; HTTP rows also include the network round trip and SSE streaming. Answer and rewrite caches bypassed.

## p95 summary (ms)

| Measurement | Before | After | Target (L4) |
|---|---|---|---|
| Quick Search total, in process | 4.4 | 4.7 | < 100 |
| Quick Search, HTTP client | 7.5 | 7.3 | < 100 |
| Smart AI first retrieved result, in process | 34.4 | 35.3 |  |
| Smart AI TTFT, HTTP client | 555.8 | 610.3 | < 1500 |
| Smart AI total, HTTP client | 5740.3 | 3992.5 | < 4000 |
| Interactive query rewrite, in process | 270.6 | 285.4 | < 200 |
| Interactive TTFT, HTTP client | 710.2 | 863.9 | < 1500 |
| Interactive total, HTTP client | 5652.4 | 3954 | < 4000 |

Hardware: 2× NVIDIA T4 16 GB on Kaggle (README section 7.1), not the L4 the targets refer to.

## Full report: before (base)

Source: `results/latency_base.md`.


Hardware: `{"platform": "Linux-6.18.55+-x86_64-with-glibc2.39", "python": "3.13.16", "cpu_model": "Intel(R) Xeon(R) CPU @ 2.00GHz", "cpu_logical_cores": 4, "gpus": [{"name": "Tesla T4", "memory_total": "15360 MiB", "driver": "580.178.04"}, {"name": "Tesla T4", "memory_total": "15360 MiB", "driver": "580.178.04"}], "ram_total_gb": 33.7}`

All values in milliseconds; `n` = measured requests (warm-up excluded).

### Settings

- Profile `base`; answer cache off for in-process runs; HTTP runs send `no_cache`.
- Retrieval: BM25 top 50 + dense top 50 per leg, RRF k=60 (weights dense 1.0 / BM25 1.0), rerank top 20, final top 5 passed to the LLM.
- Context budget: 2500 tokens in total, 700 per chunk; answer cap 160 tokens.
- Batching: one query per request; the reranker scores all 20 candidates of a query in one batch; vLLM batches concurrent requests continuously.
- Streaming: server-sent events (TTFT = first answer token at the client).
- Chunking: 160 target / 240 max words, 30 overlap.
- Maximum input length tested: 184 characters ("I have a large carpet that needs cleaning, but I delivered it late and it was contaminated with some unauthorized materials. What will be the total cost including all possible charges?").
- Benchmark process memory (RSS): 60.4 MB.

### quick_search@inprocess

| Stage | n | avg | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| preprocessing | 600 | 0.114 | 0.104 | 0.194 | 0.247 | 0.286 |
| search | 600 | 0.165 | 0.159 | 0.235 | 0.292 | 0.335 |
| postprocessing | 600 | 2.756 | 3.126 | 4.074 | 4.322 | 4.967 |
| total | 600 | 3.056 | 3.434 | 4.431 | 4.675 | 5.259 |
| end_to_end_incl_serialization | 600 | 3.131 | 3.512 | 4.544 | 4.761 | 5.337 |

### smart_ai_search@inprocess

Answered: n=567. Abstained at the relevance gate (no LLM call): n=33, total p95 170.324 ms.

| Stage | n | avg | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| preprocessing | 567 | 0.077 | 0.069 | 0.134 | 0.192 | 0.208 |
| retrieval | 567 | 16.027 | 7.872 | 34.245 | 36.993 | 411.661 |
| time_to_first_result | 567 | 16.121 | 7.976 | 34.418 | 37.114 | 411.742 |
| rerank | 567 | 126.336 | 127.589 | 155.182 | 166.306 | 171.466 |
| prompt_build | 567 | 0.021 | 0.02 | 0.032 | 0.071 | 0.101 |
| time_to_first_token | 567 | 427.838 | 391.608 | 600.602 | 631.135 | 2183.982 |
| generation_total | 567 | 2755.097 | 2048.189 | 7207.468 | 9508.551 | 10016.044 |
| postprocessing | 567 | 1.447 | 1.184 | 3.203 | 4.983 | 5.94 |
| total | 567 | 2899.35 | 2202.8 | 7364.695 | 9664.873 | 10180.436 |

Latency vs top-k (retrieval + rerank, p95 ms):

| Retrieved per leg | Reranked | p95 ms |
|---|---|---|
| 10 | 5 | 48.041 |
| 10 | 10 | 61.449 |
| 10 | 20 | 83.902 |
| 20 | 5 | 36.545 |
| 20 | 10 | 61.772 |
| 20 | 20 | 112.461 |
| 20 | 40 | 178.778 |
| 50 | 5 | 37.87 |
| 50 | 10 | 63.05 |
| 50 | 20 | 116.931 |
| 50 | 40 | 211.266 |
| 100 | 5 | 40.723 |
| 100 | 10 | 65.483 |
| 100 | 20 | 121.797 |
| 100 | 40 | 221.35 |

### interactive@inprocess

| Stage | n | avg | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| query_rewrite | 198 | 49.902 | 0.069 | 270.599 | 617.762 | 1366.983 |
| preprocessing | 198 | 0.001 | 0.001 | 0.002 | 0.003 | 0.003 |
| retrieval | 198 | 11.079 | 7.511 | 33.977 | 35.532 | 36.289 |
| time_to_first_result | 198 | 61.165 | 7.815 | 294.479 | 652.103 | 1399.159 |
| rerank | 198 | 117.392 | 116.368 | 150.906 | 161.924 | 162.483 |
| prompt_build | 186 | 0.022 | 0.02 | 0.038 | 0.08 | 0.081 |
| time_to_first_token | 198 | 443.238 | 436.919 | 647.118 | 987.217 | 1756.185 |
| generation_total | 186 | 3084.987 | 2476.58 | 6974.166 | 9485.34 | 9510.512 |
| postprocessing | 186 | 1.288 | 1.148 | 2.83 | 3.248 | 4.93 |
| total | 198 | 3079.536 | 2565.625 | 7190.617 | 9600.973 | 9658.216 |

### corpus_scaling

Latency vs corpus size (p95 ms):

| Chunks | Quick Search | Retrieval + rerank |
|---|---|---|
| 1000 | 6.927 | 254.695 |
| 10000 | 9.341 | 304.714 |
| 100000 | 27.499 | 438.165 |

### quick_search@http

Client end-to-end (n=600): avg 5.882 · p50 6.15 · p95 7.485 · p99 10.252 · max 13.708 ms; failures 0

| Stage | n | avg | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| preprocessing | 600 | 0.14 | 0.127 | 0.228 | 0.321 | 0.556 |
| search | 600 | 0.178 | 0.166 | 0.27 | 0.362 | 0.461 |
| postprocessing | 600 | 2.898 | 3.253 | 4.261 | 6.166 | 8.898 |
| total | 600 | 3.241 | 3.602 | 4.661 | 6.714 | 9.732 |

### smart_ai_search@http

Client end-to-end (n=600): avg 2156.337 · p50 1647.841 · p95 5740.338 · p99 7460.616 · max 8102.866 ms; client TTFT p95 555.75 ms; failures 0

| Stage | n | avg | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| preprocessing | 600 | 0.096 | 0.086 | 0.158 | 0.221 | 0.259 |
| retrieval | 600 | 15.024 | 7.294 | 34.635 | 37.696 | 49.786 |
| time_to_first_result | 600 | 15.139 | 7.401 | 34.731 | 37.776 | 49.886 |
| rerank | 600 | 126.54 | 124.265 | 156.265 | 167.145 | 172.523 |
| prompt_build | 567 | 0.023 | 0.021 | 0.039 | 0.067 | 0.082 |
| time_to_first_token | 600 | 382.986 | 359.171 | 553.252 | 588.252 | 607.861 |
| generation_total | 567 | 2126.972 | 1593.304 | 5628.89 | 7360.949 | 7940.501 |
| postprocessing | 567 | 1.5 | 1.265 | 3.418 | 4.389 | 5.991 |
| total | 600 | 2153.523 | 1645.091 | 5737.723 | 7457.813 | 8099.835 |

### interactive@http

Client end-to-end (n=198): avg 2491.285 · p50 2076.023 · p95 5652.408 · p99 7471.1 · max 7545.23 ms; client TTFT p95 710.244 ms; failures 0

| Stage | n | avg | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| query_rewrite | 198 | 141.513 | 173.203 | 306.866 | 633.092 | 1534.283 |
| preprocessing | 198 | 0.003 | 0.003 | 0.004 | 0.012 | 0.023 |
| retrieval | 198 | 11.252 | 7.017 | 37.829 | 39.884 | 42.632 |
| time_to_first_result | 198 | 152.982 | 184.615 | 331.48 | 651.796 | 1573.897 |
| rerank | 198 | 109.557 | 108.476 | 147.174 | 154.721 | 156.137 |
| prompt_build | 186 | 0.03 | 0.027 | 0.047 | 0.08 | 0.08 |
| time_to_first_token | 198 | 507.603 | 517.15 | 707.979 | 983.603 | 1909.095 |
| generation_total | 186 | 2364.903 | 1924.496 | 5354.481 | 7332.872 | 7420.01 |
| postprocessing | 186 | 1.452 | 1.313 | 3.071 | 4.684 | 5.209 |
| total | 198 | 2488.395 | 2073.155 | 5649.416 | 7468.096 | 7542.301 |


## Full report: after (finetuned)

Source: `results/latency_finetuned.md`.


Hardware: `{"platform": "Linux-6.18.55+-x86_64-with-glibc2.39", "python": "3.13.16", "cpu_model": "Intel(R) Xeon(R) CPU @ 2.00GHz", "cpu_logical_cores": 4, "gpus": [{"name": "Tesla T4", "memory_total": "15360 MiB", "driver": "580.178.04"}, {"name": "Tesla T4", "memory_total": "15360 MiB", "driver": "580.178.04"}], "ram_total_gb": 33.7}`

All values in milliseconds; `n` = measured requests (warm-up excluded).

### Settings

- Profile `finetuned`; answer cache off for in-process runs; HTTP runs send `no_cache`.
- Retrieval: BM25 top 50 + dense top 50 per leg, RRF k=60 (weights dense 1.0 / BM25 1.0), rerank top 20, final top 5 passed to the LLM.
- Context budget: 2500 tokens in total, 700 per chunk; answer cap 160 tokens.
- Batching: one query per request; the reranker scores all 20 candidates of a query in one batch; vLLM batches concurrent requests continuously.
- Streaming: server-sent events (TTFT = first answer token at the client).
- Chunking: 160 target / 240 max words, 30 overlap.
- Maximum input length tested: 184 characters ("I have a large carpet that needs cleaning, but I delivered it late and it was contaminated with some unauthorized materials. What will be the total cost including all possible charges?").
- Benchmark process memory (RSS): 64.1 MB.

### quick_search@inprocess

| Stage | n | avg | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| preprocessing | 600 | 0.119 | 0.105 | 0.208 | 0.263 | 0.602 |
| search | 600 | 0.175 | 0.163 | 0.273 | 0.324 | 0.45 |
| postprocessing | 600 | 2.847 | 3.123 | 4.277 | 5.949 | 8.801 |
| total | 600 | 3.162 | 3.416 | 4.676 | 6.273 | 9.338 |
| end_to_end_incl_serialization | 600 | 3.24 | 3.496 | 4.772 | 6.367 | 9.499 |

### smart_ai_search@inprocess

Answered: n=579. Abstained at the relevance gate (no LLM call): n=21, total p95 181.783 ms.

| Stage | n | avg | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| preprocessing | 579 | 0.079 | 0.069 | 0.142 | 0.182 | 0.212 |
| retrieval | 579 | 16.337 | 7.881 | 35.136 | 37.538 | 410.313 |
| time_to_first_result | 579 | 16.436 | 7.95 | 35.251 | 37.628 | 410.402 |
| rerank | 579 | 128.817 | 133.002 | 154.656 | 166.95 | 173.925 |
| prompt_build | 579 | 0.021 | 0.02 | 0.035 | 0.07 | 0.075 |
| time_to_first_token | 579 | 447.308 | 414.816 | 617.929 | 720.098 | 868.929 |
| generation_total | 579 | 2323.539 | 2316.078 | 3918.332 | 4703.54 | 8378.147 |
| postprocessing | 579 | 1.036 | 1.039 | 1.871 | 2.309 | 3.125 |
| total | 579 | 2470.177 | 2465.834 | 4039.645 | 4875.314 | 8563.685 |

Latency vs top-k (retrieval + rerank, p95 ms):

| Retrieved per leg | Reranked | p95 ms |
|---|---|---|
| 10 | 5 | 53.384 |
| 10 | 10 | 60.632 |
| 10 | 20 | 85.509 |
| 20 | 5 | 36.068 |
| 20 | 10 | 61.648 |
| 20 | 20 | 112.349 |
| 20 | 40 | 175.032 |
| 50 | 5 | 37.174 |
| 50 | 10 | 64.32 |
| 50 | 20 | 118.459 |
| 50 | 40 | 215.996 |
| 100 | 5 | 41.067 |
| 100 | 10 | 67.706 |
| 100 | 20 | 124.487 |
| 100 | 40 | 229.46 |

### interactive@inprocess

| Stage | n | avg | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| query_rewrite | 198 | 48.06 | 0.07 | 285.374 | 347.067 | 377.46 |
| preprocessing | 198 | 0.002 | 0.001 | 0.003 | 0.003 | 0.019 |
| retrieval | 198 | 12.17 | 7.545 | 35.615 | 38.715 | 39.414 |
| time_to_first_result | 198 | 60.412 | 7.777 | 320.88 | 384.428 | 411.111 |
| rerank | 198 | 114.148 | 115.36 | 148.194 | 154.639 | 154.681 |
| prompt_build | 192 | 0.022 | 0.02 | 0.044 | 0.079 | 0.08 |
| time_to_first_token | 198 | 499.875 | 491.582 | 792.426 | 880.604 | 889.906 |
| generation_total | 192 | 2087.68 | 2304.239 | 3895.559 | 4681.762 | 4691.202 |
| postprocessing | 192 | 0.857 | 0.936 | 1.629 | 2.178 | 2.212 |
| total | 198 | 2201.432 | 2411.595 | 4039.788 | 4846.819 | 4934.458 |

### corpus_scaling

Latency vs corpus size (p95 ms):

| Chunks | Quick Search | Retrieval + rerank |
|---|---|---|
| 1000 | 6.568 | 428.494 |
| 10000 | 9.429 | 290.342 |
| 100000 | 22.254 | 400.818 |

### quick_search@http

Client end-to-end (n=600): avg 5.834 · p50 6.122 · p95 7.298 · p99 8.71 · max 12.104 ms; failures 0

| Stage | n | avg | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| preprocessing | 600 | 0.139 | 0.126 | 0.22 | 0.297 | 0.788 |
| search | 600 | 0.173 | 0.163 | 0.254 | 0.324 | 0.617 |
| postprocessing | 600 | 2.868 | 3.163 | 4.247 | 5.013 | 8.42 |
| total | 600 | 3.205 | 3.509 | 4.617 | 5.46 | 8.954 |

### smart_ai_search@http

Client end-to-end (n=600): avg 2341.397 · p50 2381.94 · p95 3992.458 · p99 4506.051 · max 6004.633 ms; client TTFT p95 610.253 ms; failures 0

| Stage | n | avg | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| preprocessing | 600 | 0.095 | 0.087 | 0.155 | 0.206 | 0.257 |
| retrieval | 600 | 14.794 | 7.148 | 33.576 | 35.429 | 49.064 |
| time_to_first_result | 600 | 14.908 | 7.289 | 33.661 | 35.55 | 49.162 |
| rerank | 600 | 128.734 | 133.873 | 154.477 | 167.409 | 173.342 |
| prompt_build | 579 | 0.021 | 0.019 | 0.034 | 0.07 | 0.088 |
| time_to_first_token | 600 | 432.233 | 402.094 | 608.037 | 701.328 | 763.437 |
| generation_total | 579 | 2273.09 | 2268.614 | 3891.895 | 4414.514 | 5849.378 |
| postprocessing | 579 | 1.078 | 1.08 | 1.87 | 2.285 | 2.82 |
| total | 600 | 2338.621 | 2379.097 | 3989.647 | 4503.285 | 6001.682 |

### interactive@http

Client end-to-end (n=198): avg 2273.652 · p50 2432.45 · p95 3954.001 · p99 5328.216 · max 5371.583 ms; client TTFT p95 863.907 ms; failures 0

| Stage | n | avg | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| query_rewrite | 198 | 142.339 | 198.213 | 333.931 | 359.616 | 374.241 |
| preprocessing | 198 | 0.002 | 0.002 | 0.003 | 0.007 | 0.013 |
| retrieval | 198 | 11.301 | 6.51 | 35.741 | 36.917 | 50.075 |
| time_to_first_result | 198 | 153.831 | 211.833 | 351.3 | 386.171 | 390.278 |
| rerank | 198 | 99.365 | 96.167 | 145.514 | 150.634 | 151.741 |
| prompt_build | 192 | 0.025 | 0.023 | 0.039 | 0.068 | 0.091 |
| time_to_first_token | 198 | 578.101 | 571.093 | 861.944 | 889.036 | 893.33 |
| generation_total | 192 | 2077.631 | 2253.62 | 3826.102 | 4911.863 | 4959.998 |
| postprocessing | 192 | 0.904 | 0.957 | 1.675 | 2.173 | 2.186 |
| total | 198 | 2271.114 | 2429.735 | 3951.468 | 5325.847 | 5369.252 |

