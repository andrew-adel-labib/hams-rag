# Latency report

Hardware: `{"platform": "Linux-6.18.55+-x86_64-with-glibc2.39", "python": "3.13.16", "cpu_model": "Intel(R) Xeon(R) CPU @ 2.00GHz", "cpu_logical_cores": 4, "gpus": [{"name": "Tesla T4", "memory_total": "15360 MiB", "driver": "580.178.04"}, {"name": "Tesla T4", "memory_total": "15360 MiB", "driver": "580.178.04"}], "ram_total_gb": 33.7}`

All values in milliseconds; `n` = measured requests (warm-up excluded).

## Settings

- Profile `base`; answer cache off for in-process runs; HTTP runs send `no_cache`.
- Retrieval: BM25 top 50 + dense top 50 per leg, RRF k=60 (weights dense 1.0 / BM25 1.0), rerank top 20, final top 5 passed to the LLM.
- Context budget: 2500 tokens in total, 700 per chunk; answer cap 160 tokens.
- Batching: one query per request; the reranker scores all 20 candidates of a query in one batch; vLLM batches concurrent requests continuously.
- Streaming: server-sent events (TTFT = first answer token at the client).
- Chunking: 160 target / 240 max words, 30 overlap.
- Maximum input length tested: 184 characters ("I have a large carpet that needs cleaning, but I delivered it late and it was contaminated with some unauthorized materials. What will be the total cost including all possible charges?").
- Benchmark process memory (RSS): 60.4 MB.

## quick_search@inprocess

| Stage | n | avg | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| preprocessing | 600 | 0.114 | 0.104 | 0.194 | 0.247 | 0.286 |
| search | 600 | 0.165 | 0.159 | 0.235 | 0.292 | 0.335 |
| postprocessing | 600 | 2.756 | 3.126 | 4.074 | 4.322 | 4.967 |
| total | 600 | 3.056 | 3.434 | 4.431 | 4.675 | 5.259 |
| end_to_end_incl_serialization | 600 | 3.131 | 3.512 | 4.544 | 4.761 | 5.337 |

## smart_ai_search@inprocess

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

## interactive@inprocess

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

## corpus_scaling

Latency vs corpus size (p95 ms):

| Chunks | Quick Search | Retrieval + rerank |
|---|---|---|
| 1000 | 6.927 | 254.695 |
| 10000 | 9.341 | 304.714 |
| 100000 | 27.499 | 438.165 |

## quick_search@http

Client end-to-end (n=600): avg 5.882 · p50 6.15 · p95 7.485 · p99 10.252 · max 13.708 ms; failures 0

| Stage | n | avg | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|
| preprocessing | 600 | 0.14 | 0.127 | 0.228 | 0.321 | 0.556 |
| search | 600 | 0.178 | 0.166 | 0.27 | 0.362 | 0.461 |
| postprocessing | 600 | 2.898 | 3.253 | 4.261 | 6.166 | 8.898 |
| total | 600 | 3.241 | 3.602 | 4.661 | 6.714 | 9.732 |

## smart_ai_search@http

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

## interactive@http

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
