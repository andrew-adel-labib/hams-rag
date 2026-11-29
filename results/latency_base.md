# Latency report

Hardware: `{"platform": "Linux-6.18.55+-x86_64-with-glibc2.39", "python": "3.13.16", "cpu_model": "Intel(R) Xeon(R) CPU @ 2.00GHz", "cpu_logical_cores": 4, "gpus": [{"name": "Tesla T4", "memory_total": "15360 MiB", "driver": "580.178.04"}, {"name": "Tesla T4", "memory_total": "15360 MiB", "driver": "580.178.04"}], "ram_total_gb": 33.7}`

## quick_search@inprocess

| Stage | avg | p50 | p95 | max |
|---|---|---|---|---|
| preprocessing | 0.114 | 0.104 | 0.194 | 0.286 |
| search | 0.165 | 0.159 | 0.235 | 0.335 |
| postprocessing | 2.756 | 3.126 | 4.074 | 4.967 |
| total | 3.056 | 3.434 | 4.431 | 5.259 |
| end_to_end_incl_serialization | 3.131 | 3.512 | 4.544 | 5.337 |


## settings


## smart_ai_search@inprocess

| Stage | avg | p50 | p95 | max |
|---|---|---|---|---|
| preprocessing | 0.077 | 0.069 | 0.134 | 0.208 |
| retrieval | 16.027 | 7.872 | 34.245 | 411.661 |
| time_to_first_result | 16.121 | 7.976 | 34.418 | 411.742 |
| rerank | 126.336 | 127.589 | 155.182 | 171.466 |
| prompt_build | 0.021 | 0.02 | 0.032 | 0.101 |
| time_to_first_token | 427.838 | 391.608 | 600.602 | 2183.982 |
| generation_total | 2755.097 | 2048.189 | 7207.468 | 10016.044 |
| postprocessing | 1.447 | 1.184 | 3.203 | 5.94 |
| total | 2899.35 | 2202.8 | 7364.695 | 10180.436 |

- retrieve 10/leg, rerank 5: p95 48.041 ms
- retrieve 10/leg, rerank 10: p95 61.449 ms
- retrieve 10/leg, rerank 20: p95 83.902 ms
- retrieve 20/leg, rerank 5: p95 36.545 ms
- retrieve 20/leg, rerank 10: p95 61.772 ms
- retrieve 20/leg, rerank 20: p95 112.461 ms
- retrieve 20/leg, rerank 40: p95 178.778 ms
- retrieve 50/leg, rerank 5: p95 37.87 ms
- retrieve 50/leg, rerank 10: p95 63.05 ms
- retrieve 50/leg, rerank 20: p95 116.931 ms
- retrieve 50/leg, rerank 40: p95 211.266 ms
- retrieve 100/leg, rerank 5: p95 40.723 ms
- retrieve 100/leg, rerank 10: p95 65.483 ms
- retrieve 100/leg, rerank 20: p95 121.797 ms
- retrieve 100/leg, rerank 40: p95 221.35 ms

## interactive@inprocess

| Stage | avg | p50 | p95 | max |
|---|---|---|---|---|
| query_rewrite | 49.902 | 0.069 | 270.599 | 1366.983 |
| preprocessing | 0.001 | 0.001 | 0.002 | 0.003 |
| retrieval | 11.079 | 7.511 | 33.977 | 36.289 |
| time_to_first_result | 61.165 | 7.815 | 294.479 | 1399.159 |
| rerank | 117.392 | 116.368 | 150.906 | 162.483 |
| prompt_build | 0.022 | 0.02 | 0.038 | 0.081 |
| time_to_first_token | 443.238 | 436.919 | 647.118 | 1756.185 |
| generation_total | 3084.987 | 2476.58 | 6974.166 | 9510.512 |
| postprocessing | 1.288 | 1.148 | 2.83 | 4.93 |
| total | 3079.536 | 2565.625 | 7190.617 | 9658.216 |


## corpus_scaling

- corpus 1000: quick p95 6.927 ms, retrieval+rerank p95 254.695 ms
- corpus 10000: quick p95 9.341 ms, retrieval+rerank p95 304.714 ms
- corpus 100000: quick p95 27.499 ms, retrieval+rerank p95 438.165 ms

## quick_search@http

Client end-to-end: avg 5.882 · p50 6.15 · p95 7.485 · max 13.708 ms; failures 0

| Stage | avg | p50 | p95 | max |
|---|---|---|---|---|
| preprocessing | 0.14 | 0.127 | 0.228 | 0.556 |
| search | 0.178 | 0.166 | 0.27 | 0.461 |
| postprocessing | 2.898 | 3.253 | 4.261 | 8.898 |
| total | 3.241 | 3.602 | 4.661 | 9.732 |


## smart_ai_search@http

Client end-to-end: avg 2156.337 · p50 1647.841 · p95 5740.338 · max 8102.866 ms; client TTFT p95 555.75 ms; failures 0

| Stage | avg | p50 | p95 | max |
|---|---|---|---|---|
| preprocessing | 0.096 | 0.086 | 0.158 | 0.259 |
| retrieval | 15.024 | 7.294 | 34.635 | 49.786 |
| time_to_first_result | 15.139 | 7.401 | 34.731 | 49.886 |
| rerank | 126.54 | 124.265 | 156.265 | 172.523 |
| prompt_build | 0.023 | 0.021 | 0.039 | 0.082 |
| time_to_first_token | 382.986 | 359.171 | 553.252 | 607.861 |
| generation_total | 2126.972 | 1593.304 | 5628.89 | 7940.501 |
| postprocessing | 1.5 | 1.265 | 3.418 | 5.991 |
| total | 2153.523 | 1645.091 | 5737.723 | 8099.835 |


## interactive@http

Client end-to-end: avg 2491.285 · p50 2076.023 · p95 5652.408 · max 7545.23 ms; client TTFT p95 710.244 ms; failures 0

| Stage | avg | p50 | p95 | max |
|---|---|---|---|---|
| query_rewrite | 141.513 | 173.203 | 306.866 | 1534.283 |
| preprocessing | 0.003 | 0.003 | 0.004 | 0.023 |
| retrieval | 11.252 | 7.017 | 37.829 | 42.632 |
| time_to_first_result | 152.982 | 184.615 | 331.48 | 1573.897 |
| rerank | 109.557 | 108.476 | 147.174 | 156.137 |
| prompt_build | 0.03 | 0.027 | 0.047 | 0.08 |
| time_to_first_token | 507.603 | 517.15 | 707.979 | 1909.095 |
| generation_total | 2364.903 | 1924.496 | 5354.481 | 7420.01 |
| postprocessing | 1.452 | 1.313 | 3.071 | 5.209 |
| total | 2488.395 | 2073.155 | 5649.416 | 7542.301 |

