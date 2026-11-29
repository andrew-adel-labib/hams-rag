# Latency report

Hardware: `{"platform": "Linux-6.18.55+-x86_64-with-glibc2.39", "python": "3.13.16", "cpu_model": "Intel(R) Xeon(R) CPU @ 2.00GHz", "cpu_logical_cores": 4, "gpus": [{"name": "Tesla T4", "memory_total": "15360 MiB", "driver": "580.178.04"}, {"name": "Tesla T4", "memory_total": "15360 MiB", "driver": "580.178.04"}], "ram_total_gb": 33.7}`

## quick_search@inprocess

| Stage | avg | p50 | p95 | max |
|---|---|---|---|---|
| preprocessing | 0.119 | 0.105 | 0.208 | 0.602 |
| search | 0.175 | 0.163 | 0.273 | 0.45 |
| postprocessing | 2.847 | 3.123 | 4.277 | 8.801 |
| total | 3.162 | 3.416 | 4.676 | 9.338 |
| end_to_end_incl_serialization | 3.24 | 3.496 | 4.772 | 9.499 |


## settings


## smart_ai_search@inprocess

| Stage | avg | p50 | p95 | max |
|---|---|---|---|---|
| preprocessing | 0.079 | 0.069 | 0.142 | 0.212 |
| retrieval | 16.337 | 7.881 | 35.136 | 410.313 |
| time_to_first_result | 16.436 | 7.95 | 35.251 | 410.402 |
| rerank | 128.817 | 133.002 | 154.656 | 173.925 |
| prompt_build | 0.021 | 0.02 | 0.035 | 0.075 |
| time_to_first_token | 447.308 | 414.816 | 617.929 | 868.929 |
| generation_total | 2323.539 | 2316.078 | 3918.332 | 8378.147 |
| postprocessing | 1.036 | 1.039 | 1.871 | 3.125 |
| total | 2470.177 | 2465.834 | 4039.645 | 8563.685 |

- retrieve 10/leg, rerank 5: p95 53.384 ms
- retrieve 10/leg, rerank 10: p95 60.632 ms
- retrieve 10/leg, rerank 20: p95 85.509 ms
- retrieve 20/leg, rerank 5: p95 36.068 ms
- retrieve 20/leg, rerank 10: p95 61.648 ms
- retrieve 20/leg, rerank 20: p95 112.349 ms
- retrieve 20/leg, rerank 40: p95 175.032 ms
- retrieve 50/leg, rerank 5: p95 37.174 ms
- retrieve 50/leg, rerank 10: p95 64.32 ms
- retrieve 50/leg, rerank 20: p95 118.459 ms
- retrieve 50/leg, rerank 40: p95 215.996 ms
- retrieve 100/leg, rerank 5: p95 41.067 ms
- retrieve 100/leg, rerank 10: p95 67.706 ms
- retrieve 100/leg, rerank 20: p95 124.487 ms
- retrieve 100/leg, rerank 40: p95 229.46 ms

## interactive@inprocess

| Stage | avg | p50 | p95 | max |
|---|---|---|---|---|
| query_rewrite | 48.06 | 0.07 | 285.374 | 377.46 |
| preprocessing | 0.002 | 0.001 | 0.003 | 0.019 |
| retrieval | 12.17 | 7.545 | 35.615 | 39.414 |
| time_to_first_result | 60.412 | 7.777 | 320.88 | 411.111 |
| rerank | 114.148 | 115.36 | 148.194 | 154.681 |
| prompt_build | 0.022 | 0.02 | 0.044 | 0.08 |
| time_to_first_token | 499.875 | 491.582 | 792.426 | 889.906 |
| generation_total | 2087.68 | 2304.239 | 3895.559 | 4691.202 |
| postprocessing | 0.857 | 0.936 | 1.629 | 2.212 |
| total | 2201.432 | 2411.595 | 4039.788 | 4934.458 |


## corpus_scaling

- corpus 1000: quick p95 6.568 ms, retrieval+rerank p95 428.494 ms
- corpus 10000: quick p95 9.429 ms, retrieval+rerank p95 290.342 ms
- corpus 100000: quick p95 22.254 ms, retrieval+rerank p95 400.818 ms

## quick_search@http

Client end-to-end: avg 5.834 · p50 6.122 · p95 7.298 · max 12.104 ms; failures 0

| Stage | avg | p50 | p95 | max |
|---|---|---|---|---|
| preprocessing | 0.139 | 0.126 | 0.22 | 0.788 |
| search | 0.173 | 0.163 | 0.254 | 0.617 |
| postprocessing | 2.868 | 3.163 | 4.247 | 8.42 |
| total | 3.205 | 3.509 | 4.617 | 8.954 |


## smart_ai_search@http

Client end-to-end: avg 2341.397 · p50 2381.94 · p95 3992.458 · max 6004.633 ms; client TTFT p95 610.253 ms; failures 0

| Stage | avg | p50 | p95 | max |
|---|---|---|---|---|
| preprocessing | 0.095 | 0.087 | 0.155 | 0.257 |
| retrieval | 14.794 | 7.148 | 33.576 | 49.064 |
| time_to_first_result | 14.908 | 7.289 | 33.661 | 49.162 |
| rerank | 128.734 | 133.873 | 154.477 | 173.342 |
| prompt_build | 0.021 | 0.019 | 0.034 | 0.088 |
| time_to_first_token | 432.233 | 402.094 | 608.037 | 763.437 |
| generation_total | 2273.09 | 2268.614 | 3891.895 | 5849.378 |
| postprocessing | 1.078 | 1.08 | 1.87 | 2.82 |
| total | 2338.621 | 2379.097 | 3989.647 | 6001.682 |


## interactive@http

Client end-to-end: avg 2273.652 · p50 2432.45 · p95 3954.001 · max 5371.583 ms; client TTFT p95 863.907 ms; failures 0

| Stage | avg | p50 | p95 | max |
|---|---|---|---|---|
| query_rewrite | 142.339 | 198.213 | 333.931 | 374.241 |
| preprocessing | 0.002 | 0.002 | 0.003 | 0.013 |
| retrieval | 11.301 | 6.51 | 35.741 | 50.075 |
| time_to_first_result | 153.831 | 211.833 | 351.3 | 390.278 |
| rerank | 99.365 | 96.167 | 145.514 | 151.741 |
| prompt_build | 0.025 | 0.023 | 0.039 | 0.091 |
| time_to_first_token | 578.101 | 571.093 | 861.944 | 893.33 |
| generation_total | 2077.631 | 2253.62 | 3826.102 | 4959.998 |
| postprocessing | 0.904 | 0.957 | 1.675 | 2.186 |
| total | 2271.114 | 2429.735 | 3951.468 | 5369.252 |

