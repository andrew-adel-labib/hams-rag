# Concurrency report

Before fine-tuning = profile `base`; after = profile `finetuned`. Same hardware, code, settings and test split (README sections 7.1 and 12). 60.0 s per level and mode, closed-loop users, answer cache bypassed (`no_cache`).

## Summary per mode and level

| Mode | Users | QPS before | after | avg ms before | after | p95 ms before | after | failures before | after | GPU peak GB before | after | host RAM used GB before | after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| quick_search | 1 | 153.53 | 172.99 | 6.5 | 5.8 | 8.9 | 7.4 | 0 | 0 | 25.2 | 25.3 | 21.1 | 20.4 |
| quick_search | 2 | 184.87 | 200.87 | 10.8 | 9.9 | 14.3 | 12.7 | 0 | 0 | 25.2 | 25.3 | 21.1 | 20.4 |
| quick_search | 4 | 163.28 | 181 | 24.5 | 22.1 | 30.8 | 26.5 | 0 | 0 | 25.2 | 25.3 | 21.1 | 20.4 |
| quick_search | 8 | 160.99 | 178.8 | 49.7 | 44.7 | 59.7 | 51.3 | 0 | 0 | 25.2 | 25.3 | 21.1 | 20.4 |
| quick_search | 16 | 155.58 | 175.63 | 102.8 | 91 | 118 | 99.4 | 0 | 0 | 25.2 | 25.3 | 21.1 | 20.4 |
| smart_ai_search | 1 | 0.55 | 0.33 | 1808.4 | 3055.1 | 5040.9 | 4621.8 | 0 | 0 | 25.2 | 25.3 | 21.1 | 20.4 |
| smart_ai_search | 2 | 1 | 0.99 | 1981.5 | 1998.8 | 5426.8 | 3333.1 | 0 | 0 | 25.2 | 25.3 | 21.1 | 20.4 |
| smart_ai_search | 4 | 1.48 | 1.5 | 2672.5 | 2623.7 | 6824.6 | 4392.3 | 0 | 0 | 26 | 26 | 21.1 | 20.4 |
| smart_ai_search | 8 | 1.86 | 2.02 | 4139.1 | 3914.6 | 10972.9 | 6520.7 | 0 | 0 | 26.1 | 26.1 | 21.1 | 20.5 |
| smart_ai_search | 16 | 2.35 | 2.38 | 6617.7 | 6627.1 | 17124.7 | 11663.8 | 0 | 0 | 26.3 | 26.4 | 21.1 | 20.5 |
| interactive | 1 | 0.39 | 0.41 | 2540.8 | 2416.9 | 5832.1 | 4692 | 0 | 0 | 26.3 | 26.4 | 21.1 | 20.5 |
| interactive | 2 | 0.63 | 0.87 | 3125.9 | 2303.6 | 7161.4 | 3993.9 | 0 | 0 | 26.3 | 26.4 | 21.1 | 20.5 |
| interactive | 4 | 1.15 | 1.36 | 3387.9 | 2907.2 | 7404.8 | 5126.8 | 0 | 0 | 26.3 | 26.4 | 21.1 | 20.5 |
| interactive | 8 | 1.77 | 1.86 | 4417.6 | 4162.3 | 9302.4 | 7335.5 | 0 | 0 | 26.3 | 26.5 | 21.1 | 20.5 |
| interactive | 16 | 2.19 | 2.45 | 6880.4 | 6453.9 | 14384.6 | 11908.9 | 0 | 0 | 26.5 | 26.5 | 21.1 | 20.5 |
| mixed | 1 | 1.23 | 1.23 | 812.5 | 810 | 5075.9 | 3264.7 | 0 | 0 | 26.5 | 26.5 | 21.1 | 20.5 |
| mixed | 2 | 2.27 | 2.41 | 874.4 | 815.8 | 4462.1 | 2957.6 | 0 | 0 | 26.5 | 26.5 | 21.1 | 20.5 |
| mixed | 4 | 3.59 | 3.72 | 1094.3 | 1055.9 | 6105.3 | 3699.4 | 0 | 0 | 26.5 | 26.5 | 21.1 | 20.5 |
| mixed | 8 | 4.97 | 4.95 | 1581.9 | 1587 | 7962.8 | 5743 | 0 | 0 | 26.5 | 26.5 | 21.1 | 20.5 |
| mixed | 16 | 5.94 | 6.22 | 2551.9 | 2524.2 | 12566.3 | 9865.4 | 0 | 0 | 26.5 | 26.5 | 21.1 | 20.5 |

Knee (highest users with Smart AI p95 < 4000 ms): before None, after 2.

GPU memory is what the processes reserve on both T4s together, not what they need: vLLM pre-allocates a fixed share of each GPU for its KV cache (README section 13). Host RAM is the whole VM, including the vLLM processes.

## Full report: before (base)

Source: `results/concurrency_base.md`.


Hardware: `{"platform": "Linux-6.18.55+-x86_64-with-glibc2.39", "python": "3.13.16", "cpu_model": "Intel(R) Xeon(R) CPU @ 2.00GHz", "cpu_logical_cores": 4, "gpus": [{"name": "Tesla T4", "memory_total": "15360 MiB", "driver": "580.178.04"}, {"name": "Tesla T4", "memory_total": "15360 MiB", "driver": "580.178.04"}], "ram_total_gb": 33.7}`

Answer cache: bypassed (`no_cache`): numbers measure retrieval + generation.

| Mode | Users | QPS | avg ms | p95 ms | p95 TTFT ms | failure rate | cache hits | GPU peak GB | host memory |
|---|---|---|---|---|---|---|---|---|---|
| quick_search | 1 | 153.535 | 6.506 | 8.878 | - | 0.0 | 0.0 | 25.2 | {"system_used_gb": 21.1} |
| quick_search | 2 | 184.866 | 10.811 | 14.334 | - | 0.0 | 0.0 | 25.2 | {"system_used_gb": 21.1} |
| quick_search | 4 | 163.279 | 24.486 | 30.787 | - | 0.0 | 0.0 | 25.2 | {"system_used_gb": 21.11} |
| quick_search | 8 | 160.986 | 49.67 | 59.745 | - | 0.0 | 0.0 | 25.2 | {"system_used_gb": 21.11} |
| quick_search | 16 | 155.579 | 102.757 | 118.0 | - | 0.0 | 0.0 | 25.2 | {"system_used_gb": 21.12} |
| smart_ai_search | 1 | 0.553 | 1808.399 | 5040.857 | 502.15 | 0.0 | 0.0 | 25.2 | {"system_used_gb": 21.12} |
| smart_ai_search | 2 | 1.004 | 1981.546 | 5426.807 | 586.633 | 0.0 | 0.0 | 25.22 | {"system_used_gb": 21.12} |
| smart_ai_search | 4 | 1.48 | 2672.549 | 6824.591 | 895.463 | 0.0 | 0.0 | 25.96 | {"system_used_gb": 21.13} |
| smart_ai_search | 8 | 1.862 | 4139.094 | 10972.855 | 1948.125 | 0.0 | 0.0 | 26.05 | {"system_used_gb": 21.13} |
| smart_ai_search | 16 | 2.351 | 6617.684 | 17124.677 | 3798.926 | 0.0 | 0.0 | 26.28 | {"system_used_gb": 21.14} |
| interactive | 1 | 0.394 | 2540.849 | 5832.138 | 726.777 | 0.0 | 0.0 | 26.28 | {"system_used_gb": 21.14} |
| interactive | 2 | 0.626 | 3125.926 | 7161.382 | 818.165 | 0.0 | 0.0 | 26.28 | {"system_used_gb": 21.14} |
| interactive | 4 | 1.149 | 3387.918 | 7404.819 | 1381.658 | 0.0 | 0.0 | 26.28 | {"system_used_gb": 21.14} |
| interactive | 8 | 1.77 | 4417.568 | 9302.385 | 2699.568 | 0.0 | 0.0 | 26.28 | {"system_used_gb": 21.14} |
| interactive | 16 | 2.187 | 6880.41 | 14384.582 | 3939.604 | 0.0 | 0.0 | 26.46 | {"system_used_gb": 21.15} |
| mixed | 1 | 1.231 | 812.464 | 5075.854 | 594.667 | 0.0 | 0.0 | 26.46 | {"system_used_gb": 21.14} |
| mixed | 2 | 2.269 | 874.353 | 4462.11 | 702.473 | 0.0 | 0.0 | 26.46 | {"system_used_gb": 21.15} |
| mixed | 4 | 3.591 | 1094.347 | 6105.289 | 936.621 | 0.0 | 0.0 | 26.46 | {"system_used_gb": 21.15} |
| mixed | 8 | 4.973 | 1581.924 | 7962.839 | 1418.892 | 0.0 | 0.0 | 26.46 | {"system_used_gb": 21.14} |
| mixed | 16 | 5.943 | 2551.913 | 12566.296 | 3531.857 | 0.0 | 0.0 | 26.46 | {"system_used_gb": 21.15} |

Knee (highest users with Smart AI p95 < 4000 ms): None


## Full report: after (finetuned)

Source: `results/concurrency_finetuned.md`.


Hardware: `{"platform": "Linux-6.18.55+-x86_64-with-glibc2.39", "python": "3.13.16", "cpu_model": "Intel(R) Xeon(R) CPU @ 2.00GHz", "cpu_logical_cores": 4, "gpus": [{"name": "Tesla T4", "memory_total": "15360 MiB", "driver": "580.178.04"}, {"name": "Tesla T4", "memory_total": "15360 MiB", "driver": "580.178.04"}], "ram_total_gb": 33.7}`

Answer cache: bypassed (`no_cache`): numbers measure retrieval + generation.

| Mode | Users | QPS | avg ms | p95 ms | p95 TTFT ms | failure rate | cache hits | GPU peak GB | host memory |
|---|---|---|---|---|---|---|---|---|---|
| quick_search | 1 | 172.992 | 5.775 | 7.401 | - | 0.0 | 0.0 | 25.28 | {"system_used_gb": 20.43} |
| quick_search | 2 | 200.865 | 9.95 | 12.65 | - | 0.0 | 0.0 | 25.28 | {"system_used_gb": 20.42} |
| quick_search | 4 | 180.996 | 22.09 | 26.519 | - | 0.0 | 0.0 | 25.28 | {"system_used_gb": 20.43} |
| quick_search | 8 | 178.797 | 44.724 | 51.266 | - | 0.0 | 0.0 | 25.28 | {"system_used_gb": 20.44} |
| quick_search | 16 | 175.631 | 91.036 | 99.367 | - | 0.0 | 0.0 | 25.28 | {"system_used_gb": 20.44} |
| smart_ai_search | 1 | 0.327 | 3055.057 | 4621.841 | 613.599 | 0.0 | 0.0 | 25.28 | {"system_used_gb": 20.45} |
| smart_ai_search | 2 | 0.991 | 1998.76 | 3333.128 | 671.396 | 0.0 | 0.0 | 25.3 | {"system_used_gb": 20.45} |
| smart_ai_search | 4 | 1.5 | 2623.701 | 4392.349 | 1097.037 | 0.0 | 0.0 | 26.03 | {"system_used_gb": 20.45} |
| smart_ai_search | 8 | 2.016 | 3914.601 | 6520.677 | 2239.627 | 0.0 | 0.0 | 26.15 | {"system_used_gb": 20.46} |
| smart_ai_search | 16 | 2.381 | 6627.06 | 11663.826 | 4916.067 | 0.0 | 0.0 | 26.45 | {"system_used_gb": 20.46} |
| interactive | 1 | 0.414 | 2416.871 | 4691.953 | 868.82 | 0.0 | 0.0 | 26.45 | {"system_used_gb": 20.48} |
| interactive | 2 | 0.868 | 2303.609 | 3993.924 | 1001.484 | 0.0 | 0.0 | 26.45 | {"system_used_gb": 20.48} |
| interactive | 4 | 1.363 | 2907.233 | 5126.763 | 1487.847 | 0.0 | 0.0 | 26.45 | {"system_used_gb": 20.47} |
| interactive | 8 | 1.856 | 4162.331 | 7335.488 | 2807.198 | 0.0 | 0.0 | 26.46 | {"system_used_gb": 20.48} |
| interactive | 16 | 2.451 | 6453.94 | 11908.936 | 5046.741 | 0.0 | 0.0 | 26.47 | {"system_used_gb": 20.47} |
| mixed | 1 | 1.234 | 810.05 | 3264.71 | 599.962 | 0.0 | 0.0 | 26.47 | {"system_used_gb": 20.48} |
| mixed | 2 | 2.41 | 815.811 | 2957.617 | 998.022 | 0.0 | 0.0 | 26.47 | {"system_used_gb": 20.48} |
| mixed | 4 | 3.72 | 1055.867 | 3699.435 | 1113.768 | 0.0 | 0.0 | 26.47 | {"system_used_gb": 20.48} |
| mixed | 8 | 4.953 | 1587.005 | 5743.024 | 1971.178 | 0.0 | 0.0 | 26.47 | {"system_used_gb": 20.48} |
| mixed | 16 | 6.225 | 2524.235 | 9865.423 | 4118.322 | 0.0 | 0.0 | 26.47 | {"system_used_gb": 20.48} |

Knee (highest users with Smart AI p95 < 4000 ms): 2

