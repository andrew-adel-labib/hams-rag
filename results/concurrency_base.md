# Concurrency report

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
