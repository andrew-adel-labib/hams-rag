# Concurrency report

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
