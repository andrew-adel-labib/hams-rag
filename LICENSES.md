# Licenses

Verify every entry on its official page on submission day and record the date checked.
Replace ≈ sizes with values measured on your machine (`du -sh models/*`, `nvidia-smi`).

## Models
| Model | Role | License | Commercial use | Disk | VRAM (serving) |
|---|---|---|---|---|---|
| BAAI/bge-m3 (+ fine-tune) | embedder | MIT | yes | ≈1.1 GB FP16 | ≈1.5 GB |
| BAAI/bge-reranker-v2-m3 (+ fine-tune) | reranker | Apache-2.0 | yes | ≈1.1 GB FP16 | ≈2 GB |
| Qwen/Qwen3-4B / Qwen3-4B-AWQ (+ LoRA) | generator | Apache-2.0 | yes | ≈2.7 GB AWQ | ≈12 GB reserved incl. KV cache |
| Qwen/Qwen3-4B (T4 variant) | generator (alt.) | Apache-2.0 | yes | ≈2.6 GB AWQ | — |
| Qwen/Qwen3-1.7B (+ LoRA) | rewriter | Apache-2.0 | yes | ≈3.4 GB BF16 | ≈2.9 GB |
| Qwen3-32B-AWQ / Qwen3-14B-AWQ | data teacher (offline) | Apache-2.0 | yes | — | — |
| RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-quantized.w4a16 | evaluation judge (offline, L4 / Docker) | Apache-2.0 | yes | ≈15 GB | whole GPU, stack stopped |
| stelterlab/Mistral-Small-24B-Instruct-2501-AWQ | evaluation judge (offline, 2× T4 / native) | Apache-2.0 | yes | ≈14 GB | both T4s (tensor parallel), stack stopped |

## Datasets
| Dataset | Use | License |
|---|---|---|
| Hams KB-RAG (synthetic, this project) | train / eval | project license (below) |
| MIRACL ar/en (miracl/miracl; read from the parquet mirror Cohere/miracl-{ar,en}-queries-22-12, same queries and judgements, embeddings dropped) | regularizer, OOD eval, latency distractors | Apache-2.0 |
| Not used: mMARCO (MS MARCO terms are non-commercial), NLLB for translation (CC-BY-NC) | — | — |

## Software and containers
| Component | License |
|---|---|
| Qdrant (container image, and the static release binary used by `--native`) | Apache-2.0 |
| Tantivy / tantivy-py | MIT |
| vLLM | Apache-2.0 |
| Text-Embeddings-Inference | Apache-2.0 |
| Valkey | BSD-3-Clause |
| FastAPI / Starlette / Uvicorn / Pydantic | MIT / BSD-3 |
| sentence-transformers, transformers, peft, trl, datasets, accelerate | Apache-2.0 |
| PyStemmer (Snowball) | BSD / MIT |
| pypdf, python-docx, BeautifulSoup | BSD / MIT / MIT |
| sacrebleu | Apache-2.0 |
| bitsandbytes | MIT |
| uv (creates the separate vLLM environment for `--native`) | Apache-2.0 / MIT |

## Benchmark hardware
The brief names one NVIDIA L4 (24 GB). The published results were measured on a free Kaggle notebook with
2× NVIDIA T4 (16 GB) without Docker (README §7.1); `results/environment_<run>.json` records each run's hardware.
Kaggle's terms of use apply to that compute.

## This project
Code: choose and state a license (e.g. Apache-2.0) before publishing. Synthetic data: same license.
