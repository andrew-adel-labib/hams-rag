# Licenses

Licenses as stated on each model's or project's official page. Disk sizes follow from the parameter count
(2 bytes per parameter in FP16); VRAM is what the benchmarked 2× T4 deployment reserves (README sections 4 and 13).

## Models
| Model | Role | License | Commercial use | Disk | VRAM (serving) |
|---|---|---|---|---|---|
| BAAI/bge-m3 (+ fine-tune [AndrOidBB7/hams-bge-m3-ft](https://huggingface.co/AndrOidBB7/hams-bge-m3-ft)) | embedder | MIT | yes | 568M params: 1.1 GB FP16 | ≈1.1 GB (in the API process) |
| BAAI/bge-reranker-v2-m3 (+ fine-tune [AndrOidBB7/hams-reranker-ft](https://huggingface.co/AndrOidBB7/hams-reranker-ft)) | reranker | Apache-2.0 | yes | 568M params: 1.1 GB FP16 | ≈1.1 GB + activations |
| Qwen/Qwen3-4B (+ LoRA [AndrOidBB7/hams-qwen3-rag-lora](https://huggingface.co/AndrOidBB7/hams-qwen3-rag-lora)) | generator | Apache-2.0 | yes | 4.0B params: 8 GB FP16; adapter 33M params | 12.8 GB reserved on one T4 (weights + KV cache) |
| Qwen/Qwen3-4B-AWQ | generator, L4 / Docker path (not benchmarked) | Apache-2.0 | yes | ≈2.7 GB AWQ INT4 | 0.45 of 24 GB reserved |
| Qwen/Qwen3-1.7B (+ LoRA [AndrOidBB7/hams-rewriter-lora](https://huggingface.co/AndrOidBB7/hams-rewriter-lora)) | rewriter | Apache-2.0 | yes | 1.7B params: ≈3.4 GB FP16; adapter 17M params | 6 GB reserved on one T4 |
| Qwen3-32B-AWQ / Qwen3-14B-AWQ | data teacher (offline) | Apache-2.0 | yes | — | — |
| RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-quantized.w4a16 | evaluation judge (offline, L4 / Docker) | Apache-2.0 | yes | ≈15 GB | whole GPU, stack stopped |
| stelterlab/Mistral-Small-24B-Instruct-2501-AWQ | evaluation judge (offline, 2× T4 / native) | Apache-2.0 | yes | ≈14 GB | both T4s (tensor parallel), stack stopped |

## Datasets
| Dataset | Use | License |
|---|---|---|
| Hams KB-RAG (synthetic, this project; [AndrOidBB7/hams-kb-rag](https://huggingface.co/datasets/AndrOidBB7/hams-kb-rag), also in `data/`) | train / eval | Apache-2.0 (this project) |
| MIRACL v1.0 Arabic (miracl/miracl topics + qrels, miracl/miracl-corpus passages; raw files, no loading script) | regularizer, OOD eval, latency distractors | Apache-2.0 |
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
2× NVIDIA T4 (16 GB) without Docker (README section 7.1); `results/environment_<run>.json` records each run's hardware.
Kaggle's terms of use apply to that compute.

## This project
Code and the synthetic dataset are released under the Apache License 2.0 ([`LICENSE`](LICENSE)). The fine-tuned
models inherit the license of their base model (MIT for the embedder, Apache-2.0 for the others).
