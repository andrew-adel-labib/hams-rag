# Demo video: recording script (5–8 minutes)

Every item the brief requires for the video, in recording order, with the exact queries. The video shows the
real stack in its recommended configuration (`ft_retrieval`, README section 12), not slides.

## Before recording (not filmed)

On Kaggle (2× T4, internet on, `HF_TOKEN` secret), open `notebooks/kaggle_benchmark.ipynb` in an
**interactive** session, set `RUN_MODE = "ablation"`, and run the cells up to and including
*5) Inputs from the Hub* (clone, install, login, native tools, dataset, models, LoRA merge). Then start the
recommended configuration (fine-tuned retrieval and rewriter, base generator) in a new cell:

```python
run("python tasks.py serve prepare --native --profile ft_retrieval")
```

Optional, to film the web UI instead of the CLI: start a temporary public tunnel to the API and open the printed
`https://….trycloudflare.com` address in your browser. Stop the cell after recording; the URL dies with it.

```python
import subprocess
run("wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /tmp/cf && chmod +x /tmp/cf")
tunnel = subprocess.Popen(["/tmp/cf", "tunnel", "--url", "http://localhost:8000"])
```

With the CLI, each query below is one cell:
`!python scripts/infer.py --api http://localhost:8000 --mode MODE --query "QUERY"`.

## Shots

| # | Show | Mode | Query | Requirement covered |
|---|---|---|---|---|
| 1 | README top: architecture, Hugging Face links (20 s) | — | — | context |
| 2 | Ingest new documents: `!python scripts/ingest.py --api http://localhost:8000 --path demo/sample_docs/` | — | — | knowledge bank ingested |
| 3 | Ranked snippets with document, page, score, latency | quick_search | `سياسة الاسترجاع` | Arabic |
| 4 | | quick_search | `Premium P1 tickets weekend response time` | English |
| 5 | Answer with citations | smart_ai_search | `كم مدة الضمان على غرف النوم؟` | Arabic, numbers |
| 6 | | smart_ai_search | `What is the SLA for premium support tickets?` | English |
| 7 | | smart_ai_search | `أبغى أعرف الـ pricing حق الباقة المؤسسية` | mixed Arabic/English |
| 8 | | smart_ai_search | `كم الـ response time للـ Premium P1 tickets؟` | mixed Arabic/English |
| 9 | Arabic question, English source cited | smart_ai_search | `كم مسمار مطلوب لتركيب اللوحات الجانبية؟` | cross-lingual |
| 10 | English question, Arabic source cited | smart_ai_search | `How many pieces are in a premium wardrobe?` | cross-lingual |
| 11 | | smart_ai_search | `If my order arrives more than ten business days late and it was a custom-made product, can I still cancel it and get a full refund, and how long does the refund take to reach my card?` | long question, English, dates |
| 12 | "Not found" instead of a guess | smart_ai_search | `هل تبيعون السيارات المستعملة؟` | no hallucination |
| 13 | Session: show `session_id`, `turn`, `rewritten_query`, follow-up suggestions | interactive | `كم رسوم التركيب؟` (add `--session new`) | multi-turn, Arabic |
| 14 | Same session (pass its `session_id`) | interactive | `وللأدوار العالية بدون مصعد؟` | follow-up reference, memory |
| 15 | Same session, switch language | interactive | `And how long is the warranty on bedroom sets?` | code-switching, English |
| 16 | `latency_ms` of one Smart AI answer, then `results/latency_report.md` (p95 summary table) | — | — | latency |
| 17 | `results/before_after.md` (table and conclusion), then the table in `results/ablation.md`: why the recommended configuration drops the generator LoRA | — | — | before vs after |

Totals: Arabic 6 (3, 5, 9, 12, 13, 14), English 5 (4, 6, 10, 11, 15), mixed 2 (7, 8); cross-lingual 2; one
long question; numbers, prices and dates in 5, 6, 11 and 14; citations visible on every Smart AI and
Interactive answer.

Say once, on screen or aloud, that the recording runs on Kaggle 2× T4 (README section 7.1), so latencies are T4
numbers.
