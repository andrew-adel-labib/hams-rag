# Datasheet: Hams KB-RAG dataset

Structure follows "Datasheets for Datasets" (Gebru et al.). Counts come from
`data/dataset_stats.json`, written by `scripts/prepare_data.py`; update this file from it after the final run.

## Motivation
Train and evaluate retrieval (embedder, reranker), grounded generation and multi-turn rewriting for a
bilingual Arabic/English enterprise knowledge bank. Public Arabic retrieval sets are Wikipedia-style, while
this task needs policy/FAQ/pricing content with numbers, codes, confusable sections, mixed-language text
and cross-lingual pairs, so the core data is synthetic and controlled.

## Composition
- **World bible** (`data/bible/company.yaml`): curated facts about a fictional Saudi furniture retailer
  ("Hams Home"): topics → sections → facts with Arabic/English statements, questions (ar, en, dialect,
  mixed), bilingual answers, match strings and confuser groups. Seed: 9 topics, 26 facts; the teacher run
  expands it (`--expand-topics`), validated by schema.
- **Corpus** (`data/corpus/`): one document per topic in its assigned language (ar / en / mixed), as
  Markdown, DOCX or HTML; Eastern digits in ~40% of Arabic documents; page markers; sections.
- **Retrieval sets** (`train/validation/test.jsonl`): `query`, `query_language`, `bucket`, `tags`,
  `positive_chunk_ids`, `fact_ids`, `designed_negative_chunk_ids`, `bm25_negative_chunk_ids`, `doc_id`, `aug_type`.
- **QA sets** (`qa_validation.jsonl`, `qa_test.jsonl`): question, reference answer (with `[1]`), gold chunks,
  `answerable` (~15% false with reference `NOT_FOUND`).
- **Conversations** (`conversations_*.jsonl`): turns with `query`, `gold_rewrite`, `language`, gold chunks,
  reference answers; ≥30% switch language.
- **Follow-up questions** (`chunk_questions.jsonl`): per-chunk questions served as suggestions.

| Split | Queries | Buckets | Source |
|---|---|---|---|
| train / validation / test | _fill from dataset_stats.json_ | ar, en, mixed, dialect, xl_ar2en, xl_en2ar | template + teacher |

## Collection / generation process
1. Bible curated by hand (seed) and expanded by the teacher (open model, e.g. Qwen3-32B-AWQ), schema-validated.
2. Documents rendered from facts; with `--llm-prose` the teacher rewrites section prose, and a fact check keeps
   the prose only if every match string (numbers as whole tokens) survives.
3. Chunked with the **serving** chunker, so chunk ids match the live index.
4. Fact → chunk mapping by match strings; positives = every chunk holding the fact.
5. Queries: template questions from the bible + teacher-generated queries per chunk (7 types).
6. Filters, in order: length (2–80 words), language, deduplication, overlap cap (≤70% stem overlap for
   non-keyword queries), teacher answerability judge. Acceptance per filter is in `dataset_stats.json`.
7. Hard negatives: designed confusers (same group, other entity) + BM25 negatives; chunks sharing a fact
   with a positive are never negatives. Mined negatives are added at training time on the train split only.
8. Document-level split 70/10/20 stratified by language; augmentation on train only (≤30%).

## Quality review
- Automatic: schema validation, fact check of prose, filters above, number-consistency checks.
- Manual: 300 test queries (gold subset) verified by hand; 150 reference answers; 50 conversations.
  Record the acceptance rate and the main fix types here: _fill_.

## Uses and limitations
- Synthetic, single fictional company: absolute scores will be higher than on messy real documents.
- The teacher and the generator are both Qwen models; mitigated by a hand-verified subset and MIRACL as an
  out-of-domain check.
- Dialect covers Saudi phrasing only, and only at query level.

## Distribution and license
Synthetic data: released under the project license (see `LICENSES.md`); generated with Apache-2.0 models
whose licenses do not restrict outputs. MIRACL (Apache-2.0) is downloaded by script, not redistributed.
Exact dataset version: the HF dataset repo tag + `data/splits/manifest.json` hashes.
