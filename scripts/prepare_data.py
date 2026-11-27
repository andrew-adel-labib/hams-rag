#!/usr/bin/env python
"""Build the knowledge-bank corpus and every training / evaluation set from the world bible.

    # deterministic, no LLM (CI / smoke / laptop): seconds
    python scripts/prepare_data.py --llm none

    # full synthetic dataset with an open teacher LLM served by vLLM (OpenAI-compatible)
    python scripts/prepare_data.py --llm openai --teacher-url http://localhost:8000/v1 \
        --teacher-model Qwen/Qwen3-32B-AWQ --expand-topics 80

Outputs (data/):
  corpus/*.md|.docx|.html            knowledge-bank documents (front matter, pages, sections)
  train.jsonl validation.jsonl test.jsonl     query -> positive chunk ids (+ hard negatives)
  qa_validation.jsonl qa_test.jsonl  question -> reference answer (+ unanswerable)
  conversations_{train,validation,test}.jsonl multi-turn traces with gold rewrites
  chunk_questions.jsonl              per-chunk questions (suggested follow-ups)
  splits/manifest.json               document split + SHA-256 of every file (frozen)
  dataset_stats.json                 counts per split/bucket + filter acceptance rates

Chunk ids are produced with the SAME chunker/config as serving, so they match build_index.py.
If you change `chunking` in serving_config.yaml, re-run this script.
"""
import argparse
import hashlib
import io
import json
import random
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import _bootstrap
import yaml

from hams_rag.config import load_settings
from hams_rag.data.bible import Bible, load_bible, statement_for
from hams_rag.data.builders import (
    add_hard_negatives,
    augment,
    build_qa,
    filter_examples,
    llm_examples,
    map_facts_to_chunks,
    split_counts,
    split_documents,
    template_conversations,
    template_examples,
)
from hams_rag.data.render import render_topic
from hams_rag.knowledge_base import KnowledgeBase


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------- bible expansion
PROMPT_EXPAND = """Here are example topics from the knowledge base of a fictional Saudi furniture retailer, in YAML:
{examples}
Write ONE new topic in exactly the same schema about: {theme}.
Rules: language "{language}"; 2-4 sections; sections that are variants of each other share the same "group";
every fact has realistic numbers/prices/dates/names; "match" lists 1-3 exact strings from the statement;
"statement" has key "{stmt_key}"; questions in ar, en (and dialect for some); answers in ar and en.
Use new ids prefixed with "{prefix}". Output JSON only (same structure as the YAML)."""

THEMES = ["office chairs ergonomics guide", "kitchen cabinet ordering process", "custom curtains measurement service",
          "corporate bulk orders", "assembly instructions for wardrobes", "store pickup policy", "price-match guarantee",
          "damaged item claims", "smart beds troubleshooting", "outdoor furniture care", "B2B invoicing and VAT",
          "employee discount policy", "showroom appointment booking", "mattress trial period", "lighting products FAQ",
          "children furniture safety", "rug cleaning service", "furniture rental for events", "gift registry",
          "Ramadan and Eid campaign rules", "warehouse clearance sale terms", "corporate account onboarding",
          "IT helpdesk for store staff", "privacy policy for customer data", "installation technician code of conduct"]


def expand_bible(bible: Bible, teacher, n_topics: int, seed: int) -> Bible:
    rng = random.Random(seed)
    examples = yaml.safe_dump([t.model_dump() for t in bible.topics[:2]], allow_unicode=True, sort_keys=False)
    langs = ["ar"] * 4 + ["en"] * 4 + ["mixed"] * 2
    jobs = []
    for i in range(n_topics):
        lang = rng.choice(langs)
        jobs.append(dict(theme=THEMES[i % len(THEMES)] + (f" (variant {i // len(THEMES) + 1})" if i >= len(THEMES) else ""),
                         language=lang, stmt_key="mixed" if lang == "mixed" else lang, prefix=f"t{i:03d}_"))

    from hams_rag.data.bible import Topic

    def one(job):
        data = teacher.json("You write structured enterprise knowledge in JSON.",
                            PROMPT_EXPAND.format(examples=examples, **job), validate=lambda d: isinstance(d, dict))
        if not data:
            return None
        data.setdefault("language", job["language"])
        data["id"] = job["prefix"] + str(data.get("id", "topic")).replace(" ", "_")[:30]
        data.setdefault("source", f"kb/generated/{data['id']}.pdf")
        data.setdefault("doc_type", "policy")
        data["eastern_digits"] = job["language"] == "ar" and rng.random() < 0.4
        try:
            return Topic(**data)
        except Exception:
            return None

    new = [t for t in teacher.map(one, jobs) if t is not None]
    seen = {f.id for _, _, f in bible.facts()}
    clean = []
    for t in new:  # drop topics with colliding fact ids
        ids = [f.id for s in t.sections for f in s.facts]
        if seen.isdisjoint(ids) and len(set(ids)) == len(ids):
            clean.append(t)
            seen |= set(ids)
    print(f"bible expansion: {len(clean)}/{n_topics} topics accepted (teacher failures: {teacher.failures})")
    return Bible(company=bible.company, topics=bible.topics + clean, unanswerable=bible.unanswerable)


# ---------------------------------------------------------------------------- corpus rendering
def section_prose(teacher, topic, bible) -> dict:
    from hams_rag.data.teacher import PROMPT_SECTION_PROSE, SYS_DATA

    lang = topic.language
    out = {}
    for s in topic.sections:
        facts = [statement_for(f, lang) for f in s.facts]
        title_lang = "en" if lang == "en" else "ar"
        data = teacher.json(SYS_DATA, PROMPT_SECTION_PROSE.format(
            heading=s.heading[title_lang], title=topic.title[title_lang], doc_type=topic.doc_type,
            language_name={"ar": "Modern Standard Arabic", "en": "English", "mixed": "Arabic"}[lang],
            mixed_rule="Keep English technical terms, plan names and codes in English inside the Arabic text."
            if lang == "mixed" else "", facts="\n".join(f"- {x}" for x in facts if x)),
            validate=lambda d: isinstance(d, dict) and d.get("text"))
        text = (data or {}).get("text", "")
        # fact check: every match string must survive, otherwise keep the template statement
        from hams_rag.data.builders import contains_needle
        from hams_rag.text.normalize import normalize_for_search
        if text and all(contains_needle(normalize_for_search(text), normalize_for_search(m))
                        for f in s.facts for m in f.match):
            out[s.id] = text
    return out


def write_document(topic, text: str, corpus: Path) -> Path:
    ext = Path(topic.source).suffix.lower()
    if ext == ".docx":
        return _write_docx(topic, text, corpus / f"{topic.doc_id}.docx")
    if ext in (".html", ".htm"):
        return _write_html(topic, text, corpus / f"{topic.doc_id}.html")
    path = corpus / f"{topic.doc_id}.md"
    path.write_text(text, encoding="utf-8")
    return path


def _body_lines(text: str):
    body = text.split("---\n", 2)[-1]
    for line in body.splitlines():
        if line.startswith("<!--") or not line.strip():
            continue
        yield line


def _write_docx(topic, text, path: Path) -> Path:
    import docx

    d = docx.Document()
    d.core_properties.title = topic.title.get("ar" if topic.language != "en" else "en")
    for line in _body_lines(text):
        if line.startswith("## "):
            d.add_heading(line[3:], level=2)
        elif line.startswith("# "):
            d.add_heading(line[2:], level=1)
        else:
            d.add_paragraph(line)
    # Byte-reproducible output: fixed document dates and fixed zip timestamps, so regenerating the template
    # dataset (e.g. by `tasks.py smoke`) leaves the SHA-256 hashes in data/splits/manifest.json unchanged.
    fixed = datetime(2026, 1, 1, tzinfo=UTC)
    cp = d.core_properties
    cp.created = cp.modified = cp.last_printed = fixed
    cp.revision = 1
    buf = io.BytesIO()
    d.save(buf)
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as src, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            info = zipfile.ZipInfo(item.filename, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, item.external_attr
            dst.writestr(info, src.read(item.filename))
    return path


def _write_html(topic, text, path: Path) -> Path:
    import html

    lang = "en" if topic.language == "en" else "ar"
    parts = [f"<!doctype html><html lang='{lang}' dir='{'ltr' if lang == 'en' else 'rtl'}'><head><meta charset='utf-8'>"
             f"<title>{html.escape(topic.title[lang])}</title></head><body><nav>Home | Support</nav>"]
    for line in _body_lines(text):
        if line.startswith("## "):
            parts.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("# "):
            parts.append(f"<h1>{html.escape(line[2:])}</h1>")
        else:
            parts.append(f"<p>{html.escape(line)}</p>")
    parts.append("<footer>© Hams Home</footer></body></html>")
    path.write_text("".join(parts), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bible", default="data/bible/company.yaml")
    ap.add_argument("--out", default="data")
    ap.add_argument("--llm", choices=["none", "openai"], default="none")
    ap.add_argument("--teacher-url", default="http://localhost:8000/v1")
    ap.add_argument("--teacher-model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--expand-topics", type=int, default=0, help="new topics the teacher adds to the bible")
    ap.add_argument("--llm-prose", action="store_true", help="teacher rewrites section prose (fact-checked)")
    ap.add_argument("--augment-share", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    root = Path(_bootstrap.ROOT)
    out = (root / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    teacher = None
    if args.llm == "openai":
        from hams_rag.data.teacher import Teacher

        teacher = Teacher(args.teacher_url, args.teacher_model, concurrency=args.concurrency)

    # 1) bible ---------------------------------------------------------------------------
    bible = load_bible(root / args.bible)
    if teacher and args.expand_topics:
        bible = expand_bible(bible, teacher, args.expand_topics, args.seed)
        exp = out / "bible" / "company.expanded.yaml"
        exp.write_text(yaml.safe_dump(bible.model_dump(), allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"bible: {len(bible.topics)} topics, {sum(1 for _ in bible.facts())} facts")

    # 2) corpus --------------------------------------------------------------------------
    corpus = out / "corpus"
    if corpus.exists():
        shutil.rmtree(corpus)
    corpus.mkdir(parents=True)
    for topic in bible.topics:
        prose = section_prose(teacher, topic, bible) if (teacher and args.llm_prose) else None
        write_document(topic, render_topic(bible, topic, prose), corpus)
    print(f"corpus: {len(list(corpus.iterdir()))} documents -> {corpus}")

    # 3) chunk with the serving chunker (ids must match build_index) ------------------------
    settings = load_settings(args.config, profile="mock")
    prep_dir = out / "prep_index"
    shutil.rmtree(prep_dir, ignore_errors=True)
    settings.paths.index_dir = prep_dir
    kb = KnowledgeBase(settings)  # chunk store + BM25 only
    report = kb.ingest_path(corpus)
    failed = [f for f in report.files if f.status == "failed"]
    if failed:
        sys.exit(f"ingestion failed: {failed}")
    chunks = list(kb.store.iter_chunks())
    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[c.doc_id].append(c)
    fact_chunks, unmatched = map_facts_to_chunks(bible, by_doc)
    if unmatched:
        print(f"WARNING: {len(unmatched)} facts not located in any chunk: {unmatched[:10]}")
    print(f"chunks: {len(chunks)}")

    # 4) queries ---------------------------------------------------------------------------
    examples = template_examples(bible, fact_chunks)
    if teacher:
        chunk_facts = defaultdict(list)
        for f, cs in fact_chunks.items():
            for c in cs:
                chunk_facts[c].append(f)
        doc_lang = {t.doc_id: t.language for t in bible.topics}
        topic_of = {t.doc_id: t.id for t in bible.topics}
        examples += llm_examples(teacher, chunks, chunk_facts, fact_chunks, doc_lang, topic_of)
    chunk_text = {c.chunk_id: c.text for c in chunks}
    examples, filter_stats = filter_examples(examples, chunk_text)
    if teacher:  # answerability judge
        from hams_rag.data.teacher import PROMPT_ANSWERABLE, SYS_DATA

        def judge(ex):
            passage = "\n".join(chunk_text[c] for c in ex["positive_chunk_ids"][:2])
            d = teacher.json(SYS_DATA, PROMPT_ANSWERABLE.format(passage=passage, query=ex["query"]),
                             validate=lambda x: isinstance(x, dict) and "answerable" in x, temperature=0.0)
            return bool(d and d["answerable"])

        verdicts = teacher.map(judge, examples)
        filter_stats["drop_unanswerable"] = sum(1 for v in verdicts if not v)
        examples = [e for e, v in zip(examples, verdicts) if v]
        filter_stats["kept"] = len(examples)
    print(f"queries after filtering: {len(examples)}  {filter_stats}")

    # 5) hard negatives -------------------------------------------------------------------
    add_hard_negatives(examples, bible, fact_chunks, kb.keyword, settings.quick_search.boosts)

    # 6) split by document ------------------------------------------------------------------
    doc_langs = {t.doc_id: t.language for t in bible.topics}
    assign = split_documents(doc_langs, seed=args.seed)
    splits = {"train": [], "validation": [], "test": []}
    for ex in examples:
        splits[assign[ex["doc_id"]]].append(ex)
    aug = augment(splits["train"], seed=args.seed, max_share=args.augment_share, teacher=teacher)
    splits["train"] += aug
    for name, rows in splits.items():
        write_jsonl(out / f"{name}.jsonl", rows)

    # 7) QA (generation eval) and conversations --------------------------------------------
    qa_val = build_qa(splits["validation"], bible, seed=args.seed)
    qa_test = build_qa(splits["test"], bible, seed=args.seed + 1)
    write_jsonl(out / "qa_validation.jsonl", qa_val)
    write_jsonl(out / "qa_test.jsonl", qa_test)
    convs = template_conversations(bible, fact_chunks, seed=args.seed)
    conv_splits = defaultdict(list)
    for c in convs:
        conv_splits[assign.get(c["doc_id"], "train")].append(c)
    for name in ("train", "validation", "test"):
        write_jsonl(out / f"conversations_{name}.jsonl", conv_splits[name])

    # 8) follow-up questions per chunk -------------------------------------------------------
    cq = []
    for ex in examples:
        lang = "en" if ex["query_language"] == "en" else "ar"
        for cid in ex["positive_chunk_ids"][:1]:
            cq.append({"chunk_id": cid, "language": lang, "question": ex["query"]})
    write_jsonl(out / "chunk_questions.jsonl", cq)

    # 9) manifest + stats ------------------------------------------------------------------
    files = sorted(p for p in out.rglob("*") if p.is_file() and "prep_index" not in p.parts
                   and p.suffix in (".jsonl", ".md", ".docx", ".html"))
    manifest = {"seed": args.seed, "llm": args.llm, "teacher_model": args.teacher_model if teacher else None,
                "document_split": assign, "files": {str(p.relative_to(out)): sha256(p) for p in files}}
    (out / "splits").mkdir(exist_ok=True)
    (out / "splits" / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    stats = {
        "documents": len(bible.topics), "chunks": len(chunks), "facts": sum(1 for _ in bible.facts()),
        "facts_unlocated": unmatched, "filter": filter_stats,
        "splits": {k: {"queries": len(v), "buckets": split_counts(v),
                       "tags": dict(Counter(t for r in v for t in r["tags"]))} for k, v in splits.items()},
        "augmented_train_rows": len(aug), "aug_types": dict(Counter(r["aug_type"] for r in aug)),
        "qa": {"validation": len(qa_val), "test": len(qa_test),
               "unanswerable_test": sum(1 for r in qa_test if not r["answerable"])},
        "conversations": {k: len(v) for k, v in conv_splits.items()},
        "teacher_failures": teacher.failures if teacher else 0,
    }
    (out / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats["splits"], ensure_ascii=False))
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
