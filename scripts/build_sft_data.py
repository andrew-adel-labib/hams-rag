#!/usr/bin/env python
"""Build supervised fine-tuning data for the generator and rewriter LoRA adapters.

    python scripts/build_sft_data.py --profile finetuned               # after embedder + reranker training
    python scripts/build_sft_data.py --profile finetuned --teacher-url http://localhost:8000/v1

Generator examples are RAFT-style: contexts come from the REAL serving retrieval (fine-tuned
hybrid + reranker), and the prompt is built by the same function the API uses
(build_answer_messages), so training and inference formats cannot drift apart.

  ~65% answerable : gold chunk in context (inserted if retrieval missed it), cited by position
  ~15% unanswerable: every chunk holding the fact removed -> target is exactly NOT_FOUND
  ~15% confuser    : happens naturally when the designed negative is retrieved next to the gold
  ~5%  language request: "answer in English" / «أجب بالعربية» -> answer in the requested language
Targets: the bible's reference answer + correct [n] (template), or a teacher-written answer that
passes the checks (valid citations, numbers present in cited chunks, right language).

Rewriter examples: (history, follow-up) -> gold standalone query, plus 30% identity cases.
Outputs data/sft/{generator,rewriter}_{train,validation}.jsonl and data/sft/stats.json
"""
import argparse
import asyncio
import json
import random
from collections import Counter
from pathlib import Path

import _bootstrap

from hams_rag.config import load_settings
from hams_rag.data.bible import load_bible
from hams_rag.generation.citations import parse_citations, strip_markers
from hams_rag.generation.grounding import language_drift, unsupported_numbers
from hams_rag.generation.prompts import NOT_FOUND_TOKEN, build_answer_messages, build_rewrite_messages
from hams_rag.runtime import Runtime
from hams_rag.search.hybrid import estimate_tokens
from hams_rag.training.common import read_jsonl

ROOT = Path(_bootstrap.ROOT)
LANG_REQUEST = {"en": " (please answer in English)", "ar": " (أجب باللغة العربية من فضلك)"}


def write(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


async def generator_examples(rt, examples, facts, rng, teacher=None):
    from hams_rag.data.teacher import PROMPT_REFERENCE, SYS_DATA

    rt.settings.reranker.abstain_threshold = -1.0
    budget = rt.settings.retrieval.context_token_budget
    fact_chunks = {}
    for e in examples:
        for f in e["fact_ids"]:
            fact_chunks.setdefault(f, set()).update(e["positive_chunk_ids"])
    out = []
    for e in examples:
        if e.get("aug_type") or not e["fact_ids"] or e["fact_ids"][0] not in facts:
            continue
        res = await rt.retriever.retrieve(e["query"])
        pool = res.candidates
        k = rt.settings.retrieval.final_top_k
        unsafe = set(e["positive_chunk_ids"]) | {c for f in e["fact_ids"] for c in fact_chunks.get(f, ())}
        r = rng.random()
        lang = "en" if e["query_language"] == "en" else "ar"
        question = e["query"]
        if r < 0.15:
            case = "unanswerable"
            ctx = [c for c in pool if c.chunk.chunk_id not in unsafe][:k]
        else:
            case = "answerable"
            ctx = pool[:k]
            if not any(c.chunk.chunk_id in e["positive_chunk_ids"] for c in ctx):
                gold = next((c for c in pool if c.chunk.chunk_id in e["positive_chunk_ids"]), None)
                if gold is None:
                    continue  # gold not even in the candidate pool: skip rather than fabricate
                ctx = ctx[: k - 1] + [gold]
            if rng.random() < 0.5:
                rng.shuffle(ctx)  # avoid learning "the answer is always source [1]"
            if r > 0.95:
                case = "language_request"
                lang = "ar" if lang == "en" else "en"
                question = question + LANG_REQUEST[lang]
            elif any(c.chunk.chunk_id in e.get("designed_negative_chunk_ids", []) for c in ctx):
                case = "confuser"
        contexts, used = [], 0
        for c in ctx:
            t = estimate_tokens(c.chunk.text)
            if contexts and used + t > budget:
                break
            contexts.append({"doc_id": c.chunk.doc_id, "page": c.chunk.page, "section": c.chunk.section,
                             "text": c.chunk.text, "chunk_id": c.chunk.chunk_id})
            used += t
        if case == "unanswerable":
            target = NOT_FOUND_TOKEN
        else:
            gold_pos = [i + 1 for i, c in enumerate(contexts) if c["chunk_id"] in e["positive_chunk_ids"]]
            if not gold_pos:
                continue
            target = facts[e["fact_ids"][0]].answer[lang].rstrip() + f" [{gold_pos[0]}]"
            if teacher is not None:
                src = "\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(contexts))
                d = teacher.json(SYS_DATA, PROMPT_REFERENCE.format(
                    language_name="English" if lang == "en" else "Modern Standard Arabic",
                    sources=src, question=question), validate=lambda x: isinstance(x, dict) and x.get("answer"))
                cand = (d or {}).get("answer", "")
                parsed = parse_citations(cand, len(contexts))
                cited = [contexts[i - 1]["text"] for i in parsed.used]
                if (parsed.used and not parsed.invalid and set(parsed.used) & set(gold_pos)
                        and not unsupported_numbers(cand, cited) and not language_drift(cand, lang, cited)):
                    target = cand
        messages = build_answer_messages(question, contexts, lang)
        out.append({"id": e["query_id"], "case": case, "language": lang, "messages": messages, "target": target})
    return out


def rewriter_examples(convs, train_queries, rng, identity_share=0.3):
    out = []
    for c in convs:
        turns = c["turns"]
        for i in range(1, len(turns)):
            history = [(t["query"], strip_markers(t["reference_answer"])) for t in turns[max(0, i - 3):i]]
            out.append({"messages": build_rewrite_messages(history, turns[i]["query"]),
                        "target": turns[i]["gold_rewrite"], "case": "followup"})
    n_identity = int(len(out) * identity_share / (1 - identity_share)) if out else 0
    for _ in range(n_identity):
        if not convs or not train_queries:
            break
        c = rng.choice(convs)
        history = [(t["query"], strip_markers(t["reference_answer"])) for t in c["turns"][:rng.randint(1, 2)]]
        q = rng.choice(train_queries)
        out.append({"messages": build_rewrite_messages(history, q), "target": q, "case": "identity"})
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--bible", default="data/bible/company.yaml")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--teacher-url", default=None)
    ap.add_argument("--teacher-model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    bible_path = ROOT / args.data_dir / "bible" / "company.expanded.yaml"
    bible = load_bible(bible_path if bible_path.exists() else ROOT / args.bible)
    facts = {f.id: f for _, _, f in bible.facts()}
    rt = Runtime(load_settings(profile=args.profile))
    teacher = None
    if args.teacher_url:
        from hams_rag.data.teacher import Teacher

        teacher = Teacher(args.teacher_url, args.teacher_model)
    d = ROOT / args.data_dir
    stats = {}
    for split in ("train", "validation"):
        ex = read_jsonl(d / f"{split}.jsonl")
        gen = asyncio.run(generator_examples(rt, ex, facts, rng, teacher))
        write(d / "sft" / f"generator_{split}.jsonl", gen)
        convs = read_jsonl(d / f"conversations_{split}.jsonl")
        queries = [e["query"] for e in ex if not e.get("aug_type") and len(e["query"].split()) >= 4]
        rw = rewriter_examples(convs, queries, rng)
        write(d / "sft" / f"rewriter_{split}.jsonl", rw)
        stats[split] = {"generator": dict(Counter(g["case"] for g in gen)),
                        "generator_languages": dict(Counter(g["language"] for g in gen)),
                        "rewriter": dict(Counter(r["case"] for r in rw))}
    (d / "sft" / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
