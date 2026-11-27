#!/usr/bin/env python
"""Find error-analysis candidates in the 9 categories the assessment requires.

    python scripts/error_analysis.py --profiles base finetuned

Reads results/generation_outputs_<profile>.jsonl (from benchmark_generation.py), flags
candidates automatically, and writes results/error_analysis.md with up to --per-category
examples per category, plus per-category counts for every profile. Each example has
"Root cause" and "Fix" lines to complete by hand after reading it: the script finds and
documents cases; a person confirms them.
"""
import argparse
import json
import re
from collections import defaultdict

import _bootstrap  # noqa: F401

from hams_rag.config import load_settings
from hams_rag.generation.grounding import unsupported_numbers

CATEGORIES = {
    "wrong_document": "Wrong document retrieved",
    "hallucinated_with_correct_retrieval": "Correct retrieval but hallucinated answer",
    "citation_error": "Missing or incorrect citations",
    "language_drift": "Language drift (answered in the wrong language)",
    "mixed_query_failure": "Incorrect handling of mixed Arabic/English queries",
    "memory_failure": "Conversation memory failure (lost reference, wrong rewrite)",
    "wrong_numbers_or_negation": "Wrong numbers, dates, prices, names, or negation",
    "untranslated_text": "Untranslated Arabic or English text in the wrong-language output",
    "not_found_mishandled": "\"Not found\" cases handled incorrectly",
}
_NEG = re.compile(r"(^|\s)(لا|لم|لن|ليس|غير|not|no|non|without|except)(\s|$)", re.IGNORECASE)


def flags(r: dict) -> list[str]:
    s, out = r["s"], []
    ctx_ids = [c["chunk_id"] for c in r.get("contexts", [])]
    gold = set(r.get("gold_chunk_ids", []))
    retrieved_gold = bool(gold & set(ctx_ids))
    if s["answerable"] and gold and not retrieved_gold:
        out.append("wrong_document")
    if not s["not_found"] and retrieved_gold and s.get("faithfulness", 1.0) < 1.0:
        out.append("hallucinated_with_correct_retrieval")
    if not s["not_found"] and (s.get("citation_validity", 1.0) < 1 or s.get("citation_recall", 1.0) < 1
                               or s.get("citation_precision", 1.0) < 1):
        out.append("citation_error")
    if s.get("language_correct", 1.0) < 1:
        out.append("language_drift")
    if r["bucket"] == "mixed" and (("wrong_document" in out) or s["not_found"] != (not s["answerable"])):
        out.append("mixed_query_failure")
    if r["mode"] == "interactive" and r.get("tags") and s.get("rewrite_equivalent", 1.0) < 1:
        out.append("memory_failure")
    cited = [c["text"] for c in r.get("contexts", []) if c["chunk_id"] in {x["chunk_id"] for x in r.get("citations", [])}]
    if not s["not_found"] and (unsupported_numbers(r["answer"], cited or [c["text"] for c in r.get("contexts", [])])
                               or bool(_NEG.search(" ".join(cited))) != bool(_NEG.search(r["answer"])) and cited):
        out.append("wrong_numbers_or_negation")
    if s.get("untranslated", 0) > 0:
        out.append("untranslated_text")
    if s["answerable"] == s["not_found"]:
        out.append("not_found_mishandled")
    return out


PLACEHOLDERS = ("- **Root cause:** _to fill after reading_", "- **Fix / status:** _to fill_")


def hand_edited(text: str) -> bool:
    """True if any Root cause / Fix line no longer holds the generated placeholder."""
    for line in text.splitlines():
        if line.startswith(("- **Root cause:**", "- **Fix / status:**")) and line.strip() not in PLACEHOLDERS:
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", nargs="*", default=["base", "finetuned"])
    ap.add_argument("--per-category", type=int, default=3)
    ap.add_argument("--overwrite", action="store_true",
                    help="replace results/error_analysis.md even if root causes were already written by hand")
    args = ap.parse_args()
    res = load_settings().paths.results_dir
    counts, examples, totals = defaultdict(dict), defaultdict(list), {}
    outputs = {}
    for prof in args.profiles:
        path = res / f"generation_outputs_{prof}.jsonl"
        if not path.exists():
            print(f"skip {prof}: {path} missing (run benchmark_generation.py --profile {prof})")
            continue
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        outputs[prof] = {r["id"]: r for r in rows}
        totals[prof] = len(rows)
        for cat in CATEGORIES:
            counts[cat][prof] = 0
        for r in rows:
            for f in flags(r):
                counts[f][prof] += 1
                examples[f].append((prof, r))
    lines = ["# Error analysis", "",
             "Candidates are flagged automatically from `generation_outputs_<profile>.jsonl`; every example below "
             "must be read and confirmed, and its root cause and fix written by hand.", "",
             "| Category | " + " | ".join(f"{p} (n={totals[p]})" for p in totals) + " |",
             "|---|" + "---|" * len(totals)]
    for cat, title in CATEGORIES.items():
        lines.append(f"| {title} | " + " | ".join(str(counts[cat].get(p, 0)) for p in totals) + " |")
    for cat, title in CATEGORIES.items():
        lines += ["", f"## {title}", ""]
        picked = examples[cat][: args.per_category]
        if not picked:
            lines.append(f"No failures of this type were flagged in {sum(totals.values())} evaluated answers.")
            continue
        for i, (prof, r) in enumerate(picked, start=1):
            other = next((p for p in outputs if p != prof), None)
            twin = outputs.get(other, {}).get(r["id"]) if other else None
            lines += [f"### Example {i} ({prof}, {r['mode']}, bucket `{r['bucket']}`)", "",
                      f"- **Query:** {r['question']}"]
            if r.get("rewritten"):
                lines.append(f"- **Rewritten:** {r['rewritten']}  (gold: {r.get('gold_rewrite')})")
            lines += [f"- **Gold chunks:** {r.get('gold_chunk_ids')}",
                      f"- **Retrieved (LLM context):** {[c['chunk_id'] for c in r.get('contexts', [])]}",
                      f"- **Answer:** {r['answer']}", f"- **Reference:** {r['reference']}",
                      f"- **Signals:** faithfulness={r['s'].get('faithfulness')}, language_correct={r['s'].get('language_correct')}, "
                      f"number_accuracy={r['s'].get('number_accuracy')}, not_found={r['s']['not_found']}"]
            if twin:
                lines.append(f"- **{other} on the same query:** {twin['answer']}")
            lines += ["- **Root cause:** _to fill after reading_", "- **Fix / status:** _to fill_", ""]
    out = res / "error_analysis.md"
    if out.exists() and not args.overwrite and hand_edited(out.read_text(encoding="utf-8")):
        out = res / "error_analysis.generated.md"
        print("results/error_analysis.md already contains hand-written root causes: left untouched.\n"
              f"Fresh candidates written to {out.name}; merge what you need (or rerun with --overwrite).")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written {out}")


if __name__ == "__main__":
    main()
