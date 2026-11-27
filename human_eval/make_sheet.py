#!/usr/bin/env python
"""Build the BLINDED human-evaluation sheet: 30 questions (10 AR, 10 EN, 10 mixed/cross-lingual),
each answered by the base and the fine-tuned system, shuffled, system label hidden.

    python human_eval/make_sheet.py --before base --after finetuned --n-per-group 10

Writes human_eval/sheets/sheet.csv (give to raters) and human_eval/sheets/key.json (keep hidden).
Rate 1-5: meaning (factual accuracy), faithfulness, fluency, completeness, citation_quality.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hams_rag.config import load_settings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default="base")
    ap.add_argument("--after", default="finetuned")
    ap.add_argument("--n-per-group", type=int, default=10)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    res = load_settings().paths.results_dir
    rng = random.Random(args.seed)
    load = lambda p: {r["id"]: r for r in map(json.loads, (res / f"generation_outputs_{p}.jsonl")
                                               .read_text(encoding="utf-8").splitlines()) if r["mode"] == "smart_ai_search"}
    before, after = load(args.before), load(args.after)
    common = [i for i in before if i in after and before[i]["s"]["answerable"]]
    groups = {"ar": [i for i in common if before[i]["bucket"] in ("ar", "dialect")],
              "en": [i for i in common if before[i]["bucket"] == "en"],
              "mixed_xl": [i for i in common if before[i]["bucket"] in ("mixed", "xl_ar2en", "xl_en2ar")]}
    # prefer non-trivial questions: numeric / long / confuser first
    picked = []
    for g, ids in groups.items():
        ids.sort(key=lambda i: (-len(set(before[i]["tags"]) & {"numeric", "long", "confuser"}), rng.random()))
        picked += [(g, i) for i in ids[: args.n_per_group]]
    items, key = [], {}
    for g, i in picked:
        for prof, src in ((args.before, before), (args.after, after)):
            items.append((g, i, prof, src[i]))
    rng.shuffle(items)
    out = ROOT / "human_eval" / "sheets"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sheet.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["item_id", "group", "question", "retrieved_context", "answer", "citations",
                    "meaning_1to5", "faithfulness_1to5", "fluency_1to5", "completeness_1to5", "citation_quality_1to5",
                    "rater", "notes"])
        for n, (g, i, prof, r) in enumerate(items, start=1):
            item = f"H{n:03d}"
            key[item] = {"profile": prof, "id": i, "group": g, "language": "en" if g == "en" else "ar"}
            ctx = "\n---\n".join(f"[{c['chunk_id']}] {c['text'][:600]}" for c in r.get("contexts", []))
            cites = "; ".join(f"[{c['id']}] {c['doc_id']} p{c['page']}" for c in r.get("citations", []))
            w.writerow([item, g, r["question"], ctx, r["answer"], cites, "", "", "", "", "", "", ""])
    (out / "key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    print(f"{len(items)} items -> {out / 'sheet.csv'} (key hidden in key.json)")


if __name__ == "__main__":
    main()
