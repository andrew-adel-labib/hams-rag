#!/usr/bin/env python
"""Score the human evaluation against key.json (supports two raters).

    python human_eval/score.py --sheets human_eval/sheets/rater1.csv human_eval/sheets/rater2.csv

Reports per profile: mean/std per criterion, fluency split AR/EN, and quadratic-weighted
Cohen's kappa between raters. Writes results/human_eval.json (used by compare_before_after.py).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hams_rag.config import load_settings

CRITERIA = ["meaning", "faithfulness", "fluency", "completeness", "citation_quality"]


def qwk(a: list[int], b: list[int], k: int = 5) -> float:
    if not a:
        return float("nan")
    o = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        o[x - 1][y - 1] += 1
    ha = [sum(r) for r in o]
    hb = [sum(o[i][j] for i in range(k)) for j in range(k)]
    n = len(a)
    num = sum(((i - j) ** 2) * o[i][j] for i in range(k) for j in range(k))
    den = sum(((i - j) ** 2) * ha[i] * hb[j] / n for i in range(k) for j in range(k))
    return 1 - num / den if den else 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", nargs="+", required=True)
    ap.add_argument("--key", default="human_eval/sheets/key.json")
    args = ap.parse_args()
    key = json.loads((ROOT / args.key).read_text(encoding="utf-8"))
    ratings = []
    for s in args.sheets:
        with open(s, encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                if not row.get("meaning_1to5"):
                    continue
                k = key[row["item_id"]]
                ratings.append({"rater": Path(s).stem, "item": row["item_id"], **k,
                                **{c: int(row[f"{c}_1to5"]) for c in CRITERIA}})
    out = {}
    by_prof = defaultdict(list)
    for r in ratings:
        by_prof[r["profile"]].append(r)
    for prof, rs in by_prof.items():
        o = {c: round(mean(x[c] for x in rs), 3) for c in CRITERIA}
        o.update({f"{c}_std": round(pstdev([x[c] for x in rs]), 3) for c in CRITERIA})
        for lang in ("ar", "en"):
            vals = [x["fluency"] for x in rs if x["language"] == lang]
            o[f"fluency_{lang}"] = round(mean(vals), 3) if vals else None
        o["n_ratings"] = len(rs)
        out[prof] = o
    raters = sorted({r["rater"] for r in ratings})
    if len(raters) >= 2:
        r1 = {r["item"]: r for r in ratings if r["rater"] == raters[0]}
        r2 = {r["item"]: r for r in ratings if r["rater"] == raters[1]}
        common = sorted(set(r1) & set(r2))
        out["agreement_qwk"] = {c: round(qwk([r1[i][c] for i in common], [r2[i][c] for i in common]), 3) for c in CRITERIA}
    path = load_settings().paths.results_dir / "human_eval.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
