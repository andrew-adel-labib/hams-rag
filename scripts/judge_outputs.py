#!/usr/bin/env python
"""Add LLM-judge metrics to saved generation outputs (second pass of two-pass judging).

Why a second pass: on one L4 the 24B judge does not fit next to the serving stack. So
``benchmark_generation.py --judge none`` runs while the stack is up and saves every answer to
``results/generation_outputs_<profile>.jsonl``; after ``docker compose down`` the judge is started
alone and this script scores the saved answers. Metric definitions are shared with the live
benchmark (``hams_rag/eval/generation.py``), so the numbers are identical to a one-pass run.

    python scripts/judge_outputs.py --profiles base finetuned                       # judge on :8003
    python scripts/judge_outputs.py --profiles mock --judge heuristic                # CPU check
    python scripts/judge_outputs.py --profiles base --limit 5 --dry-run              # try the judge

What it does, per profile:
  1. reads results/generation_outputs_<profile>.jsonl (and generation_<profile>.json for the header);
  2. for every answered example computes faithfulness, answer relevance, context precision/recall,
     ALCE citation recall/precision and, for interactive follow-ups, rewrite equivalence;
  3. rewrites generation_outputs_<profile>.jsonl, generation_<profile>.json and
     generation_report_<profile>.md with the judge metrics and the judge's identity.
Progress is checkpointed to results/judge_cache_<profile>_<judge>.jsonl after every example, so an
interrupted run resumes where it stopped. ``--fresh`` ignores the checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import _bootstrap  # noqa: F401
import httpx

from hams_rag.config import load_settings
from hams_rag.eval.generation import JUDGE_KEYS, build_report, judge_scores, to_md
from hams_rag.eval.judge import build_judge


def wait_for_judge(url: str, timeout_s: float) -> dict:
    """Block until the OpenAI-compatible server answers /models; return its first model entry."""
    deadline = time.monotonic() + timeout_s
    last = ""
    while True:
        try:
            r = httpx.get(url.rstrip("/") + "/models", timeout=10)
            r.raise_for_status()
            models = r.json().get("data") or []
            if models:
                return models[0]
            last = "server is up but lists no model"
        except Exception as e:  # any failure means "not ready yet"
            last = f"{type(e).__name__}: {e}"
        if time.monotonic() > deadline:
            sys.exit(f"judge not reachable at {url} after {timeout_s:.0f}s ({last}).\n"
                     f"Start it with:  uv run tasks.py judge-up   (then wait until it is healthy)")
        print(f"  waiting for judge at {url} ... ({last})", flush=True)
        time.sleep(15)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def judge_row(judge, row: dict) -> dict:
    """Judge metrics for one saved example (empty for NOT_FOUND answers, as in the live benchmark)."""
    s = row["s"]
    out: dict = {}
    if not s["not_found"]:
        out.update(judge_scores(judge, row["question"], row["answer"], row["reference"], s["answerable"],
                                row.get("citations", []), row.get("contexts", [])))
    if row["mode"] == "interactive" and row.get("tags") and row.get("gold_rewrite"):
        out["rewrite_equivalent"] = float(judge.same_query(row["rewritten"], row["gold_rewrite"]))
    return out


def process_profile(profile: str, judge, judge_label: str, res: Path, args) -> bool:
    out_path = res / f"generation_outputs_{profile}.jsonl"
    if not out_path.exists():
        print(f"[{profile}] skipped: {out_path} not found. Run first:\n"
              f"  uv run tasks.py bench-generation --profile {profile}")
        return False
    rows = read_jsonl(out_path)
    todo = rows[: args.limit] if args.limit else rows
    cache_path = res / f"judge_cache_{profile}_{judge.name}.jsonl"
    cache: dict[str, dict] = {}
    if cache_path.exists() and not args.fresh:
        cache = {c["id"]: c["scores"] for c in read_jsonl(cache_path)}
        print(f"[{profile}] resuming: {len(cache)} of {len(todo)} examples already judged")

    t0 = time.perf_counter()
    with open(cache_path, "a" if cache else "w", encoding="utf-8") as fh:
        for i, row in enumerate(todo, start=1):
            if row["id"] not in cache:
                cache[row["id"]] = judge_row(judge, row)
                fh.write(json.dumps({"id": row["id"], "scores": cache[row["id"]]}, ensure_ascii=False) + "\n")
                fh.flush()
            if i % 25 == 0 or i == len(todo):
                rate = i / max(time.perf_counter() - t0, 1e-6)
                print(f"[{profile}] {i}/{len(todo)} judged ({rate:.2f}/s)", flush=True)

    if args.dry_run:
        for row in todo:
            print(json.dumps({"id": row["id"], **cache[row["id"]]}, ensure_ascii=False))
        print(f"[{profile}] dry run: nothing written except the checkpoint {cache_path.name}")
        return True

    for row in rows:
        for k in JUDGE_KEYS:              # drop stale judge metrics from an earlier judge
            row["s"].pop(k, None)
        row["s"].update(cache.get(row["id"], {}))

    rep_path = res / f"generation_{profile}.json"
    old = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
    header = {k: old[k] for k in ("profile", "split", "generated_at", "models") if k in old}
    header.setdefault("profile", profile)
    header["judge"] = judge_label
    header["judged_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    rep = build_report(rows, header, judged=True)

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    rep_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    (res / f"generation_report_{profile}.md").write_text(to_md(rep), encoding="utf-8")
    for mode in ("smart_ai_search", "interactive"):
        if mode in rep:
            o = rep[mode]["overall"]
            print(f"[{profile}] {mode}:", {k: o.get(k) for k in ("n", "faithfulness", "answer_relevance",
                                                                 "citation_recall", "hallucination_rate_answerable")})
    print(f"[{profile}] written {rep_path.name}, generation_report_{profile}.md, {out_path.name}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", nargs="+", default=["base", "finetuned"])
    ap.add_argument("--judge", choices=["openai", "heuristic"], default="openai")
    ap.add_argument("--judge-url", default="http://localhost:8003/v1")
    ap.add_argument("--judge-model", default=None,
                    help="served model name; default: the first model the judge server lists")
    ap.add_argument("--wait", type=float, default=1200, help="seconds to wait for the judge server to load")
    ap.add_argument("--limit", type=int, default=None, help="judge only the first N examples (testing)")
    ap.add_argument("--dry-run", action="store_true", help="print scores, do not rewrite reports")
    ap.add_argument("--fresh", action="store_true", help="ignore the checkpoint and judge everything again")
    args = ap.parse_args()
    if args.limit and not args.dry_run:
        ap.error("--limit is for trying the judge: combine it with --dry-run (a partial judge would skew the report)")

    if args.judge == "openai":
        info = wait_for_judge(args.judge_url, args.wait)
        model = args.judge_model or info["id"]
        weights = info.get("root") or model          # vLLM reports the checkpoint it loaded in "root"
        label = f"openai:{weights}" if weights == model else f"openai:{model} ({weights})"
        print(f"judge ready: {label}")
    else:
        model, label = None, "heuristic:"
    judge = build_judge(args.judge, args.judge_url, model)

    res = load_settings().paths.results_dir
    done = [p for p in args.profiles if process_profile(p, judge, label, res, args)]
    if not done:
        sys.exit("nothing judged")


if __name__ == "__main__":
    main()
