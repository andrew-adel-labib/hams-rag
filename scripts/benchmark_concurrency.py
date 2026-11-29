#!/usr/bin/env python
"""Closed-loop concurrency test against the running API: 1, 2, 4, 8, 16 users per mode + mixed load.

    python scripts/benchmark_concurrency.py --api http://localhost:8000
    python scripts/benchmark_concurrency.py --api http://localhost:8000 --levels 1 2 4 8 16 --duration 120

Each virtual user sends its next request as soon as the previous one finishes (closed loop),
for --duration seconds per level. Interactive users keep their own sessions and replay test
conversations. The mixed workload is 60% Quick, 30% Smart AI, 10% Interactive.

Per level and mode: avg / p95 latency, p95 TTFT (streamed AI modes), throughput (QPS),
GPU memory (pynvml, sampled every 250 ms: peak and mean), host memory (docker stats when
available, else system used memory), failure rate by type (HTTP error, timeout, bad payload).
Also reports the "knee": highest level whose Smart AI p95 stays under --slo-ms.
"""
import argparse
import asyncio
import json
import random
import shutil
import subprocess
import time
from pathlib import Path

import _bootstrap

from hams_rag.config import load_settings
from hams_rag.utils.hardware import hardware_info
from hams_rag.utils.stats import summarize

ROOT = Path(_bootstrap.ROOT)


class GpuSampler:
    def __init__(self, interval=0.25):
        self.interval, self.samples, self._task = interval, [], None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nv = pynvml
            self._h = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
        except Exception:
            self._nv = None

    async def _run(self):
        while True:
            used = sum(self._nv.nvmlDeviceGetMemoryInfo(h).used for h in self._h) / 1e9
            util = max(self._nv.nvmlDeviceGetUtilizationRates(h).gpu for h in self._h)
            self.samples.append((used, util))
            await asyncio.sleep(self.interval)

    def start(self):
        self.samples = []
        if self._nv:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> dict:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if not self.samples:
            return {"available": False}
        mem = [s[0] for s in self.samples]
        return {"available": True, "peak_gb": round(max(mem), 2), "mean_gb": round(sum(mem) / len(mem), 2),
                "util_mean_pct": round(sum(s[1] for s in self.samples) / len(self.samples), 1)}


def host_memory() -> dict:
    if shutil.which("docker"):
        try:
            out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{json .}}"], capture_output=True,
                                 text=True, timeout=20).stdout
            rows = [json.loads(l) for l in out.split("\n") if l.strip()]
            return {"containers": {r["Name"]: r["MemUsage"].split("/")[0].strip() for r in rows}}
        except Exception:
            pass
    try:
        import psutil

        return {"system_used_gb": round(psutil.virtual_memory().used / 1e9, 2)}
    except ImportError:
        return {}


async def user_loop(client, mode, queries, convs, deadline, results, rng, no_cache=True):
    import httpx

    session, turn_iter = None, iter(())
    while time.monotonic() < deadline:
        m = mode if mode != "mixed" else rng.choices(["quick_search", "smart_ai_search", "interactive"], [6, 3, 1])[0]
        if m == "interactive":
            try:
                q = next(turn_iter)
            except StopIteration:
                turn_iter, session = iter([t["query"] for t in rng.choice(convs)["turns"]]) if convs else iter(()), None
                q = next(turn_iter, rng.choice(queries))
        else:
            q = rng.choice(queries)
        body = {"mode": m, "query": q, "stream": m != "quick_search", "session_id": session if m == "interactive" else None,
                "no_cache": no_cache}
        t0 = time.perf_counter()
        ttft, status, cache_hit = None, "ok", False
        try:
            if m == "quick_search":
                r = await client.post("/v1/search", json=body)
                if r.status_code != 200:
                    status = f"http_{r.status_code}"
                elif "results" not in r.json():
                    status = "bad_payload"
            else:
                final = None
                async with client.stream("POST", "/v1/search", json=body) as r:
                    if r.status_code != 200:
                        status = f"http_{r.status_code}"
                    else:
                        event = None
                        async for line in r.aiter_lines():
                            if line.startswith("event:"):
                                event = line[6:].strip()
                            elif line.startswith("data:"):
                                if event == "token" and ttft is None:
                                    ttft = (time.perf_counter() - t0) * 1000
                                elif event == "final":
                                    final = json.loads(line[5:])
                if status == "ok" and (not final or "answer" not in final):
                    status = "bad_payload"
                elif m == "interactive" and final:
                    session = final["session_id"]
                cache_hit = bool(final and final.get("cache_hit"))
        except (TimeoutError, httpx.TimeoutException):
            status = "timeout"
        except Exception as exc:
            status = type(exc).__name__
        results.append({"mode": m, "ms": (time.perf_counter() - t0) * 1000, "ttft": ttft, "status": status,
                        "cache_hit": cache_hit})


async def run_level(api, mode, users, duration, queries, convs, timeout, seed, no_cache=True):
    import httpx

    sampler = GpuSampler()
    results: list[dict] = []
    limits = httpx.Limits(max_connections=users * 2)
    async with httpx.AsyncClient(base_url=api, timeout=timeout, limits=limits) as client:
        sampler.start()
        t0 = time.monotonic()
        deadline = t0 + duration
        await asyncio.gather(*[user_loop(client, mode, queries, convs, deadline, results, random.Random(seed + u), no_cache)
                               for u in range(users)])
        elapsed = time.monotonic() - t0
        gpu = await sampler.stop()
    ok = [r for r in results if r["status"] == "ok"]
    fails = {}
    for r in results:
        if r["status"] != "ok":
            fails[r["status"]] = fails.get(r["status"], 0) + 1
    per_mode = {}
    for m in sorted({r["mode"] for r in ok}):
        rs = [r for r in ok if r["mode"] == m]
        per_mode[m] = {"latency_ms": summarize([r["ms"] for r in rs]),
                       "ttft_ms": summarize([r["ttft"] for r in rs if r["ttft"] is not None]), "n": len(rs)}
    return {"mode": mode, "users": users, "duration_s": round(elapsed, 1), "requests": len(results),
            "throughput_qps": round(len(ok) / elapsed, 3),
            "cache_hit_rate": round(sum(r["cache_hit"] for r in ok) / max(1, len(ok)), 4), "failure_rate": round(1 - len(ok) / max(1, len(results)), 4),
            "failures": fails, "latency_ms": summarize([r["ms"] for r in ok]),
            "ttft_ms": summarize([r["ttft"] for r in ok if r["ttft"] is not None]),
            "per_mode": per_mode, "gpu_memory": gpu, "host_memory": host_memory()}


def to_md(rep):
    cache = ("bypassed (`no_cache`): numbers measure retrieval + generation" if rep.get("no_cache", False)
             else "ENABLED: repeated test queries are served from the answer cache")
    lines = ["# Concurrency report", "", f"Hardware: `{json.dumps(rep['hardware'])}`", "", f"Answer cache: {cache}.", "",
             "| Mode | Users | QPS | avg ms | p95 ms | p95 TTFT ms | failure rate | cache hits | GPU peak GB | host memory |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["levels"]:
        lines.append(f"| {r['mode']} | {r['users']} | {r['throughput_qps']} | {r['latency_ms'].get('avg')} | "
                     f"{r['latency_ms'].get('p95')} | {r['ttft_ms'].get('p95', '-')} | {r['failure_rate']} | "
                     f"{r.get('cache_hit_rate', 'n/a')} | "
                     f"{r['gpu_memory'].get('peak_gb', 'n/a')} | {json.dumps(r['host_memory'])[:80]} |")
    lines += ["", f"Knee (highest users with Smart AI p95 < {rep['slo_ms']} ms): {rep.get('knee')}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--modes", nargs="*", default=["quick_search", "smart_ai_search", "interactive", "mixed"])
    ap.add_argument("--levels", type=int, nargs="*", default=[1, 2, 4, 8, 16])
    ap.add_argument("--duration", type=float, default=120)
    ap.add_argument("--timeout", type=float, default=30)
    ap.add_argument("--slo-ms", type=float, default=4000)
    ap.add_argument("--queries", default="data/test.jsonl")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--use-cache", action="store_true",
                    help="let requests hit the answer cache (default: bypass it, so the numbers measure the models)")
    args = ap.parse_args()

    qp = ROOT / args.queries
    rows = [json.loads(l) for l in qp.read_text(encoding="utf-8").split("\n") if l.strip()] if qp.exists() else []
    queries = [r["query"] for r in rows if not r.get("aug_type")] or ["سياسة الاسترجاع", "premium support SLA"]
    cp = ROOT / "data" / "conversations_test.jsonl"
    convs = [json.loads(l) for l in cp.read_text(encoding="utf-8").split("\n") if l.strip()] if cp.exists() else []
    rep = {"hardware": hardware_info(), "slo_ms": args.slo_ms, "duration_s": args.duration,
           "no_cache": not args.use_cache, "levels": []}
    for mode in args.modes:
        for users in args.levels:
            r = asyncio.run(run_level(args.api, mode, users, args.duration, queries, convs, args.timeout, args.seed,
                                      not args.use_cache))
            rep["levels"].append(r)
            print(f"{mode:<16} users={users:<3} qps={r['throughput_qps']:<7} p95={r['latency_ms'].get('p95')} ms "
                  f"fail={r['failure_rate']} cache_hits={r['cache_hit_rate']} gpu_peak={r['gpu_memory'].get('peak_gb', 'n/a')}")
    smart = [r for r in rep["levels"] if r["mode"] == "smart_ai_search" and r["latency_ms"].get("p95", 1e9) < args.slo_ms
             and r["failure_rate"] == 0]
    rep["knee"] = max((r["users"] for r in smart), default=None)
    out = load_settings().paths.results_dir / "concurrency_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    out.with_suffix(".md").write_text(to_md(rep), encoding="utf-8")
    print(f"knee={rep['knee']} -> {out}")


if __name__ == "__main__":
    main()
