#!/usr/bin/env python
"""Run one query in any mode and print the API payload as JSON.

    python scripts/infer.py --mode quick_search --query "سياسة الاسترجاع"
    python scripts/infer.py --mode smart_ai_search --query "What is the SLA for premium support?"
    python scripts/infer.py --mode interactive --session new --query "كم رسوم التركيب؟"
    python scripts/infer.py --mode interactive --repl                 # multi-turn console
    python scripts/infer.py --api http://localhost:8000 --mode smart_ai_search --query "..."
    python scripts/infer.py --api http://localhost:8000 --mode smart_ai_search --stream --query "..."
    python scripts/infer.py --profile mock --mode smart_ai_search --query "..."     # CPU only, no GPU

--stream (with --api) prints the answer token by token as the server streams it (Server-Sent
Events), then the final payload: the same as `curl -N`, on every OS.

In-process runs (no --api) keep interactive sessions only for the life of the process; use
--repl, or --api with the running service (Valkey) for persistent sessions.
"""
import argparse
import asyncio
import json
import sys

import _bootstrap  # noqa: F401


def show(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


async def run_local(args) -> None:
    from hams_rag.config import load_settings
    from hams_rag.runtime import Runtime

    rt = Runtime(load_settings(args.config, profile=args.profile), with_ai=args.mode != "quick_search")
    if args.mode == "quick_search":
        show(rt.quick.search(args.query, args.top_k).model_dump())
    elif args.mode == "smart_ai_search":
        show(await rt.smart.answer(args.query))
    elif args.repl:
        sid = None
        print("Interactive session. Empty line to quit.")
        while True:
            q = input("you> ").strip()
            if not q:
                break
            p = await rt.interactive.answer(q, sid)
            sid = p["session_id"]
            print(f"[turn {p['turn']}] rewritten: {p['query_rewritten']}\n{p['answer']}")
            for c in p["citations"]:
                print(f"   [{c['id']}] {c['doc_id']} p{c['page']} {c['section']}")
            if p["suggested_followups"]:
                print("   follow-ups: " + " | ".join(p["suggested_followups"]))
            print(f"   latency: {p['latency_ms']}")
    else:
        show(await rt.interactive.answer(args.query, None if args.session in (None, "new") else args.session))


def run_api(args) -> int:
    import httpx

    body = {"mode": args.mode, "query": args.query, "top_k": args.top_k,
            "session_id": None if args.session in (None, "new") else args.session}
    url = f"{args.api.rstrip('/')}/v1/search"
    if not args.stream:
        resp = httpx.post(url, json=body, timeout=120)
        show(resp.json())
        return 0 if resp.is_success else 1
    body["stream"] = True
    event, final = None, None
    with httpx.stream("POST", url, json=body, timeout=120) as resp:
        if not resp.is_success:
            resp.read()
            show(resp.json())
            return 1
        for line in resp.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip())
                if event == "meta":
                    print(f"[meta] {json.dumps(data, ensure_ascii=False)}", file=sys.stderr, flush=True)
                elif event == "token":
                    print(data, end="", flush=True)
                elif event == "final":
                    final = data
    print()
    if final is not None:
        show(final)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["quick_search", "smart_ai_search", "interactive"], default="quick_search")
    ap.add_argument("--query", default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--session", default=None, help="session id or 'new' (interactive)")
    ap.add_argument("--repl", action="store_true")
    ap.add_argument("--api", default=None, help="URL of the running service, e.g. http://localhost:8000")
    ap.add_argument("--stream", action="store_true", help="with --api: stream tokens as they are generated")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    if not args.query and not args.repl:
        ap.error("--query is required (or use --repl with --mode interactive)")
    if args.stream and not args.api:
        ap.error("--stream needs --api (in-process runs print the complete payload)")
    if args.stream and args.mode == "quick_search":
        ap.error("--stream applies to smart_ai_search and interactive")
    if args.api:
        sys.exit(run_api(args))
    asyncio.run(run_local(args))


if __name__ == "__main__":
    main()
