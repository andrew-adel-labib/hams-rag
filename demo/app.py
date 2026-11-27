#!/usr/bin/env python
"""Local demo: the API plus the web UI (demo/web) on one port.

    python demo/app.py                         # profile from HAMS_PROFILE (default: finetuned)
    HAMS_PROFILE=mock python demo/app.py       # CPU only, no GPU services needed
    python demo/app.py --port 8080 --reload

Open http://localhost:8000 and choose Quick search, Smart answer or Conversation.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--reload", action="store_true")
    args = ap.parse_args()
    if args.profile:
        os.environ["HAMS_PROFILE"] = args.profile
    import uvicorn

    uvicorn.run("hams_rag.api.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
