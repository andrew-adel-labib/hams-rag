"""Make ``hams_rag`` importable when scripts are run without ``pip install -e .``, and make the console
UTF-8 so Arabic prints correctly on every OS (Windows consoles default to a legacy code page)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _stream in (sys.stdin, sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # replaced or detached streams (pytest capture, notebooks)
        pass
