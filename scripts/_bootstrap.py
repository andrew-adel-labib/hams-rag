"""Make ``hams_rag`` importable when scripts are run without ``pip install -e .``, and make the console
UTF-8 so Arabic prints correctly on every OS (Windows consoles default to a legacy code page)."""
import os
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


def single_gpu(script: str) -> None:
    """Train on ONE GPU unless launched by torchrun/accelerate.

    With 2+ visible GPUs (Kaggle T4 x2) the Hugging Face Trainer wraps the model in torch DataParallel,
    which the cross-encoder losses (``'DataParallel' object has no attribute 'device'``) and 4-bit QLoRA
    models do not support. Must run before CUDA is first used. An explicit single-device
    CUDA_VISIBLE_DEVICES is respected; a list keeps only its first device.
    """
    if "LOCAL_RANK" in os.environ:
        return
    current = os.environ.get("CUDA_VISIBLE_DEVICES")
    if current is None or "," in current:
        os.environ["CUDA_VISIBLE_DEVICES"] = (current or "0").split(",")[0].strip()
        print(f"{script}: training on one GPU (CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']})",
              flush=True)
