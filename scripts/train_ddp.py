"""CLI wrapper for multi-GPU DDP 2-stage HEMFMedLLM training (launch via torchrun)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if importlib.util.find_spec("med_vlm") is None and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from med_vlm.training.trainer_ddp import main

if __name__ == "__main__":
    main()
