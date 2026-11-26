"""CLI wrapper for batched inference & trustworthy evaluation on a HEMFMedLLM checkpoint."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if importlib.util.find_spec("med_vlm") is None and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from med_vlm.evaluation.inference import (
    main,
    parse_diagnosis_prediction,
    parse_multilabel_diagnosis_prediction,
    run_inference_and_evaluate,
)

__all__ = [
    "main",
    "parse_diagnosis_prediction",
    "parse_multilabel_diagnosis_prediction",
    "run_inference_and_evaluate",
]

if __name__ == "__main__":
    main()
