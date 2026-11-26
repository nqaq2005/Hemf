"""Shared constants for Med-VLM models, datasets, training, and evaluation."""

from __future__ import annotations

from typing import Tuple

MODALITY_RGB: int = 0
MODALITY_XRAY: int = 1
MODALITY_OTHER: int = 2

VALID_BACKBONES: Tuple[str, ...] = ("pure_llm", "vlm_decoder_only", "native_vlm")
VALID_EVAL_TASKS: Tuple[str, ...] = ("dental_6class", "dental_121class", "slake_vqa")
DEFAULT_DROP_RATES: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

__all__ = [
    "MODALITY_RGB",
    "MODALITY_XRAY",
    "MODALITY_OTHER",
    "VALID_BACKBONES",
    "VALID_EVAL_TASKS",
    "DEFAULT_DROP_RATES",
]
