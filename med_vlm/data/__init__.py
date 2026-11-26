"""Data loading, prompting, and dataset split preparation for Med-VLM."""

from __future__ import annotations

from typing import Any

from med_vlm.constants import MODALITY_OTHER, MODALITY_RGB, MODALITY_XRAY

__all__ = [
    "MODALITY_RGB",
    "MODALITY_XRAY",
    "MODALITY_OTHER",
    "UnifiedMedicalDataset",
    "MultiImageCollator",
    "prepare_text_tensors",
]


def __getattr__(name: str) -> Any:
    if name == "prepare_text_tensors":
        from med_vlm.data.prompting import prepare_text_tensors

        return prepare_text_tensors
    if name in ("UnifiedMedicalDataset", "MultiImageCollator"):
        from med_vlm.data import unified_dataset

        return getattr(unified_dataset, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
