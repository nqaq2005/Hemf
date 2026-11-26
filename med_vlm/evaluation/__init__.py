"""Trustworthy evaluation metrics, prediction evaluator, and checkpoint inference."""

from __future__ import annotations

from med_vlm.evaluation.evaluator import (
    evaluate_predictions,
    run_missing_modality_stress_test,
)
from med_vlm.evaluation.inference import (
    parse_diagnosis_prediction,
    run_inference_and_evaluate,
)
from med_vlm.evaluation.metrics import (
    compute_accuracy_rejection_curve,
    compute_checkup_level_metrics,
    compute_classification_metrics,
    compute_ece,
    compute_error_detection_auroc,
    compute_missing_modality_summary,
    compute_multilabel_metrics,
    compute_vqa_metrics,
)

__all__ = [
    "compute_classification_metrics",
    "compute_checkup_level_metrics",
    "compute_multilabel_metrics",
    "compute_vqa_metrics",
    "compute_ece",
    "compute_error_detection_auroc",
    "compute_accuracy_rejection_curve",
    "compute_missing_modality_summary",
    "evaluate_predictions",
    "run_missing_modality_stress_test",
    "parse_diagnosis_prediction",
    "run_inference_and_evaluate",
]
