"""Evaluation CLI & public evaluation functions integrating med_vlm.evaluation.metrics.

Supports:
- Dental 6-class (sample-level & checkup-level)
- Dental 121-class (Micro/Macro + Head/Medium/Tail)
- SLAKE VQA (Closed/Open)
- Trustworthy metrics (ECE, Error-Detection AUROC, Accuracy-Rejection Curve)
- Missing-Modality Stress Test across rgb_drop_prob in [0.0, 0.25, 0.5, 0.75, 1.0].
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from med_vlm.constants import DEFAULT_DROP_RATES
from med_vlm.evaluation.metrics import (
    _normalize_vqa_text,
    compute_accuracy_rejection_curve,
    compute_checkup_level_metrics,
    compute_classification_metrics,
    compute_ece,
    compute_error_detection_auroc,
    compute_missing_modality_summary,
    compute_multilabel_metrics,
    compute_vqa_metrics,
)


def _extract_trustworthy_signals(
    records: Sequence[Mapping[str, Any]],
) -> tuple[Optional[list[float]], Optional[list[float]]]:
    """Extract aligned (uncertainties, confidences) if present on records."""
    has_unc = all("uncertainty" in r and r["uncertainty"] is not None for r in records)
    has_conf = all("confidence" in r and r["confidence"] is not None for r in records)
    if not has_unc and not has_conf:
        return None, None

    if has_unc and has_conf:
        unc = [float(r["uncertainty"]) for r in records]
        conf = [float(r["confidence"]) for r in records]
    elif has_unc:
        unc = [float(r["uncertainty"]) for r in records]
        has_conflict = all("conflict" in r and r["conflict"] is not None for r in records)
        if has_conflict:
            conf = [
                max(0.0, min(1.0, (1.0 - u) * (1.0 - max(0.0, min(1.0, float(r["conflict"]))))))
                for u, r in zip(unc, records)
            ]
        else:
            conf = [max(0.0, min(1.0, 1.0 - u)) for u in unc]
    else:
        conf = [float(r["confidence"]) for r in records]
        unc = [max(0.0, min(1.0, 1.0 - c)) for c in conf]
    return unc, conf


def _compute_trustworthy_block(
    uncertainties: Optional[Sequence[float]],
    confidences: Optional[Sequence[float]],
    correctness: Sequence[int | float],
    n_bins: int = 10,
    rejection_rates: Sequence[float] = (0.0, 0.05, 0.1, 0.2, 0.3),
) -> dict[str, Any]:
    if uncertainties is None or confidences is None:
        return {}
    return {
        "ece": compute_ece(confidences, correctness, n_bins=n_bins),
        "error_detection_auroc": compute_error_detection_auroc(uncertainties, correctness),
        "accuracy_rejection": compute_accuracy_rejection_curve(
            uncertainties, correctness, rejection_rates=rejection_rates
        ),
    }


def evaluate_predictions(
    records: Sequence[Mapping[str, Any]],
    task: str = "dental_6class",
    class_names: Optional[Sequence[str]] = None,
    label_counts: Optional[Sequence[int]] = None,
    head_thresh: int = 200,
    tail_thresh: int = 20,
    n_bins: int = 10,
    rejection_rates: Sequence[float] = (0.0, 0.05, 0.1, 0.2, 0.3),
) -> dict[str, Any]:
    """Evaluate prediction records for Dental 6-class, Dental 121-class, or SLAKE VQA."""
    if not records:
        raise ValueError("records must be non-empty")

    uncertainties, confidences = _extract_trustworthy_signals(records)

    if task == "dental_6class":
        y_true = [r["y_true"] for r in records]
        y_pred = [r["y_pred"] for r in records]
        result = compute_classification_metrics(y_true, y_pred, class_names=class_names)

        if all("checkup_id" in r and r["checkup_id"] not in (None, "") for r in records):
            checkup_ids = [r["checkup_id"] for r in records]
            result["checkup_level"] = compute_checkup_level_metrics(
                checkup_ids=checkup_ids,
                y_true=y_true,
                y_pred=y_pred,
                uncertainties=uncertainties,
                class_names=class_names,
            )

        correctness = [1 if yt == yp else 0 for yt, yp in zip(y_true, y_pred)]
    elif task == "dental_121class":
        y_true_bin = [r["y_true_bin"] for r in records]
        y_pred_bin = [r["y_pred_bin"] for r in records]
        result = compute_multilabel_metrics(
            y_true_bin=y_true_bin,
            y_pred_bin=y_pred_bin,
            label_counts=label_counts,
            head_thresh=head_thresh,
            tail_thresh=tail_thresh,
        )
        correctness = [
            1 if list(yt) == list(yp) else 0 for yt, yp in zip(y_true_bin, y_pred_bin)
        ]
    elif task == "slake_vqa":
        preds = [str(r["pred"]) for r in records]
        refs = [str(r["ref"]) for r in records]
        answer_types = [str(r["answer_type"]) for r in records]
        result = compute_vqa_metrics(preds=preds, refs=refs, answer_types=answer_types)

        correctness = [
            1 if _normalize_vqa_text(p) == _normalize_vqa_text(ref) else 0
            for p, ref in zip(preds, refs)
        ]
    else:
        raise ValueError(
            f"Unsupported task: {task!r}. Expected 'dental_6class', 'dental_121class', or 'slake_vqa'."
        )

    trustworthy = _compute_trustworthy_block(
        uncertainties, confidences, correctness, n_bins=n_bins, rejection_rates=rejection_rates
    )
    if trustworthy:
        result["trustworthy"] = trustworthy
    if uncertainties is not None:
        result["mean_uncertainty"] = float(sum(uncertainties) / len(uncertainties))
    if all("conflict" in r and r["conflict"] is not None for r in records):
        result["mean_conflict"] = float(
            sum(float(r["conflict"]) for r in records) / len(records)
        )
    return result


def run_missing_modality_stress_test(
    predict_for_drop_rate: Callable[[float], Sequence[Mapping[str, Any]]],
    task: str = "dental_6class",
    drop_rates: Sequence[float] = DEFAULT_DROP_RATES,
    **eval_kwargs: Any,
) -> dict[str, Any]:
    """Run evaluation across missing-modality drop rates and summarize degradation & retention AUC."""
    per_drop_rate: dict[float, dict[str, Any]] = {}
    for rate in drop_rates:
        r = float(rate)
        preds = predict_for_drop_rate(r)
        per_drop_rate[r] = evaluate_predictions(preds, task=task, **eval_kwargs)

    summary = compute_missing_modality_summary(per_drop_rate)
    return {
        "per_drop_rate": per_drop_rate,
        "summary": summary,
    }


def _load_records(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if p.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list of prediction records in {p}")
    return data


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Med-VLM HEMF predictions.")
    parser.add_argument("--predictions", type=str, required=True, help="Path to predictions JSON/JSONL.")
    parser.add_argument(
        "--task",
        type=str,
        default="dental_6class",
        choices=["dental_6class", "dental_121class", "slake_vqa"],
    )
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path.")
    parser.add_argument("--n-bins", type=int, default=10)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = parse_args(argv)
    records = _load_records(args.predictions)
    metrics = evaluate_predictions(records, task=args.task, n_bins=args.n_bins)
    formatted = json.dumps(metrics, indent=2)
    print(formatted)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(formatted + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    main()
