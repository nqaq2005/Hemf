"""Trustworthy evaluation metrics for Med-VLM HEMF."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np


def _binary_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 0.0
    return (2.0 * tp) / denom


def compute_classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute sample-level Accuracy, Macro-F1, and Per-class F1."""
    y_true_list = list(y_true)
    y_pred_list = list(y_pred)
    if len(y_true_list) != len(y_pred_list):
        raise ValueError(
            f"y_true and y_pred must have the same length, got {len(y_true_list)} and {len(y_pred_list)}"
        )
    if len(y_true_list) == 0:
        raise ValueError("y_true and y_pred must be non-empty")

    correct = sum(1 for yt, yp in zip(y_true_list, y_pred_list) if yt == yp)
    accuracy = correct / len(y_true_list)

    if class_names is not None:
        all_ints = all(
            isinstance(v, (int, np.integer)) and not isinstance(v, bool)
            for v in y_true_list + y_pred_list
        )
        if all_ints:
            label_to_name = {idx: name for idx, name in enumerate(class_names)}
            classes = list(range(len(class_names)))
        else:
            label_to_name = {name: name for name in class_names}
            classes = list(class_names)
    else:
        classes = sorted(set(y_true_list) | set(y_pred_list))
        label_to_name = {c: c for c in classes}

    per_class_f1: dict[Any, float] = {}
    for cls in classes:
        tp = sum(1 for yt, yp in zip(y_true_list, y_pred_list) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true_list, y_pred_list) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true_list, y_pred_list) if yt == cls and yp != cls)
        per_class_f1[label_to_name[cls]] = _binary_f1(tp, fp, fn)

    macro_f1 = sum(per_class_f1.values()) / len(per_class_f1)
    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "per_class_f1": per_class_f1,
    }


def compute_checkup_level_metrics(
    checkup_ids: Sequence[Any],
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    uncertainties: Sequence[float] | None = None,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate prompt paraphrases per checkup_id via majority vote.

    Tie-breaks by lowest mean uncertainty among tied predicted labels when
    `uncertainties` is provided, otherwise deterministically by label sort order.
    """
    ids_list = list(checkup_ids)
    y_true_list = list(y_true)
    y_pred_list = list(y_pred)
    n = len(ids_list)
    if not (n == len(y_true_list) == len(y_pred_list)):
        raise ValueError("checkup_ids, y_true, and y_pred must have the same length")
    if n == 0:
        raise ValueError("Inputs must be non-empty")

    unc_list: list[float] | None = None
    if uncertainties is not None:
        unc_list = [float(u) for u in uncertainties]
        if len(unc_list) != n:
            raise ValueError("uncertainties must have the same length as checkup_ids")

    grouped_true: dict[Any, Any] = {}
    grouped_preds: dict[Any, list[tuple[Any, float | None]]] = defaultdict(list)

    for idx, cid in enumerate(ids_list):
        yt = y_true_list[idx]
        yp = y_pred_list[idx]
        u = unc_list[idx] if unc_list is not None else None
        if cid in grouped_true and grouped_true[cid] != yt:
            raise ValueError(f"Inconsistent ground-truth labels for checkup_id={cid!r}")
        grouped_true[cid] = yt
        grouped_preds[cid].append((yp, u))

    agg_true: list[Any] = []
    agg_pred: list[Any] = []

    for cid in grouped_true:
        entries = grouped_preds[cid]
        counts = Counter(yp for yp, _ in entries)
        max_votes = max(counts.values())
        tied_labels = [lbl for lbl, cnt in counts.items() if cnt == max_votes]

        if len(tied_labels) == 1:
            winner = tied_labels[0]
        elif unc_list is not None:
            def _mean_unc(label: Any) -> float:
                vals = [u for yp, u in entries if yp == label and u is not None]
                return sum(vals) / len(vals)

            winner = min(tied_labels, key=lambda lbl: (_mean_unc(lbl), lbl))
        else:
            winner = min(tied_labels)

        agg_true.append(grouped_true[cid])
        agg_pred.append(winner)

    metrics = compute_classification_metrics(agg_true, agg_pred, class_names=class_names)
    metrics["num_checkups"] = len(agg_true)
    return metrics


def compute_multilabel_metrics(
    y_true_bin: Sequence[Sequence[int]] | np.ndarray,
    y_pred_bin: Sequence[Sequence[int]] | np.ndarray,
    label_counts: Sequence[int] | np.ndarray | None = None,
    head_thresh: int = 200,
    tail_thresh: int = 20,
) -> dict[str, Any]:
    """Compute Micro-F1, Macro-F1, and Head/Medium/Tail bucketed Macro-F1."""
    yt = np.asarray(y_true_bin, dtype=np.int64)
    yp = np.asarray(y_pred_bin, dtype=np.int64)
    if yt.ndim != 2 or yp.ndim != 2:
        raise ValueError("y_true_bin and y_pred_bin must be 2D arrays of shape (N, C)")
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true_bin={yt.shape}, y_pred_bin={yp.shape}")
    if yt.shape[0] == 0 or yt.shape[1] == 0:
        raise ValueError("y_true_bin and y_pred_bin must be non-empty")

    yt_b = yt > 0
    yp_b = yp > 0

    tp_per_class = np.sum(yt_b & yp_b, axis=0)
    fp_per_class = np.sum((~yt_b) & yp_b, axis=0)
    fn_per_class = np.sum(yt_b & (~yp_b), axis=0)

    denom_per_class = 2 * tp_per_class + fp_per_class + fn_per_class
    per_class_f1 = np.where(
        denom_per_class > 0, (2.0 * tp_per_class) / np.maximum(denom_per_class, 1), 0.0
    )

    total_tp = int(np.sum(tp_per_class))
    total_fp = int(np.sum(fp_per_class))
    total_fn = int(np.sum(fn_per_class))
    micro_f1 = _binary_f1(total_tp, total_fp, total_fn)
    macro_f1 = float(np.mean(per_class_f1))

    if label_counts is None:
        counts = np.sum(yt_b, axis=0)
    else:
        counts = np.asarray(label_counts)
        if counts.shape != (yt.shape[1],):
            raise ValueError(
                f"label_counts must have length {yt.shape[1]}, got shape {counts.shape}"
            )

    head_mask = counts >= head_thresh
    medium_mask = (counts >= tail_thresh) & (counts < head_thresh)
    tail_mask = counts < tail_thresh

    def _bucket_mean(mask: np.ndarray) -> float:
        if not np.any(mask):
            return float("nan")
        return float(np.mean(per_class_f1[mask]))

    return {
        "micro_f1": float(micro_f1),
        "macro_f1": macro_f1,
        "head_macro_f1": _bucket_mean(head_mask),
        "medium_macro_f1": _bucket_mean(medium_mask),
        "tail_macro_f1": _bucket_mean(tail_mask),
        "per_class_f1": [float(v) for v in per_class_f1],
    }


def _normalize_vqa_text(text: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", str(text).lower())
    return " ".join(cleaned.split())


def _token_f1(pred_norm: str, ref_norm: str) -> float:
    pred_tokens = pred_norm.split()
    ref_tokens = ref_norm.split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def compute_vqa_metrics(
    preds: Sequence[str],
    refs: Sequence[str],
    answer_types: Sequence[str],
) -> dict[str, Any]:
    """Compute SLAKE VQA Closed-ended Accuracy, Open-ended Token-F1/EM, and Overall score."""
    preds_list = list(preds)
    refs_list = list(refs)
    types_list = list(answer_types)
    n = len(preds_list)
    if not (n == len(refs_list) == len(types_list)):
        raise ValueError("preds, refs, and answer_types must have the same length")
    if n == 0:
        raise ValueError("Inputs must be non-empty")

    closed_scores: list[float] = []
    open_f1s: list[float] = []
    open_ems: list[float] = []
    overall_scores: list[float] = []

    for pred, ref, ans_type in zip(preds_list, refs_list, types_list):
        pred_norm = _normalize_vqa_text(pred)
        ref_norm = _normalize_vqa_text(ref)
        em = 1.0 if pred_norm == ref_norm else 0.0
        kind = str(ans_type).strip().upper()
        if kind == "CLOSED":
            closed_scores.append(em)
            overall_scores.append(em)
        elif kind == "OPEN":
            f1 = _token_f1(pred_norm, ref_norm)
            open_f1s.append(f1)
            open_ems.append(em)
            overall_scores.append(f1)
        else:
            raise ValueError(f"Unsupported answer_type: {ans_type!r} (expected 'CLOSED' or 'OPEN')")

    closed_accuracy = (
        float(sum(closed_scores) / len(closed_scores)) if closed_scores else float("nan")
    )
    open_token_f1 = float(sum(open_f1s) / len(open_f1s)) if open_f1s else float("nan")
    open_exact_match = float(sum(open_ems) / len(open_ems)) if open_ems else float("nan")
    overall_score = float(sum(overall_scores) / len(overall_scores))

    return {
        "closed_accuracy": closed_accuracy,
        "open_token_f1": open_token_f1,
        "open_exact_match": open_exact_match,
        "overall_score": overall_score,
        "num_closed": len(closed_scores),
        "num_open": len(open_f1s),
    }


def compute_ece(
    confidences: Sequence[float] | np.ndarray,
    correctness: Sequence[int | float | bool] | np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) in [0, 1]."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.float64)
    if conf.ndim != 1 or corr.ndim != 1 or conf.shape != corr.shape:
        raise ValueError("confidences and correctness must be 1D sequences of the same length")
    if conf.size == 0:
        raise ValueError("confidences and correctness must be non-empty")

    conf = np.clip(conf, 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(conf.size)

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bin_acc = float(np.mean(corr[mask]))
        bin_conf = float(np.mean(conf[mask]))
        ece += abs(bin_acc - bin_conf) * (count / n)

    return float(ece)


def compute_error_detection_auroc(
    uncertainties: Sequence[float] | np.ndarray,
    correctness: Sequence[int | float | bool] | np.ndarray,
) -> float:
    """Compute AUROC for detecting errors (correctness == 0) using higher uncertainty.

    Returns float('nan') for degenerate all-correct or all-wrong inputs.
    """
    unc = np.asarray(uncertainties, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.float64)
    if unc.ndim != 1 or corr.ndim != 1 or unc.shape != corr.shape:
        raise ValueError("uncertainties and correctness must be 1D sequences of the same length")
    if unc.size == 0:
        raise ValueError("uncertainties and correctness must be non-empty")

    is_error = corr == 0
    n_err = int(np.sum(is_error))
    n_cor = int(unc.size - n_err)
    if n_err == 0 or n_cor == 0:
        return float("nan")

    # Compute 1-based average ranks in O(N log N)
    order = np.argsort(unc, kind="mergesort")
    sorted_unc = unc[order]
    n = unc.size
    ranks_sorted = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_unc[j] == sorted_unc[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks_sorted[i:j] = avg_rank
        i = j

    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted

    rank_sum_errors = float(np.sum(ranks[is_error]))
    auroc = (rank_sum_errors - n_err * (n_err + 1) / 2.0) / (n_err * n_cor)
    return float(auroc)


def compute_accuracy_rejection_curve(
    uncertainties: Sequence[float] | np.ndarray,
    correctness: Sequence[int | float | bool] | np.ndarray,
    rejection_rates: Sequence[float] = (0.0, 0.05, 0.1, 0.2, 0.3),
) -> dict[str, Any]:
    """Compute retained accuracy across rejection rates and Area Under Risk-Coverage (AURC).

    Samples are ordered by ascending uncertainty; tied uncertainty groups use
    group-averaged correctness so results are invariant to input order.
    """
    unc = np.asarray(uncertainties, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.float64)
    if unc.ndim != 1 or corr.ndim != 1 or unc.shape != corr.shape:
        raise ValueError("uncertainties and correctness must be 1D sequences of the same length")
    if unc.size == 0:
        raise ValueError("uncertainties and correctness must be non-empty")

    n = unc.size
    order = np.argsort(unc, kind="mergesort")
    sorted_unc = unc[order]
    sorted_corr = corr[order].copy()

    # Replace each tied-uncertainty block with its mean correctness for order invariance
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_unc[j] == sorted_unc[i]:
            j += 1
        if j - i > 1:
            sorted_corr[i:j] = float(np.mean(sorted_corr[i:j]))
        i = j

    cum_correct = np.cumsum(sorted_corr)
    coverages = np.arange(1, n + 1, dtype=np.float64)
    selective_risks = 1.0 - (cum_correct / coverages)
    aurc = float(np.mean(selective_risks))

    rates_list = [float(r) for r in rejection_rates]
    accuracies: dict[float, float] = {}
    for r in rates_list:
        if r < 0.0 or r >= 1.0:
            raise ValueError(f"rejection_rate must be in [0.0, 1.0), got {r}")
        n_drop = int(round(r * n))
        n_keep = max(1, n - n_drop)
        accuracies[r] = float(cum_correct[n_keep - 1] / n_keep)

    return {
        "rejection_rates": rates_list,
        "accuracies": accuracies,
        "aurc": aurc,
    }


def compute_missing_modality_summary(
    results_by_drop_rate: Mapping[float, Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize missing-modality degradation and normalized retention AUC across drop rates."""
    if not results_by_drop_rate:
        raise ValueError("results_by_drop_rate must be non-empty")

    sorted_rates = sorted(float(r) for r in results_by_drop_rate.keys())
    rate_lookup = {float(k): v for k, v in results_by_drop_rate.items()}

    # Collect scalar numeric metric keys present across all drop rates
    common_keys: list[str] = []
    first_metrics = rate_lookup[sorted_rates[0]]
    for key, val in first_metrics.items():
        if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
            if all(
                key in rate_lookup[r]
                and isinstance(rate_lookup[r][key], (int, float, np.number))
                and not isinstance(rate_lookup[r][key], bool)
                for r in sorted_rates
            ):
                common_keys.append(key)

    xs = np.asarray(sorted_rates, dtype=np.float64)
    span = float(xs[-1] - xs[0])
    metrics_summary: dict[str, dict[str, float]] = {}

    for key in common_keys:
        ys = np.asarray([float(rate_lookup[r][key]) for r in sorted_rates], dtype=np.float64)
        baseline = float(ys[0])
        worst_drop = float(ys[-1])
        degradation_delta = baseline - worst_drop

        if len(sorted_rates) == 1 or span == 0.0:
            raw_auc = baseline
        else:
            area = float(np.sum(0.5 * (ys[:-1] + ys[1:]) * np.diff(xs)))
            raw_auc = area / span

        if baseline == 0.0:
            normalized_retention_auc = float("nan")
        else:
            normalized_retention_auc = raw_auc / baseline

        metrics_summary[key] = {
            "baseline": baseline,
            "worst_drop": worst_drop,
            "degradation_delta": float(degradation_delta),
            "raw_auc": float(raw_auc),
            "normalized_retention_auc": float(normalized_retention_auc),
        }

    return {
        "drop_rates": sorted_rates,
        "metrics": metrics_summary,
    }


def compute_bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
    group_ids: Sequence[Any] | None = None,
) -> dict[str, float]:
    """Compute bootstrap confidence interval for the mean, with optional cluster resampling.

    When `group_ids` is provided, performs cluster bootstrap by resampling unique
    groups (e.g., `patient_id` or `checkup_id`) with replacement and computing the
    mean over all samples in the resampled groups.
    """
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(
            f"confidence_level must be in (0.0, 1.0), got {confidence_level}"
        )

    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim != 1 or vals.size == 0:
        raise ValueError("values must be a non-empty 1D sequence")

    obs_mean = float(np.mean(vals))
    rng = np.random.default_rng(seed)

    if group_ids is None:
        indices = rng.integers(0, vals.size, size=(n_bootstrap, vals.size))
        boot_means = np.mean(vals[indices], axis=1)
    else:
        group_ids_list = list(group_ids)
        if len(group_ids_list) != vals.size:
            raise ValueError(
                f"group_ids must have the same length as values, got {len(group_ids_list)} and {vals.size}"
            )
        grouped_sums: dict[Any, float] = defaultdict(float)
        grouped_counts: dict[Any, int] = defaultdict(int)
        for gid, v in zip(group_ids_list, vals):
            grouped_sums[gid] += float(v)
            grouped_counts[gid] += 1

        group_sums_arr = np.asarray(list(grouped_sums.values()), dtype=np.float64)
        group_counts_arr = np.asarray(list(grouped_counts.values()), dtype=np.float64)
        num_groups = group_sums_arr.size

        sampled_groups = rng.integers(0, num_groups, size=(n_bootstrap, num_groups))
        boot_means = np.sum(group_sums_arr[sampled_groups], axis=1) / np.sum(
            group_counts_arr[sampled_groups], axis=1
        )

    alpha = 1.0 - confidence_level
    lo, hi = np.percentile(
        boot_means, [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)]
    )
    boot_std = float(np.std(boot_means, ddof=1)) if n_bootstrap > 1 else 0.0

    return {
        "mean": float(obs_mean),
        "std": float(boot_std),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "confidence_level": float(confidence_level),
        "n_bootstrap": int(n_bootstrap),
    }


def compute_mcnemar_test(
    correct_a: Sequence[int | bool],
    correct_b: Sequence[int | bool],
) -> dict[str, float]:
    """Compute continuity-corrected McNemar's test comparing two paired models."""
    a_list = list(correct_a)
    b_list = list(correct_b)
    if len(a_list) != len(b_list):
        raise ValueError(
            f"correct_a and correct_b must have the same length, got {len(a_list)} and {len(b_list)}"
        )
    if len(a_list) == 0:
        raise ValueError("correct_a and correct_b must be non-empty")

    n_10 = sum(1 for ca, cb in zip(a_list, b_list) if bool(ca) and not bool(cb))
    n_01 = sum(1 for ca, cb in zip(a_list, b_list) if not bool(ca) and bool(cb))

    discordant = n_10 + n_01
    diff = abs(n_10 - n_01)
    if discordant > 0 and diff > 1.0:
        chi2 = ((diff - 1.0) ** 2) / discordant
    else:
        chi2 = 0.0

    p_value = math.erfc(math.sqrt(chi2 / 2.0)) if discordant > 0 else 1.0

    return {
        "n_a_only": int(n_10),
        "n_b_only": int(n_01),
        "chi2": float(chi2),
        "p_value": float(p_value),
    }
