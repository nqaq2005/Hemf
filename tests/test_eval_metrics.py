import math
import pytest
import torch

from med_vlm.evaluation.evaluator import (
    _extract_trustworthy_signals,
    run_missing_modality_stress_test,
)
from med_vlm.evaluation.metrics import (
    compute_accuracy_rejection_curve,
    compute_bootstrap_ci,
    compute_checkup_level_metrics,
    compute_classification_metrics,
    compute_ece,
    compute_error_detection_auroc,
    compute_mcnemar_test,
    compute_missing_modality_summary,
    compute_multilabel_metrics,
    compute_vqa_metrics,
)
from med_vlm.models.evidential_ops import (
    averaging_combine_beta,
    averaging_combine_dirichlet,
    dempster_combine_beta,
    dempster_combine_dirichlet,
)


def test_classification_metrics_multiclass_handworked():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    class_names = ["normal", "caries", "periapical"]

    result = compute_classification_metrics(y_true, y_pred, class_names=class_names)

    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["per_class_f1"]["normal"] == pytest.approx(0.5)
    assert result["per_class_f1"]["caries"] == pytest.approx(0.8)
    assert result["per_class_f1"]["periapical"] == pytest.approx(2 / 3)
    assert result["macro_f1"] == pytest.approx(59 / 90)


def test_checkup_level_metrics_majority_and_tiebreak():
    checkup_ids = ["c1", "c1", "c1", "c2", "c2", "c3", "c3", "c3", "c3"]
    y_true =      [1,    1,    1,    1,    1,    0,    0,    0,    0]
    y_pred =      [1,    1,    0,    0,    1,    0,    0,    2,    2]
    uncertainties = [0.2, 0.3, 0.1, 0.8, 0.2, 0.5, 0.5, 0.1, 0.3]

    with_unc = compute_checkup_level_metrics(
        checkup_ids, y_true, y_pred, uncertainties=uncertainties
    )
    assert with_unc["accuracy"] == pytest.approx(2 / 3)
    assert with_unc["macro_f1"] == pytest.approx(1 / 3)
    assert with_unc["num_checkups"] == 3

    without_unc = compute_checkup_level_metrics(checkup_ids, y_true, y_pred)
    assert without_unc["accuracy"] == pytest.approx(2 / 3)
    assert without_unc["macro_f1"] == pytest.approx(2 / 3)
    assert without_unc["num_checkups"] == 3


def test_checkup_level_metrics_respects_class_names_with_other_fallback():
    classes = ["Dental Caries", "Gingivitis"]
    checkup_ids = ["c1", "c2", "c3"]
    y_true = ["Dental Caries", "Gingivitis", "Gingivitis"]
    y_pred = ["Dental Caries", "Gingivitis", "Other"]

    res = compute_checkup_level_metrics(
        checkup_ids, y_true, y_pred, class_names=classes
    )
    # Dental Caries: TP=1, FP=0, FN=0 -> F1=1.0
    # Gingivitis: TP=1, FP=0, FN=1 -> F1=2/3
    # Macro-F1 must average strictly over the 2 declared classes (not 3 with "Other")
    assert set(res["per_class_f1"].keys()) == set(classes)
    assert res["accuracy"] == pytest.approx(2 / 3)
    assert res["per_class_f1"]["Dental Caries"] == pytest.approx(1.0)
    assert res["per_class_f1"]["Gingivitis"] == pytest.approx(2 / 3)
    assert res["macro_f1"] == pytest.approx((1.0 + 2 / 3) / 2)
    assert res["num_checkups"] == 3


def test_multilabel_metrics_head_medium_tail_handworked():
    y_true_bin = [
        [1, 1, 0, 0],
        [1, 0, 1, 0],
        [0, 1, 1, 0],
        [0, 0, 0, 1],
    ]
    y_pred_bin = [
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [0, 0, 1, 0],
        [0, 0, 1, 0],
    ]
    label_counts = [250, 200, 50, 10]

    res = compute_multilabel_metrics(
        y_true_bin,
        y_pred_bin,
        label_counts=label_counts,
        head_thresh=200,
        tail_thresh=20,
    )
    assert res["micro_f1"] == pytest.approx(5 / 7)
    assert res["macro_f1"] == pytest.approx(0.575)
    assert res["head_macro_f1"] == pytest.approx(0.75)
    assert res["medium_macro_f1"] == pytest.approx(0.8)
    assert res["tail_macro_f1"] == pytest.approx(0.0)

    # When label_counts is omitted, counts are derived from y_true_bin ([2, 2, 2, 1] -> all Tail)
    res_auto = compute_multilabel_metrics(y_true_bin, y_pred_bin)
    assert math.isnan(res_auto["head_macro_f1"])
    assert math.isnan(res_auto["medium_macro_f1"])
    assert res_auto["tail_macro_f1"] == pytest.approx(0.575)


def test_vqa_metrics_slake_closed_and_open_handworked():
    preds = ["Yes.", "  NO! ", "CT-scan", "Left lung, upper lobe.", "Liver", "heart"]
    refs = ["yes", "Yes", "ct scan", "left lung", "liver!", "brain"]
    answer_types = ["CLOSED", "closed", "CLOSED", "OPEN", "open", "OPEN"]

    res = compute_vqa_metrics(preds, refs, answer_types)

    assert res["closed_accuracy"] == pytest.approx(2 / 3)
    assert res["open_token_f1"] == pytest.approx(5 / 9)
    assert res["open_exact_match"] == pytest.approx(1 / 3)
    assert res["overall_score"] == pytest.approx(11 / 18)
    assert res["num_closed"] == 3
    assert res["num_open"] == 3


def test_ece_handworked_and_boundaries():
    # n_bins=5 -> [0.0, 0.2], (0.2, 0.4], (0.4, 0.6], (0.6, 0.8], (0.8, 1.0]
    confidences = [0.0, 0.5, 0.5, 0.9, 1.0]
    correctness = [0, 1, 0, 1, 0]
    assert compute_ece(confidences, correctness, n_bins=5) == pytest.approx(0.18)

    # Perfect calibration
    assert compute_ece([0.25, 0.25, 0.25, 0.25, 1.0], [1, 0, 0, 0, 1], n_bins=10) == pytest.approx(0.0)
    # Completely overconfident
    assert compute_ece([1.0, 1.0], [0, 0], n_bins=10) == pytest.approx(1.0)


def test_error_detection_auroc_handworked_and_degenerate():
    # Perfect separation (errors have higher uncertainty)
    assert compute_error_detection_auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == pytest.approx(1.0)
    # Inverted separation
    assert compute_error_detection_auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == pytest.approx(0.0)
    # Mixed with ties: errors=[0.5, 0.9], correct=[0.1, 0.5, 0.7] -> 4.5 / 6 = 0.75
    assert compute_error_detection_auroc(
        [0.1, 0.5, 0.5, 0.7, 0.9],
        [1,   1,   0,   1,   0],
    ) == pytest.approx(0.75)
    # Degenerate all-correct and all-wrong
    assert math.isnan(compute_error_detection_auroc([0.1, 0.5, 0.9], [1, 1, 1]))
    assert math.isnan(compute_error_detection_auroc([0.1, 0.5, 0.9], [0, 0, 0]))


def test_accuracy_rejection_curve_and_aurc_handworked():
    uncertainties = [0.9, 0.1, 0.7, 0.3]
    correctness = [0, 1, 0, 1]
    rates = (0.0, 0.25, 0.5, 0.75)

    res = compute_accuracy_rejection_curve(
        uncertainties, correctness, rejection_rates=rates
    )
    assert res["rejection_rates"] == [0.0, 0.25, 0.5, 0.75]
    assert res["accuracies"][0.0] == pytest.approx(0.5)
    assert res["accuracies"][0.25] == pytest.approx(2 / 3)
    assert res["accuracies"][0.5] == pytest.approx(1.0)
    assert res["accuracies"][0.75] == pytest.approx(1.0)
    assert res["aurc"] == pytest.approx(5 / 24)

    # Tied uncertainties should be invariant to input ordering
    tied_a = compute_accuracy_rejection_curve(
        [0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0], rejection_rates=(0.0, 0.5)
    )
    tied_b = compute_accuracy_rejection_curve(
        [0.5, 0.5, 0.5, 0.5], [0, 0, 1, 1], rejection_rates=(0.0, 0.5)
    )
    assert tied_a["accuracies"][0.5] == pytest.approx(0.5)
    assert tied_b["accuracies"][0.5] == pytest.approx(0.5)
    assert tied_a["aurc"] == pytest.approx(0.5)
    assert tied_b["aurc"] == pytest.approx(0.5)


def test_missing_modality_summary_handworked():
    results_by_drop_rate = {
        1.0: {"macro_f1": 0.40, "accuracy": 0.60},
        0.0: {"macro_f1": 0.80, "accuracy": 0.80},
        0.5: {"macro_f1": 0.70, "accuracy": 0.70},
    }
    summary = compute_missing_modality_summary(results_by_drop_rate)
    assert summary["drop_rates"] == [0.0, 0.5, 1.0]

    f1_stats = summary["metrics"]["macro_f1"]
    assert f1_stats["baseline"] == pytest.approx(0.80)
    assert f1_stats["worst_drop"] == pytest.approx(0.40)
    assert f1_stats["degradation_delta"] == pytest.approx(0.40)
    assert f1_stats["raw_auc"] == pytest.approx(0.65)
    assert f1_stats["normalized_retention_auc"] == pytest.approx(0.8125)

    acc_stats = summary["metrics"]["accuracy"]
    assert acc_stats["degradation_delta"] == pytest.approx(0.20)
    assert acc_stats["raw_auc"] == pytest.approx(0.70)
    assert acc_stats["normalized_retention_auc"] == pytest.approx(0.875)

    # Non-unit drop rate span [0.0, 0.5] with flat retention -> normalized retention AUC == 1.0
    flat = compute_missing_modality_summary({0.0: {"macro_f1": 0.80}, 0.5: {"macro_f1": 0.80}})
    assert flat["metrics"]["macro_f1"]["degradation_delta"] == pytest.approx(0.0)
    assert flat["metrics"]["macro_f1"]["raw_auc"] == pytest.approx(0.80)
    assert flat["metrics"]["macro_f1"]["normalized_retention_auc"] == pytest.approx(1.0)


def test_classification_zero_support_class_and_string_labels():
    # 4 classes declared, classes 2 and 3 have zero support -> F1 = 0.0 each
    # Class 0: TP=1, FP=0, FN=0 -> 1.0; Class 1: TP=1, FP=0, FN=0 -> 1.0
    # Macro-F1 = (1.0 + 1.0 + 0.0 + 0.0) / 4 = 0.5
    res = compute_classification_metrics(
        [0, 1], [0, 1], class_names=["c0", "c1", "c2", "c3"]
    )
    assert res["accuracy"] == pytest.approx(1.0)
    assert res["per_class_f1"] == {"c0": 1.0, "c1": 1.0, "c2": 0.0, "c3": 0.0}
    assert res["macro_f1"] == pytest.approx(0.5)

    # String labels without class_names
    res_str = compute_classification_metrics(["a", "b"], ["a", "a"])
    assert res_str["accuracy"] == pytest.approx(0.5)
    assert res_str["per_class_f1"]["a"] == pytest.approx(2 / 3)
    assert res_str["per_class_f1"]["b"] == pytest.approx(0.0)
    assert res_str["macro_f1"] == pytest.approx(1 / 3)


def test_vqa_open_only_and_multiset_token_f1():
    # Repeated token "lung" should not be double-counted: common=1, prec=1/2, rec=1/1 -> F1=2/3
    res = compute_vqa_metrics(["lung lung"], ["lung"], ["OPEN"])
    assert math.isnan(res["closed_accuracy"])
    assert res["open_token_f1"] == pytest.approx(2 / 3)
    assert res["open_exact_match"] == pytest.approx(0.0)
    assert res["overall_score"] == pytest.approx(2 / 3)


def test_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError):
        compute_classification_metrics([0, 1], [0])
    with pytest.raises(ValueError):
        compute_checkup_level_metrics(["c1", "c1"], [0, 1], [0, 0])
    with pytest.raises(ValueError):
        compute_multilabel_metrics([[1, 0]], [[1, 0, 1]])
    with pytest.raises(ValueError):
        compute_ece([0.5], [1], n_bins=0)
    with pytest.raises(ValueError):
        compute_accuracy_rejection_curve([0.1, 0.2], [1, 0], rejection_rates=(1.0,))
    with pytest.raises(ValueError):
        compute_missing_modality_summary({})


def test_dempster_combine_simplex_under_extreme_conflict():
    # Dirichlet: 100% conflict between dogmatic opinions b1=[1,0,0], u1=0 and b2=[0,1,0], u2=0
    b1 = torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.2, 0.1]])
    u1 = torch.tensor([[0.0], [0.2]])
    b2 = torch.tensor([[0.0, 1.0, 0.0], [0.3, 0.4, 0.1]])
    u2 = torch.tensor([[0.0], [0.2]])

    b_f, u_f, conflict = dempster_combine_dirichlet(b1, u1, b2, u2)
    simplex_sum = b_f.sum(dim=-1, keepdim=True) + u_f
    assert torch.allclose(simplex_sum, torch.ones_like(simplex_sum), atol=1e-6)
    assert conflict[0, 0].item() == pytest.approx(1.0)
    assert torch.allclose(b_f[0], torch.zeros(3), atol=1e-6)
    assert u_f[0, 0].item() == pytest.approx(1.0)
    # Normal row matches (u1 * u2) / (1 - conflict)
    expected_u1 = (u1[1, 0] * u2[1, 0]) / (1.0 - conflict[1, 0])
    assert u_f[1, 0].item() == pytest.approx(expected_u1.item(), abs=1e-6)

    # Beta: 100% conflict (1, 0, 0) vs (0, 1, 0) plus a normal pair
    bp1 = torch.tensor([1.0, 0.6])
    bn1 = torch.tensor([0.0, 0.2])
    ub1 = torch.tensor([0.0, 0.2])
    bp2 = torch.tensor([0.0, 0.3])
    bn2 = torch.tensor([1.0, 0.4])
    ub2 = torch.tensor([0.0, 0.3])

    bp_f, bn_f, ub_f, c_b = dempster_combine_beta(bp1, bn1, ub1, bp2, bn2, ub2)
    beta_simplex = bp_f + bn_f + ub_f
    assert torch.allclose(beta_simplex, torch.ones_like(beta_simplex), atol=1e-6)
    assert c_b[0].item() == pytest.approx(1.0)
    assert bp_f[0].item() == pytest.approx(0.0)
    assert bn_f[0].item() == pytest.approx(0.0)
    assert ub_f[0].item() == pytest.approx(1.0)
    expected_ub1 = (ub1[1] * ub2[1]) / (1.0 - c_b[1])
    assert ub_f[1].item() == pytest.approx(expected_ub1.item(), abs=1e-6)


def test_averaging_combine_dirichlet_idempotence_commutativity_and_dogmatic():
    # Non-dogmatic and dogmatic batch
    b1 = torch.tensor([[0.5, 0.2, 0.1], [1.0, 0.0, 0.0]])
    u1 = torch.tensor([[0.2], [0.0]])
    b2 = torch.tensor([[0.2, 0.3, 0.1], [0.0, 1.0, 0.0]])
    u2 = torch.tensor([[0.4], [0.0]])

    # Idempotence: fuse(w, w) == w
    b_idem, u_idem = averaging_combine_dirichlet(b1, u1, b1, u1)
    assert torch.allclose(b_idem, b1, atol=1e-6)
    assert torch.allclose(u_idem, u1, atol=1e-6)

    # Commutativity: fuse(w1, w2) == fuse(w2, w1)
    b_12, u_12 = averaging_combine_dirichlet(b1, u1, b2, u2)
    b_21, u_21 = averaging_combine_dirichlet(b2, u2, b1, u1)
    assert torch.allclose(b_12, b_21, atol=1e-6)
    assert torch.allclose(u_12, u_21, atol=1e-6)

    # Exact simplex: sum(b) + u == 1.0
    simplex = b_12.sum(dim=-1, keepdim=True) + u_12
    assert torch.allclose(simplex, torch.ones_like(simplex), atol=1e-6)

    # Dogmatic limit u1 = u2 = 0 -> simple average of beliefs, u = 0
    assert torch.allclose(b_12[1], torch.tensor([0.5, 0.5, 0.0]), atol=1e-6)
    assert u_12[1, 0].item() == pytest.approx(0.0)

    # 1D uncertainty tensor (ndim == b.ndim - 1) broadcasting
    b_1d, u_1d = averaging_combine_dirichlet(b1, u1.squeeze(-1), b2, u2.squeeze(-1))
    assert torch.allclose(b_1d, b_12, atol=1e-6)
    assert torch.allclose(u_1d, u_12, atol=1e-6)


def test_averaging_combine_beta_idempotence_commutativity_and_dogmatic():
    bp1 = torch.tensor([0.6, 1.0])
    bn1 = torch.tensor([0.2, 0.0])
    u1 = torch.tensor([0.2, 0.0])
    bp2 = torch.tensor([0.2, 0.0])
    bn2 = torch.tensor([0.3, 1.0])
    u2 = torch.tensor([0.5, 0.0])

    # Idempotence
    bp_i, bn_i, u_i = averaging_combine_beta(bp1, bn1, u1, bp1, bn1, u1)
    assert torch.allclose(bp_i, bp1, atol=1e-6)
    assert torch.allclose(bn_i, bn1, atol=1e-6)
    assert torch.allclose(u_i, u1, atol=1e-6)

    # Commutativity
    bp_12, bn_12, u_12 = averaging_combine_beta(bp1, bn1, u1, bp2, bn2, u2)
    bp_21, bn_21, u_21 = averaging_combine_beta(bp2, bn2, u2, bp1, bn1, u1)
    assert torch.allclose(bp_12, bp_21, atol=1e-6)
    assert torch.allclose(bn_12, bn_21, atol=1e-6)
    assert torch.allclose(u_12, u_21, atol=1e-6)

    # Exact simplex
    simplex = bp_12 + bn_12 + u_12
    assert torch.allclose(simplex, torch.ones_like(simplex), atol=1e-6)

    # Dogmatic limit u1 = u2 = 0
    assert bp_12[1].item() == pytest.approx(0.5)
    assert bn_12[1].item() == pytest.approx(0.5)
    assert u_12[1].item() == pytest.approx(0.0)


def test_extract_trustworthy_signals_conflict_aware():
    # Conflict present and confidence omitted -> conf = (1 - u) * (1 - c)
    records_with_conflict = [
        {"uncertainty": 0.2, "conflict": 0.5},
        {"uncertainty": 0.1, "conflict": 0.0},
        {"uncertainty": 0.25, "conflict": 1.0},
    ]
    unc, conf = _extract_trustworthy_signals(records_with_conflict)
    assert unc == [0.2, 0.1, 0.25]
    assert conf == pytest.approx([0.4, 0.9, 0.0])

    # Conflict missing on at least one record -> fallback to 1 - u
    records_partial_conflict = [
        {"uncertainty": 0.2, "conflict": 0.5},
        {"uncertainty": 0.1, "conflict": None},
    ]
    unc_fb, conf_fb = _extract_trustworthy_signals(records_partial_conflict)
    assert unc_fb == [0.2, 0.1]
    assert conf_fb == pytest.approx([0.8, 0.9])

    # Explicit confidence present -> preserved directly
    records_explicit = [
        {"uncertainty": 0.6, "confidence": 0.4, "conflict": 0.5},
    ]
    unc_ex, conf_ex = _extract_trustworthy_signals(records_explicit)
    assert unc_ex == [0.6]
    assert conf_ex == [0.4]


def test_compute_bootstrap_ci_standard_and_cluster_grouped():
    values = [0.6, 0.7, 0.8, 0.9, 1.0, 0.4, 0.5, 0.8]
    res_a = compute_bootstrap_ci(values, n_bootstrap=500, confidence_level=0.95, seed=123)
    res_b = compute_bootstrap_ci(values, n_bootstrap=500, confidence_level=0.95, seed=123)

    assert res_a == res_b
    assert res_a["mean"] == pytest.approx(sum(values) / len(values))
    assert res_a["ci_low"] <= res_a["mean"] <= res_a["ci_high"]
    assert res_a["std"] > 0.0
    assert res_a["confidence_level"] == pytest.approx(0.95)
    assert res_a["n_bootstrap"] == 500

    # Cluster bootstrap grouped by checkup_id
    checkup_ids = ["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4"]
    cluster_a = compute_bootstrap_ci(
        values, n_bootstrap=500, confidence_level=0.95, seed=123, group_ids=checkup_ids
    )
    cluster_b = compute_bootstrap_ci(
        values, n_bootstrap=500, confidence_level=0.95, seed=123, group_ids=checkup_ids
    )
    assert cluster_a == cluster_b
    assert cluster_a["mean"] == pytest.approx(sum(values) / len(values))
    assert cluster_a["ci_low"] <= cluster_a["mean"] <= cluster_a["ci_high"]
    assert cluster_a["std"] > 0.0

    # Validation checks
    with pytest.raises(ValueError):
        compute_bootstrap_ci([])
    with pytest.raises(ValueError):
        compute_bootstrap_ci([0.5, 0.6], n_bootstrap=0)
    with pytest.raises(ValueError):
        compute_bootstrap_ci([0.5, 0.6], confidence_level=1.0)
    with pytest.raises(ValueError):
        compute_bootstrap_ci([0.5, 0.6], group_ids=["c1"])


def test_compute_mcnemar_test_identical_and_strongly_differing():
    # Identical models -> p_value == 1.0, chi2 == 0.0
    same = compute_mcnemar_test([1, 0, 1, 1, 0], [1, 0, 1, 1, 0])
    assert same["n_a_only"] == 0
    assert same["n_b_only"] == 0
    assert same["chi2"] == pytest.approx(0.0)
    assert same["p_value"] == pytest.approx(1.0)

    # Strongly differing models: n_10 = 15, n_01 = 1 -> chi2 = (14 - 1)^2 / 16 = 10.5625 > 3.84
    correct_a = [True] * 15 + [False] * 1 + [True] * 4
    correct_b = [False] * 15 + [True] * 1 + [True] * 4
    diff = compute_mcnemar_test(correct_a, correct_b)
    assert diff["n_a_only"] == 15
    assert diff["n_b_only"] == 1
    assert diff["chi2"] == pytest.approx(169 / 16)
    assert diff["chi2"] > 3.84
    assert diff["p_value"] < 0.05

    # Validation checks
    with pytest.raises(ValueError):
        compute_mcnemar_test([], [])
    with pytest.raises(ValueError):
        compute_mcnemar_test([1, 0], [1])


def test_run_missing_modality_stress_test_tracks_mean_uncertainty_and_conflict():
    def _predict_for_drop_rate(drop_rate: float):
        # Simulate accuracy dropping and uncertainty/conflict rising monotonically with drop_rate
        base_unc = 0.1 + 0.5 * drop_rate
        base_conf = 0.05 + 0.2 * drop_rate
        return [
            {
                "y_true": 0,
                "y_pred": 0,
                "uncertainty": base_unc,
                "conflict": base_conf,
            },
            {
                "y_true": 1,
                "y_pred": 1 if drop_rate < 0.5 else 0,
                "uncertainty": base_unc + 0.1,
                "conflict": base_conf + 0.05,
            },
        ]

    report = run_missing_modality_stress_test(
        _predict_for_drop_rate,
        task="dental_6class",
        drop_rates=(0.0, 0.5, 1.0),
    )

    summary_metrics = report["summary"]["metrics"]
    assert "mean_uncertainty" in summary_metrics
    assert "mean_conflict" in summary_metrics

    unc_stats = summary_metrics["mean_uncertainty"]
    assert unc_stats["baseline"] == pytest.approx(0.15)
    assert unc_stats["worst_drop"] == pytest.approx(0.65)
    assert unc_stats["worst_drop"] > unc_stats["baseline"]

    conf_stats = summary_metrics["mean_conflict"]
    assert conf_stats["baseline"] == pytest.approx(0.075)
    assert conf_stats["worst_drop"] == pytest.approx(0.275)
