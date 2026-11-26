"""Evidential Subjective Logic operations (Dirichlet & Beta) in float32.

Implements Dempster-Shafer Theory (DST) combination rules, vacuous opinions,
sequence folding with missing-modality masks, and Type-II ML evidential losses.
All computations run in float32 internally for numerical stability.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
from torch import Tensor


def evidence_to_dirichlet_opinion(evidence: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Convert non-negative evidence [..., K] into a Dirichlet opinion (belief, uncertainty, alpha).

    Computes internally in float32:
        alpha = evidence + 1
        S = sum(alpha)
        belief = evidence / S
        uncertainty = K / S  (in (0, 1])
    """
    e = evidence.float().clamp(min=0.0)
    num_classes = e.shape[-1]
    alpha = e + 1.0
    strength = alpha.sum(dim=-1, keepdim=True)
    belief = e / strength
    uncertainty = float(num_classes) / strength
    return belief, uncertainty, alpha


def vacuous_dirichlet_opinion(
    shape: Sequence[int],
    num_classes: int,
    device: Optional[Union[torch.device, str]] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[Tensor, Tensor]:
    """Create a vacuous Dirichlet opinion with belief = 0 and uncertainty = 1."""
    # Always compute in float32 for evidential math stability
    _ = dtype
    belief = torch.zeros((*shape, num_classes), device=device, dtype=torch.float32)
    uncertainty = torch.ones((*shape, 1), device=device, dtype=torch.float32)
    return belief, uncertainty


def dempster_combine_dirichlet(
    b1: Tensor,
    u1: Tensor,
    b2: Tensor,
    u2: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Exact Dempster's combination rule for two Dirichlet opinions.

    Args:
        b1, b2: Belief mass tensors [..., K].
        u1, u2: Uncertainty mass tensors [..., 1] (or [...]).

    Returns:
        (b_fused, u_fused, conflict) in float32, with safe clamping 1 - conflict >= 1e-6.
    """
    b1_f = b1.float()
    b2_f = b2.float()
    u1_f = u1.float()
    u2_f = u2.float()

    if u1_f.ndim == b1_f.ndim - 1:
        u1_f = u1_f.unsqueeze(-1)
    if u2_f.ndim == b2_f.ndim - 1:
        u2_f = u2_f.unsqueeze(-1)

    # Conflict C = sum_{i != j} b1_i * b2_j = (sum b1)(sum b2) - sum(b1 * b2)
    sum_b1 = b1_f.sum(dim=-1, keepdim=True)
    sum_b2 = b2_f.sum(dim=-1, keepdim=True)
    agree = (b1_f * b2_f).sum(dim=-1, keepdim=True)
    conflict = (sum_b1 * sum_b2 - agree).clamp(min=0.0, max=1.0)

    denom = (1.0 - conflict).clamp(min=1e-6)
    b_fused = (b1_f * b2_f + b1_f * u2_f + b2_f * u1_f) / denom
    u_fused = (1.0 - b_fused.sum(dim=-1, keepdim=True)).clamp(min=0.0, max=1.0)

    return b_fused, u_fused, conflict


def averaging_combine_dirichlet(
    b1: Tensor,
    u1: Tensor,
    b2: Tensor,
    u2: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Jøsang (2016) Averaging Belief Fusion for dependent Dirichlet opinions.

    Idempotent and free of evidence double-counting. Preserves the exact
    Dirichlet simplex (sum(b) + u == 1) including the dogmatic limit u1 = u2 = 0.

    Args:
        b1, b2: Belief mass tensors [..., K].
        u1, u2: Uncertainty mass tensors [..., 1] (or [...]).

    Returns:
        (b_fused, u_fused) in float32.
    """
    b1_f = b1.float()
    b2_f = b2.float()
    u1_f = u1.float()
    u2_f = u2.float()

    if u1_f.ndim == b1_f.ndim - 1:
        u1_f = u1_f.unsqueeze(-1)
    if u2_f.ndim == b2_f.ndim - 1:
        u2_f = u2_f.unsqueeze(-1)

    u_sum = u1_f + u2_f
    non_dogmatic = u_sum > 1e-6
    u_sum_safe = u_sum.clamp(min=1e-6)

    b_non_dogmatic = (b1_f * u2_f + b2_f * u1_f) / u_sum_safe
    u_non_dogmatic = (2.0 * u1_f * u2_f) / u_sum_safe

    b_f = torch.where(non_dogmatic, b_non_dogmatic, 0.5 * (b1_f + b2_f))
    u_f = torch.where(non_dogmatic, u_non_dogmatic, torch.zeros_like(u1_f))

    return b_f, u_f


def dempster_combine_sequence(
    beliefs: Tensor,
    uncertainties: Tensor,
    mask: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Fold Dempster's combination rule over a variable-length sequence [B, N, K].

    Masked (invalid/missing) entries act as vacuous opinions (b=0, u=1).

    Args:
        beliefs: [B, N, K]
        uncertainties: [B, N, 1] or [B, N]
        mask: [B, N] boolean or 0/1 tensor (True/1 = valid).

    Returns:
        (b_fused [B, K], u_fused [B, 1], mean_conflict [B, 1]) in float32.
    """
    b_seq = beliefs.float()
    u_seq = uncertainties.float()
    if u_seq.ndim == 2:
        u_seq = u_seq.unsqueeze(-1)
    valid = mask.to(dtype=torch.bool, device=b_seq.device)

    batch_size, seq_len, num_classes = b_seq.shape
    b_acc, u_acc = vacuous_dirichlet_opinion(
        (batch_size,), num_classes=num_classes, device=b_seq.device
    )
    conflict_sum = torch.zeros((batch_size, 1), device=b_seq.device, dtype=torch.float32)

    for i in range(seq_len):
        m_i = valid[:, i].unsqueeze(-1)  # [B, 1]
        # Invalid items become vacuous opinions (b=0, u=1)
        b_i = torch.where(m_i, b_seq[:, i, :], torch.zeros_like(b_acc))
        u_i = torch.where(m_i, u_seq[:, i, :], torch.ones_like(u_acc))
        b_acc, u_acc, c_i = dempster_combine_dirichlet(b_acc, u_acc, b_i, u_i)
        conflict_sum = conflict_sum + c_i

    valid_counts = valid.sum(dim=1, keepdim=True).float()
    # Number of pairwise fusions with non-vacuous accumulator is max(valid_counts - 1, 1)
    fusion_steps = (valid_counts - 1.0).clamp(min=1.0)
    mean_conflict = conflict_sum / fusion_steps
    return b_acc, u_acc, mean_conflict


def dirichlet_evidential_loss(
    alpha: Tensor,
    target_one_hot: Tensor,
    kl_weight: float = 0.1,
) -> Tensor:
    """Type-II ML (Digamma) risk + annealed KL divergence against uniform Dirichlet.

    Args:
        alpha: Dirichlet concentration parameters [..., K] (>= 1).
        target_one_hot: One-hot targets [..., K].
        kl_weight: Annealing coefficient for misleading-evidence KL penalty.

    Returns:
        Scalar float32 loss tensor.
    """
    alpha_f = alpha.float().clamp(min=1.0)
    y = target_one_hot.float()
    num_classes = alpha_f.shape[-1]

    strength = alpha_f.sum(dim=-1, keepdim=True)
    # Type-II ML Digamma risk: sum_k y_k * (digamma(S) - digamma(alpha_k))
    nll_risk = (y * (torch.digamma(strength) - torch.digamma(alpha_f))).sum(dim=-1)

    # Remove evidence for true class before computing KL against uniform Dir(1)
    alpha_tilde = y + (1.0 - y) * alpha_f
    s_tilde = alpha_tilde.sum(dim=-1, keepdim=True)

    log_gamma_k = torch.lgamma(
        torch.tensor(float(num_classes), device=alpha_f.device, dtype=torch.float32)
    )
    kl = (
        torch.lgamma(s_tilde).squeeze(-1)
        - log_gamma_k
        - torch.lgamma(alpha_tilde).sum(dim=-1)
        + ((alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(s_tilde))).sum(dim=-1)
    )

    return (nll_risk + float(kl_weight) * kl).mean()


# ---------------------------------------------------------------------------
# Beta Subjective Logic (for Multi-Label 121-class Dental)
# ---------------------------------------------------------------------------


def evidence_to_beta_opinion(
    pos_evidence: Tensor,
    neg_evidence: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Convert non-negative positive and negative evidence into a Beta opinion.

    Computes internally in float32:
        alpha = pos_e + 1, beta = neg_e + 1
        S = alpha + beta
        b_pos = pos_e / S, b_neg = neg_e / S, u = 2 / S
    """
    pos_e = pos_evidence.float().clamp(min=0.0)
    neg_e = neg_evidence.float().clamp(min=0.0)
    alpha = pos_e + 1.0
    beta = neg_e + 1.0
    strength = alpha + beta
    b_pos = pos_e / strength
    b_neg = neg_e / strength
    u = 2.0 / strength
    return b_pos, b_neg, u, alpha, beta


def dempster_combine_beta(
    b_pos1: Tensor,
    b_neg1: Tensor,
    u1: Tensor,
    b_pos2: Tensor,
    b_neg2: Tensor,
    u2: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact Dempster's combination rule for independent per-class Beta opinions.

    Returns:
        (b_pos_fused, b_neg_fused, u_fused, conflict) in float32.
    """
    bp1, bn1, u1_f = b_pos1.float(), b_neg1.float(), u1.float()
    bp2, bn2, u2_f = b_pos2.float(), b_neg2.float(), u2.float()

    conflict = (bp1 * bn2 + bn1 * bp2).clamp(min=0.0, max=1.0)
    denom = (1.0 - conflict).clamp(min=1e-6)

    b_pos_f = (bp1 * bp2 + bp1 * u2_f + bp2 * u1_f) / denom
    b_neg_f = (bn1 * bn2 + bn1 * u2_f + bn2 * u1_f) / denom
    u_f = (1.0 - b_pos_f - b_neg_f).clamp(min=0.0, max=1.0)

    return b_pos_f, b_neg_f, u_f, conflict


def averaging_combine_beta(
    b_pos1: Tensor,
    b_neg1: Tensor,
    u1: Tensor,
    b_pos2: Tensor,
    b_neg2: Tensor,
    u2: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Jøsang (2016) Averaging Belief Fusion for dependent per-class Beta opinions.

    Idempotent and free of evidence double-counting. Preserves the exact
    Beta simplex (b_pos + b_neg + u == 1) including the dogmatic limit u1 = u2 = 0.

    Returns:
        (b_pos_fused, b_neg_fused, u_fused) in float32.
    """
    bp1, bn1, u1_f = b_pos1.float(), b_neg1.float(), u1.float()
    bp2, bn2, u2_f = b_pos2.float(), b_neg2.float(), u2.float()

    u_sum = u1_f + u2_f
    non_dogmatic = u_sum > 1e-6
    u_sum_safe = u_sum.clamp(min=1e-6)

    bp_non_dogmatic = (bp1 * u2_f + bp2 * u1_f) / u_sum_safe
    bn_non_dogmatic = (bn1 * u2_f + bn2 * u1_f) / u_sum_safe
    u_non_dogmatic = (2.0 * u1_f * u2_f) / u_sum_safe

    bp_f = torch.where(non_dogmatic, bp_non_dogmatic, 0.5 * (bp1 + bp2))
    bn_f = torch.where(non_dogmatic, bn_non_dogmatic, 0.5 * (bn1 + bn2))
    u_f = torch.where(non_dogmatic, u_non_dogmatic, torch.zeros_like(u1_f))

    return bp_f, bn_f, u_f


def dempster_combine_beta_sequence(
    b_pos: Tensor,
    b_neg: Tensor,
    u: Tensor,
    mask: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Fold Beta Dempster's combination rule over a variable-length sequence [B, N, C].

    Invalid/missing items (mask == 0) act as vacuous Beta opinions (b_pos=0, b_neg=0, u=1).

    Returns:
        (b_pos_fused [B, C], b_neg_fused [B, C], u_fused [B, C], mean_conflict [B, C]) in float32.
    """
    bp_seq = b_pos.float()
    bn_seq = b_neg.float()
    u_seq = u.float()
    valid = mask.to(dtype=torch.bool, device=bp_seq.device)

    batch_size, seq_len, num_classes = bp_seq.shape
    bp_acc = torch.zeros((batch_size, num_classes), device=bp_seq.device, dtype=torch.float32)
    bn_acc = torch.zeros((batch_size, num_classes), device=bp_seq.device, dtype=torch.float32)
    u_acc = torch.ones((batch_size, num_classes), device=bp_seq.device, dtype=torch.float32)
    conflict_sum = torch.zeros((batch_size, num_classes), device=bp_seq.device, dtype=torch.float32)

    for i in range(seq_len):
        m_i = valid[:, i].unsqueeze(-1)  # [B, 1]
        bp_i = torch.where(m_i, bp_seq[:, i, :], torch.zeros_like(bp_acc))
        bn_i = torch.where(m_i, bn_seq[:, i, :], torch.zeros_like(bn_acc))
        u_i = torch.where(m_i, u_seq[:, i, :], torch.ones_like(u_acc))
        bp_acc, bn_acc, u_acc, c_i = dempster_combine_beta(
            bp_acc, bn_acc, u_acc, bp_i, bn_i, u_i
        )
        conflict_sum = conflict_sum + c_i

    valid_counts = valid.sum(dim=1, keepdim=True).float()
    fusion_steps = (valid_counts - 1.0).clamp(min=1.0)
    mean_conflict = conflict_sum / fusion_steps
    return bp_acc, bn_acc, u_acc, mean_conflict


def beta_evidential_loss(
    alpha: Tensor,
    beta: Tensor,
    multi_hot_targets: Tensor,
    kl_weight: float = 0.1,
    pos_weight: Optional[Union[float, Tensor]] = None,
) -> Tensor:
    """Asymmetric / balanced multi-label Beta evidential loss (Digamma risk + KL).

    Args:
        alpha: Beta positive concentration [..., C] (>= 1).
        beta: Beta negative concentration [..., C] (>= 1).
        multi_hot_targets: Binary multi-hot labels [..., C] in {0, 1}.
        kl_weight: Weight on KL divergence against uniform Beta(1, 1) for misleading evidence.
        pos_weight: Optional positive-class weight (float or broadcastable Tensor [C]).

    Returns:
        Scalar float32 loss tensor.
    """
    alpha_f = alpha.float().clamp(min=1.0)
    beta_f = beta.float().clamp(min=1.0)
    y = multi_hot_targets.float()

    strength = alpha_f + beta_f
    pos_term = y * (torch.digamma(strength) - torch.digamma(alpha_f))
    if pos_weight is not None:
        pw = (
            pos_weight.float().to(device=alpha_f.device)
            if isinstance(pos_weight, Tensor)
            else float(pos_weight)
        )
        pos_term = pos_term * pw
    neg_term = (1.0 - y) * (torch.digamma(strength) - torch.digamma(beta_f))
    risk = pos_term + neg_term

    # Remove evidence supporting the true label before penalizing via KL(Beta || Beta(1, 1))
    alpha_tilde = y + (1.0 - y) * alpha_f
    beta_tilde = (1.0 - y) + y * beta_f
    s_tilde = alpha_tilde + beta_tilde

    kl = (
        torch.lgamma(s_tilde)
        - torch.lgamma(alpha_tilde)
        - torch.lgamma(beta_tilde)
        + (alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(s_tilde))
        + (beta_tilde - 1.0) * (torch.digamma(beta_tilde) - torch.digamma(s_tilde))
    )

    return (risk + float(kl_weight) * kl).mean()
