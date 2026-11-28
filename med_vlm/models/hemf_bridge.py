"""HEMF Bridge: TargetMatchedRMSNorm & Hierarchical Evidential Multi-Branch Fusion.

Implements:
- TargetMatchedRMSNorm: hybrid frozen target RMS/mean + bounded learnable scale/shift.
- HEMFBridge: Level 1 intra-image dual-branch evidential fusion, Level 2 cross-image
  DST with missing-modality vacuous handling, and Evidential Dynamic Token Budgeting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from med_vlm.models.evidential_ops import (
    averaging_combine_beta,
    averaging_combine_dirichlet,
    beta_evidential_loss,
    dempster_combine_beta,
    dempster_combine_beta_sequence,
    dempster_combine_dirichlet,
    dempster_combine_sequence,
    dirichlet_evidential_loss,
    evidence_to_beta_opinion,
    evidence_to_dirichlet_opinion,
)


class TargetMatchedRMSNorm(nn.Module):
    """Hybrid RMSNorm matching target LLM embedding statistics with bounded scale/shift.

    Frozen buffers `target_rms` and `target_mean` are computed per channel from
    `embed_weight`. Learnable parameters `beta` and `delta` (initialized to 0)
    modulate scale within `[exp(-max_log_scale), exp(max_log_scale)] * target_rms`
    (default `[0.5x, 2.0x]`) and shift within `[-1, 1] * target_mean`.
    """

    def __init__(
        self,
        embed_weight: Tensor,
        max_log_scale: float = math.log(2.0),
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if embed_weight.ndim != 2:
            raise ValueError(
                f"embed_weight must be 2D [vocab_size, dim], got shape {tuple(embed_weight.shape)}"
            )
        self.dim = embed_weight.shape[-1]
        self.max_log_scale = float(max_log_scale)
        self.eps = float(eps)

        w_f = embed_weight.detach().float()
        target_rms = torch.sqrt(w_f.pow(2).mean(dim=0) + self.eps)
        target_mean = w_f.mean(dim=0)
        global_embed_rms = torch.sqrt(w_f.pow(2).mean() + self.eps)

        self.register_buffer("target_rms", target_rms)
        self.register_buffer("target_mean", target_mean)
        self.register_buffer("global_embed_rms", global_embed_rms)

        self.beta = nn.Parameter(torch.zeros(self.dim, dtype=torch.float32))
        self.delta = nn.Parameter(torch.zeros(self.dim, dtype=torch.float32))

    def effective_scale(self) -> Tensor:
        """Return bounded per-channel scale: target_rms * exp(max_log_scale * tanh(beta))."""
        return self.target_rms * torch.exp(self.max_log_scale * torch.tanh(self.beta))

    def effective_shift(self) -> Tensor:
        """Return bounded per-channel shift: target_mean * tanh(delta)."""
        return self.target_mean * torch.tanh(self.delta)

    def forward(self, x: Tensor) -> Tensor:
        in_dtype = x.dtype
        x_f = x.float()
        rms = torch.sqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x_norm = x_f / rms
        out = x_norm * self.effective_scale() + self.effective_shift()
        return out.to(dtype=in_dtype)


@dataclass
class HEMFBridgeOutput:
    """Structured output returned by HEMFBridge.forward."""

    visual_tokens: Tensor  # [B, M_max, D_llm]
    visual_mask: Tensor  # [B, M_max] (bool)
    salience_maps: Tensor  # [B, N, P]
    u_patient: Tensor  # [B, C] (Beta) or [B, 1] (Dirichlet)
    u_rgb: Tensor  # [B, C] (Beta) or [B, 1] (Dirichlet)
    u_xray: Tensor  # [B, C] (Beta) or [B, 1] (Dirichlet)
    conflict: Tensor  # [B, 1]
    norm_ratio: Tensor  # scalar tensor
    task: str
    alpha_patient: Tensor
    beta_patient: Optional[Tensor] = None
    b_patient: Optional[Tensor] = None
    u_patient_scalar: Optional[Tensor] = None
    alpha_rgb: Optional[Tensor] = None
    beta_rgb: Optional[Tensor] = None
    alpha_xray: Optional[Tensor] = None
    beta_xray: Optional[Tensor] = None
    has_rgb: Optional[Tensor] = None
    has_xray: Optional[Tensor] = None

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


class HEMFBridge(nn.Module):
    """Hierarchical Evidential Multi-Branch Fusion (HEMF) Bridge.

    Level 1: Intra-image dual-branch (Global + Local Lesion) evidential fusion.
    Level 2: Cross-image DST with missing-modality vacuous handling & Evidential
             Dynamic Token Budgeting (no Q-Former), projected via TargetMatchedRMSNorm.
    """

    def __init__(
        self,
        vision_dim: int,
        llm_dim: int,
        embed_weight: Tensor,
        num_classes: int = 121,
        num_concepts: int = 64,
        token_budget: int = 128,
        grid_size: int = 8,
        num_modalities: int = 3,
        local_pool_temp: float = 0.1,
        max_views: int = 32,
    ) -> None:
        super().__init__()
        self.vision_dim = vision_dim
        self.llm_dim = llm_dim
        self.num_classes = num_classes
        self.num_concepts = num_concepts
        self.token_budget = token_budget
        self.grid_size = grid_size
        self.num_modalities = num_modalities
        self.num_patches = grid_size * grid_size
        self.local_pool_temp = float(local_pool_temp)
        self.max_views = int(max_views)

        # Level 1 Evidential Heads — Beta (Multi-Label Dental)
        self.global_beta_head = nn.Sequential(
            nn.LayerNorm(vision_dim),
            nn.Linear(vision_dim, vision_dim),
            nn.GELU(),
            nn.Linear(vision_dim, 2 * num_classes),
        )
        self.local_beta_head = nn.Sequential(
            nn.LayerNorm(vision_dim),
            nn.Linear(vision_dim, vision_dim),
            nn.GELU(),
            nn.Linear(vision_dim, 2 * num_classes),
        )

        # Level 1 Evidential Heads — Dirichlet (Closed-Set / Concept-Prototype VQA)
        self.global_dir_head = nn.Sequential(
            nn.LayerNorm(vision_dim),
            nn.Linear(vision_dim, vision_dim),
            nn.GELU(),
            nn.Linear(vision_dim, num_concepts),
        )
        self.local_dir_head = nn.Sequential(
            nn.LayerNorm(vision_dim),
            nn.Linear(vision_dim, vision_dim),
            nn.GELU(),
            nn.Linear(vision_dim, num_concepts),
        )

        # Initialize evidence output biases to -3.0 so softplus(-3.0) ~= 0.048:
        # untrained branches start near vacuous uncertainty (u ~= 0.9) instead of fake evidence.
        for head in (
            self.global_beta_head,
            self.local_beta_head,
            self.global_dir_head,
            self.local_dir_head,
        ):
            nn.init.constant_(head[-1].bias, -3.0)

        # Optional question-conditioned salience projection
        self.question_proj = nn.Linear(llm_dim, vision_dim)

        # Modality, view, 2D spatial position, uncertainty, and semantic belief token encoders
        # Initialize additive metadata embeddings at std=0.02 (ViT/BERT standard) so they never
        # dilute unit-variance SVA spatial_tokens prior to TargetMatchedRMSNorm.
        self.modality_embed = nn.Embedding(num_modalities, vision_dim)
        self.view_pos_embed = nn.Embedding(self.max_views, vision_dim)
        nn.init.normal_(self.modality_embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.view_pos_embed.weight, mean=0.0, std=0.02)
        self.spatial_pos_embed = nn.Parameter(
            torch.randn(1, 1, self.num_patches, vision_dim) * 0.02
        )
        self.uncertainty_token_mlp = nn.Sequential(
            nn.Linear(4, vision_dim),
            nn.GELU(),
            nn.Linear(vision_dim, vision_dim),
        )
        self.belief_token_mlp_beta = nn.Sequential(
            nn.Linear(num_classes, vision_dim),
            nn.GELU(),
            nn.Linear(vision_dim, vision_dim),
        )
        self.belief_token_mlp_dir = nn.Sequential(
            nn.Linear(num_concepts, vision_dim),
            nn.GELU(),
            nn.Linear(vision_dim, vision_dim),
        )

        # Vision -> LLM projector + TargetMatchedRMSNorm
        self.projector = nn.Sequential(
            nn.Linear(vision_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )
        self.target_norm = TargetMatchedRMSNorm(embed_weight=embed_weight)
        self.max_evidence = 10.0
        self.max_evidence_beta = 10.0
        self.max_evidence_dir = max(10.0, 5.0 * float(num_concepts))

    def _bounded_evidence(self, raw: Tensor, max_val: Optional[float] = None) -> Tensor:
        """Smoothly cap evidence in (0, limit) to prevent over-confident u -> 0 collapse."""
        limit = self.max_evidence if max_val is None else float(max_val)
        e = F.softplus(raw)
        return limit * torch.tanh(e / limit)

    def _level1_and_level2_beta(
        self,
        global_tokens: Tensor,
        spatial_tokens: Tensor,
        valid_mask: Tensor,
        modality_ids: Tensor,
    ) -> Tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    ]:
        """Run Level 1 & Level 2 Beta Subjective Logic fusion."""
        # Branch 1: Global opinion (smoothly bounded evidence prevents u -> 0 collapse on trivial negatives)
        glob_raw = self._bounded_evidence(
            self.global_beta_head(global_tokens), max_val=self.max_evidence_beta
        )
        pos_e_glob, neg_e_glob = glob_raw.chunk(2, dim=-1)
        bp_glob, bn_glob, u_glob, _, _ = evidence_to_beta_opinion(pos_e_glob, neg_e_glob)

        # Branch 2: Local lesion patch opinion -> Class-Disentangled Evidential MIL Pooling
        loc_raw = self._bounded_evidence(
            self.local_beta_head(spatial_tokens), max_val=self.max_evidence_beta
        )
        pos_e_p, neg_e_p = loc_raw.chunk(2, dim=-1)
        bp_p, bn_p, u_p, _, _ = evidence_to_beta_opinion(pos_e_p, neg_e_p)  # [B, N, P, C]

        salience_maps = bp_p.max(dim=-1).values  # [B, N, P] in [0, 1)

        temp = max(self.local_pool_temp, 1e-4)
        class_patch_weights = F.softmax(bp_p / temp, dim=2)  # [B, N, P, C]
        pos_e_loc = (class_patch_weights * pos_e_p).sum(dim=2)  # [B, N, C]
        neg_e_loc = (class_patch_weights * neg_e_p).sum(dim=2)  # [B, N, C]
        bp_loc, bn_loc, u_loc, _, _ = evidence_to_beta_opinion(pos_e_loc, neg_e_loc)

        # Level 1 Jøsang Averaging Fusion (correlated Global + Local from same image) -> View opinion
        bp_view, bn_view, u_view = averaging_combine_beta(
            bp_glob, bn_glob, u_glob, bp_loc, bn_loc, u_loc
        )
        u_view_scalar = u_view.mean(dim=-1)  # [B, N]

        # Level 2: Intra-modality Averaging Belief Fusion (correlated views within same modality)
        # followed by Cross-modality Dempster's Combination Rule (independent modalities).
        rgb_mask = valid_mask & (modality_ids == 0)
        xray_mask = valid_mask & (modality_ids == 1)
        other_mask = valid_mask & (modality_ids >= 2)
        has_rgb = rgb_mask.any(dim=1)  # [B]
        has_xray = xray_mask.any(dim=1)  # [B]

        def _avg_beta_modality(mask: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
            # mask: [B, N] -> returns vacuous (0, 0, 1) when modality has 0 valid views
            m = mask.to(dtype=bp_view.dtype).unsqueeze(-1)  # [B, N, 1]
            count = m.sum(dim=1)  # [B, 1]
            has_any = count > 0
            denom = count.clamp(min=1.0)
            bp_m = (bp_view * m).sum(dim=1) / denom
            bn_m = (bn_view * m).sum(dim=1) / denom
            u_m = (u_view * m).sum(dim=1) / denom
            bp_m = torch.where(has_any, bp_m, torch.zeros_like(bp_m))
            bn_m = torch.where(has_any, bn_m, torch.zeros_like(bn_m))
            u_m = torch.where(has_any, u_m, torch.ones_like(u_m))
            return bp_m, bn_m, u_m

        bp_rgb, bn_rgb, u_rgb = _avg_beta_modality(rgb_mask)
        bp_xray, bn_xray, u_xray = _avg_beta_modality(xray_mask)
        bp_other, bn_other, u_other = _avg_beta_modality(other_mask)

        # Recover per-modality Beta(alpha, beta) parameters for auxiliary modality deep supervision
        strength_rgb = 2.0 / u_rgb.clamp(min=1e-6)
        alpha_rgb = bp_rgb * strength_rgb + 1.0
        beta_rgb = bn_rgb * strength_rgb + 1.0

        strength_xray = 2.0 / u_xray.clamp(min=1e-6)
        alpha_xray = bp_xray * strength_xray + 1.0
        beta_xray = bn_xray * strength_xray + 1.0

        bp_rx, bn_rx, u_rx, c_cross = dempster_combine_beta(
            bp_rgb, bn_rgb, u_rgb, bp_xray, bn_xray, u_xray
        )
        bp_pat, bn_pat, u_pat, c_other = dempster_combine_beta(
            bp_rx, bn_rx, u_rx, bp_other, bn_other, u_other
        )

        # Recover fused Beta(alpha, beta) parameters for evidential loss
        strength = 2.0 / u_pat.clamp(min=1e-6)
        alpha_pat = bp_pat * strength + 1.0
        beta_pat = bn_pat * strength + 1.0

        conflict = (
            c_cross.mean(dim=-1, keepdim=True) + c_other.mean(dim=-1, keepdim=True)
        ).clamp(min=0.0, max=1.0)
        return (
            salience_maps,
            u_view_scalar,
            u_pat,
            u_rgb,
            u_xray,
            u_other,
            conflict,
            alpha_pat,
            beta_pat,
            bp_pat,
            alpha_rgb,
            beta_rgb,
            alpha_xray,
            beta_xray,
            has_rgb,
            has_xray,
        )

    def _level1_and_level2_dirichlet(
        self,
        global_tokens: Tensor,
        spatial_tokens: Tensor,
        valid_mask: Tensor,
        modality_ids: Tensor,
    ) -> Tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Optional[Tensor],
        Tensor,
        Tensor,
        Optional[Tensor],
        Tensor,
        Optional[Tensor],
        Tensor,
        Tensor,
    ]:
        """Run Level 1 & Level 2 Dirichlet Subjective Logic fusion."""
        # Branch 1: Global opinion
        e_glob = self._bounded_evidence(
            self.global_dir_head(global_tokens), max_val=self.max_evidence_dir
        )
        b_glob, u_glob, _ = evidence_to_dirichlet_opinion(e_glob)

        # Branch 2: Local lesion patch opinion -> Concept-Disentangled Evidential MIL Pooling
        e_loc_p = self._bounded_evidence(
            self.local_dir_head(spatial_tokens), max_val=self.max_evidence_dir
        )
        b_loc_p, u_p, _ = evidence_to_dirichlet_opinion(e_loc_p)  # [B, N, P, K], [B, N, P, 1]

        u_loc_p_scalar = u_p.squeeze(-1)  # [B, N, P]
        salience_maps = 1.0 - u_loc_p_scalar  # [B, N, P]

        temp = max(self.local_pool_temp, 1e-4)
        concept_patch_weights = F.softmax(b_loc_p / temp, dim=2)  # [B, N, P, K]
        e_loc = (concept_patch_weights * e_loc_p).sum(dim=2)  # [B, N, K]
        b_loc, u_loc, _ = evidence_to_dirichlet_opinion(e_loc)

        # Level 1 Jøsang Averaging Fusion (correlated Global + Local from same image) -> View opinion
        b_view, u_view = averaging_combine_dirichlet(b_glob, u_glob, b_loc, u_loc)
        u_view_scalar = u_view.squeeze(-1)  # [B, N]

        # Level 2: Intra-modality Averaging Belief Fusion + Cross-modality DST
        rgb_mask = valid_mask & (modality_ids == 0)
        xray_mask = valid_mask & (modality_ids == 1)
        other_mask = valid_mask & (modality_ids >= 2)
        has_rgb = rgb_mask.any(dim=1)  # [B]
        has_xray = xray_mask.any(dim=1)  # [B]

        def _avg_dir_modality(mask: Tensor) -> Tuple[Tensor, Tensor]:
            m = mask.to(dtype=b_view.dtype).unsqueeze(-1)  # [B, N, 1]
            count = m.sum(dim=1)  # [B, 1]
            has_any = count > 0
            denom = count.clamp(min=1.0)
            b_m = (b_view * m).sum(dim=1) / denom
            u_m = (u_view * m).sum(dim=1) / denom
            b_m = torch.where(has_any, b_m, torch.zeros_like(b_m))
            u_m = torch.where(has_any, u_m, torch.ones_like(u_m))
            return b_m, u_m

        b_rgb, u_rgb = _avg_dir_modality(rgb_mask)
        b_xray, u_xray = _avg_dir_modality(xray_mask)
        b_other, u_other = _avg_dir_modality(other_mask)

        # Recover per-modality Dirichlet alpha parameters for auxiliary modality deep supervision
        strength_rgb = float(self.num_concepts) / u_rgb.clamp(min=1e-6)
        alpha_rgb = b_rgb * strength_rgb + 1.0

        strength_xray = float(self.num_concepts) / u_xray.clamp(min=1e-6)
        alpha_xray = b_xray * strength_xray + 1.0

        b_rx, u_rx, c_cross = dempster_combine_dirichlet(b_rgb, u_rgb, b_xray, u_xray)
        b_pat, u_pat, c_other = dempster_combine_dirichlet(b_rx, u_rx, b_other, u_other)

        strength = float(self.num_concepts) / u_pat.clamp(min=1e-6)
        alpha_pat = b_pat * strength + 1.0
        conflict = (c_cross + c_other).clamp(min=0.0, max=1.0)

        return (
            salience_maps,
            u_view_scalar,
            u_pat,
            u_rgb,
            u_xray,
            u_other,
            conflict,
            alpha_pat,
            None,
            b_pat,
            alpha_rgb,
            None,
            alpha_xray,
            None,
            has_rgb,
            has_xray,
        )

    @staticmethod
    def _allocate_modality_quotas(
        capacities: list[int],
        u_scalars: list[float],
        target_k: int,
        min_info: float = 0.05,
    ) -> list[int]:
        """Water-filling token quota allocation proportional to modality informativeness (1 - u_m)."""
        num_m = len(capacities)
        quotas = [0] * num_m
        total_cap = sum(capacities)
        remaining = min(int(target_k), total_cap)
        if remaining <= 0:
            return quotas

        active = [m for m in range(num_m) if capacities[m] > 0]
        if len(active) == 1:
            quotas[active[0]] = remaining
            return quotas

        weights = [
            max(float(min_info), 1.0 - max(0.0, min(1.0, float(u_scalars[m]))))
            if capacities[m] > 0
            else 0.0
            for m in range(num_m)
        ]

        while remaining > 0 and active:
            w_sum = sum(weights[m] for m in active)
            if w_sum <= 0.0:
                w_sum = float(len(active))
                raw = {m: remaining / w_sum for m in active}
            else:
                raw = {m: remaining * (weights[m] / w_sum) for m in active}

            saturated = [m for m in active if int(math.floor(raw[m])) >= (capacities[m] - quotas[m])]
            if saturated:
                for m in saturated:
                    add = capacities[m] - quotas[m]
                    quotas[m] += add
                    remaining -= add
                    active.remove(m)
                continue

            for m in active:
                add = int(math.floor(raw[m]))
                quotas[m] += add
                remaining -= add

            if remaining > 0:
                order = sorted(
                    active,
                    key=lambda m: (raw[m] - math.floor(raw[m]), weights[m]),
                    reverse=True,
                )
                for m in order:
                    if remaining <= 0:
                        break
                    if quotas[m] < capacities[m]:
                        quotas[m] += 1
                        remaining -= 1
            break

        return quotas

    def _select_modality_proportional_indices(
        self,
        flat_scores: Tensor,
        patch_valid_mask: Tensor,
        flat_mod_ids: Tensor,
        u_mod_scalars: Tensor,
    ) -> Tensor:
        """Select Top-B patch indices per sample using Level-2 modality informativeness (1 - u_m)."""
        B_batch, total_spatial = flat_scores.shape
        budget = self.token_budget
        device = flat_scores.device
        selected_rows: list[Tensor] = []

        for b in range(B_batch):
            row_valid = patch_valid_mask[b]
            row_scores = flat_scores[b]
            row_mods = flat_mod_ids[b]

            mod_masks = [
                row_valid & (row_mods == 0),
                row_valid & (row_mods == 1),
                row_valid & (row_mods >= 2),
            ]
            capacities = [int(m.sum().item()) for m in mod_masks]
            active_count = sum(1 for c in capacities if c > 0)

            # Fast path when <= 1 modality is present: identical to masked global top-k
            if active_count <= 1:
                masked = row_scores.masked_fill(~row_valid, -1e9)
                _, idx = torch.topk(masked, k=budget, dim=0)
                idx_sorted, _ = idx.sort(dim=0)
                selected_rows.append(idx_sorted)
                continue

            u_vals = [float(u_mod_scalars[b, m].item()) for m in range(3)]
            quotas = self._allocate_modality_quotas(capacities, u_vals, budget)

            chosen_parts: list[Tensor] = []
            for m, k_m in enumerate(quotas):
                if k_m <= 0:
                    continue
                mod_indices = torch.nonzero(mod_masks[m], as_tuple=False).squeeze(-1)
                if k_m >= mod_indices.numel():
                    chosen_parts.append(mod_indices)
                else:
                    mod_scores = row_scores[mod_indices]
                    _, rel_top = torch.topk(mod_scores, k=k_m, dim=0)
                    chosen_parts.append(mod_indices[rel_top])

            chosen = (
                torch.cat(chosen_parts, dim=0)
                if chosen_parts
                else torch.empty((0,), dtype=torch.long, device=device)
            )
            if chosen.numel() < budget:
                need = budget - chosen.numel()
                avail_mask = torch.ones(total_spatial, dtype=torch.bool, device=device)
                if chosen.numel() > 0:
                    avail_mask[chosen] = False
                filler_scores = row_scores.masked_fill(~row_valid, -1e9).masked_fill(
                    ~avail_mask, -1e12
                )
                _, filler = torch.topk(filler_scores, k=need, dim=0)
                chosen = torch.cat([chosen, filler], dim=0)

            chosen_sorted, _ = chosen.sort(dim=0)
            selected_rows.append(chosen_sorted)

        return torch.stack(selected_rows, dim=0)

    def forward(
        self,
        global_tokens: Tensor,
        spatial_tokens: Tensor,
        image_mask: Optional[Tensor] = None,
        modality_ids: Optional[Tensor] = None,
        question_emb: Optional[Tensor] = None,
        task: str = "multilabel",
    ) -> HEMFBridgeOutput:
        """Fuse multi-view visual tokens via HEMF and project into LLM embedding space.

        Args:
            global_tokens: [B, N, D_vis]
            spatial_tokens: [B, N, P, D_vis]
            image_mask: [B, N] bool/0-1 mask (True = valid image). Defaults to all True.
            modality_ids: [B, N] long tensor (0 = RGB, 1 = X-ray, 2 = Other/CT/MRI). Defaults to all 0.
            question_emb: Optional [B, D_llm] or [B, D_vis] query embedding for salience modulation.
            task: "multilabel" (Beta, num_classes) or "dirichlet" (Dirichlet, num_concepts).

        Returns:
            HEMFBridgeOutput with visual_tokens, visual_mask, salience_maps,
            u_patient, u_rgb, u_xray, conflict, norm_ratio, and evidential parameters.
        """
        B, N, P, D = spatial_tokens.shape
        device = spatial_tokens.device

        if image_mask is None:
            valid_mask = torch.ones((B, N), dtype=torch.bool, device=device)
        else:
            valid_mask = image_mask.to(dtype=torch.bool, device=device)

        if modality_ids is None:
            modality_ids = torch.zeros((B, N), dtype=torch.long, device=device)
        else:
            modality_ids = modality_ids.to(dtype=torch.long, device=device)

        if task == "multilabel":
            (
                salience_maps,
                u_view_scalar,
                u_pat,
                u_rgb,
                u_xray,
                u_other,
                conflict,
                alpha_pat,
                beta_pat,
                b_pat,
                alpha_rgb,
                beta_rgb,
                alpha_xray,
                beta_xray,
                has_rgb,
                has_xray,
            ) = self._level1_and_level2_beta(
                global_tokens, spatial_tokens, valid_mask, modality_ids
            )
        elif task in ("dirichlet", "closed_vqa"):
            (
                salience_maps,
                u_view_scalar,
                u_pat,
                u_rgb,
                u_xray,
                u_other,
                conflict,
                alpha_pat,
                beta_pat,
                b_pat,
                alpha_rgb,
                beta_rgb,
                alpha_xray,
                beta_xray,
                has_rgb,
                has_xray,
            ) = self._level1_and_level2_dirichlet(
                global_tokens, spatial_tokens, valid_mask, modality_ids
            )
        else:
            raise ValueError(f"Unsupported task: {task}. Expected 'multilabel' or 'dirichlet'.")

        # Compute scalar modality & patient uncertainties early so Level-2 informs Token Budgeting
        if u_pat.shape[-1] > 1 and beta_pat is not None:
            prob_w = alpha_pat / (alpha_pat + beta_pat).clamp(min=1e-6)
            prob_w = prob_w / prob_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            u_pat_scalar = (prob_w * u_pat).sum(dim=-1, keepdim=True)
            u_rgb_scalar = (prob_w * u_rgb).sum(dim=-1, keepdim=True)
            u_xray_scalar = (prob_w * u_xray).sum(dim=-1, keepdim=True)
            u_other_scalar = (prob_w * u_other).sum(dim=-1, keepdim=True)
        else:
            u_pat_scalar = u_pat.mean(dim=-1, keepdim=True) if u_pat.shape[-1] > 1 else u_pat
            u_rgb_scalar = u_rgb.mean(dim=-1, keepdim=True) if u_rgb.shape[-1] > 1 else u_rgb
            u_xray_scalar = u_xray.mean(dim=-1, keepdim=True) if u_xray.shape[-1] > 1 else u_xray
            u_other_scalar = u_other.mean(dim=-1, keepdim=True) if u_other.shape[-1] > 1 else u_other
        u_mod_scalars = torch.cat([u_rgb_scalar, u_xray_scalar, u_other_scalar], dim=-1)

        # Evidential Dynamic Token Budgeting (NO Q-Former!)
        # score[i, p] = (1 - u_view[i]) * salience[i, p]
        token_scores = (1.0 - u_view_scalar.unsqueeze(-1)) * salience_maps  # [B, N, P]

        if question_emb is not None:
            if question_emb.shape[-1] == self.llm_dim:
                q_vis = self.question_proj(question_emb)
            else:
                q_vis = question_emb
            q_norm = F.normalize(q_vis.float(), dim=-1).view(B, 1, 1, D)
            s_norm = F.normalize(spatial_tokens.float(), dim=-1)
            cos_sim = (q_norm * s_norm).sum(dim=-1)  # [B, N, P]
            token_scores = token_scores * (0.5 + 0.5 * torch.sigmoid(cos_sim))

        # Add modality + view position embeddings to global tokens and modality + view + 2D pos embeddings to spatial tokens
        mod_emb = self.modality_embed(modality_ids)  # [B, N, D]
        view_ids = torch.arange(N, device=device).clamp(max=self.max_views - 1)
        view_emb = self.view_pos_embed(view_ids).unsqueeze(0)  # [1, N, D]
        global_with_mod = global_tokens + mod_emb + view_emb

        if P == self.num_patches:
            pos_emb = self.spatial_pos_embed
        else:
            src_side = int(math.isqrt(self.num_patches))
            dst_side = int(math.isqrt(P))
            if src_side * src_side == self.num_patches and dst_side * dst_side == P:
                grid_2d = (
                    self.spatial_pos_embed.view(1, src_side, src_side, D)
                    .permute(0, 3, 1, 2)
                    .float()
                )
                interp_2d = F.interpolate(
                    grid_2d,
                    size=(dst_side, dst_side),
                    mode="bicubic",
                    align_corners=False,
                )
                pos_emb = (
                    interp_2d.permute(0, 2, 3, 1)
                    .reshape(1, 1, P, D)
                    .to(dtype=self.spatial_pos_embed.dtype)
                )
            else:
                pos_emb = F.interpolate(
                    self.spatial_pos_embed.view(1, self.num_patches, D).transpose(1, 2),
                    size=P,
                    mode="linear",
                    align_corners=False,
                ).transpose(1, 2).unsqueeze(1)
        spatial_with_pos = (
            spatial_tokens + mod_emb.unsqueeze(2) + view_emb.unsqueeze(2) + pos_emb
        )

        total_spatial = N * P
        flat_spatial = spatial_with_pos.reshape(B, total_spatial, D)
        flat_scores = token_scores.reshape(B, total_spatial)
        patch_valid_mask = valid_mask.unsqueeze(-1).expand(B, N, P).reshape(B, total_spatial)
        flat_mod_ids = modality_ids.unsqueeze(-1).expand(B, N, P).reshape(B, total_spatial)

        if total_spatial <= self.token_budget:
            # Keep all spatial tokens with salience-gated residual
            gate = (1.0 + torch.sigmoid(flat_scores)).to(dtype=flat_spatial.dtype).unsqueeze(-1)
            selected_spatial = gate * flat_spatial
            selected_spatial_mask = patch_valid_mask
        else:
            # Select Top-B spatial tokens via Informativeness-Proportional Budgeting (1 - u_m)
            top_idx = self._select_modality_proportional_indices(
                flat_scores=flat_scores,
                patch_valid_mask=patch_valid_mask,
                flat_mod_ids=flat_mod_ids,
                u_mod_scalars=u_mod_scalars,
            )
            idx_expand = top_idx.unsqueeze(-1).expand(-1, -1, D)
            gathered_spatial = torch.gather(flat_spatial, dim=1, index=idx_expand)
            selected_spatial_mask = torch.gather(patch_valid_mask, dim=1, index=top_idx)
            # Use unmasked gathered scores for valid positions so sigmoid is well-behaved
            raw_top_scores = torch.gather(flat_scores, dim=1, index=top_idx)
            gate = (1.0 + torch.sigmoid(raw_top_scores)).to(dtype=gathered_spatial.dtype).unsqueeze(-1)
            selected_spatial = gate * gathered_spatial

        # Fused Uncertainty + Uncertainty-Gated Semantic Belief token z_u (1 token per patient):
        # z_u = z_unc + (1 - u_pat_scalar) * z_belief
        u_summary = torch.cat([u_pat_scalar, u_rgb_scalar, u_xray_scalar, conflict], dim=-1)
        z_unc = self.uncertainty_token_mlp(u_summary.to(dtype=global_tokens.dtype)).unsqueeze(1)
        if task == "multilabel":
            z_belief = self.belief_token_mlp_beta(b_pat.to(dtype=global_tokens.dtype)).unsqueeze(1)
        else:
            z_belief = self.belief_token_mlp_dir(b_pat.to(dtype=global_tokens.dtype)).unsqueeze(1)
        belief_gate = (
            (1.0 - u_pat_scalar).clamp(min=0.0, max=1.0).to(dtype=z_belief.dtype).unsqueeze(1)
        )
        z_u = z_unc + belief_gate * z_belief

        # Assemble [z_u (1), global (N), selected_spatial (S)] -> project -> TargetMatchedRMSNorm
        assembled = torch.cat([z_u, global_with_mod, selected_spatial], dim=1)
        z_u_mask = torch.ones((B, 1), dtype=torch.bool, device=device)
        visual_mask = torch.cat([z_u_mask, valid_mask, selected_spatial_mask], dim=1)

        projected = self.projector(assembled)
        visual_tokens = self.target_norm(projected)

        # Compute norm_ratio of valid visual tokens vs target embed_weight RMS
        valid_tokens = visual_tokens[visual_mask].float()
        vis_rms = torch.sqrt(valid_tokens.pow(2).mean() + self.target_norm.eps)
        norm_ratio = vis_rms / self.target_norm.global_embed_rms

        return HEMFBridgeOutput(
            visual_tokens=visual_tokens,
            visual_mask=visual_mask,
            salience_maps=salience_maps,
            u_patient=u_pat,
            u_rgb=u_rgb,
            u_xray=u_xray,
            conflict=conflict,
            norm_ratio=norm_ratio,
            task=task,
            alpha_patient=alpha_pat,
            beta_patient=beta_pat,
            b_patient=b_pat,
            u_patient_scalar=u_pat_scalar,
            alpha_rgb=alpha_rgb,
            beta_rgb=beta_rgb,
            alpha_xray=alpha_xray,
            beta_xray=beta_xray,
            has_rgb=has_rgb,
            has_xray=has_xray,
        )

    def evidential_loss(
        self,
        output: HEMFBridgeOutput,
        targets: Tensor,
        kl_weight: float = 0.1,
        pos_weight: Optional[Union[float, Tensor]] = None,
        modality_loss_weight: float = 0.2,
    ) -> Tensor:
        """Compute task-appropriate evidential loss from a HEMFBridgeOutput."""
        if output.task == "multilabel":
            assert output.beta_patient is not None
            eff_pos_weight = 10.0 if pos_weight is None else pos_weight
            loss = beta_evidential_loss(
                alpha=output.alpha_patient,
                beta=output.beta_patient,
                multi_hot_targets=targets,
                kl_weight=kl_weight,
                pos_weight=eff_pos_weight,
            )
            if modality_loss_weight > 0.0:
                if (
                    output.alpha_rgb is not None
                    and output.beta_rgb is not None
                    and output.has_rgb is not None
                    and bool(output.has_rgb.any())
                ):
                    m = output.has_rgb
                    loss = loss + float(modality_loss_weight) * beta_evidential_loss(
                        alpha=output.alpha_rgb[m],
                        beta=output.beta_rgb[m],
                        multi_hot_targets=targets[m.to(device=targets.device)],
                        kl_weight=kl_weight,
                        pos_weight=eff_pos_weight,
                    )
                if (
                    output.alpha_xray is not None
                    and output.beta_xray is not None
                    and output.has_xray is not None
                    and bool(output.has_xray.any())
                ):
                    m = output.has_xray
                    loss = loss + float(modality_loss_weight) * beta_evidential_loss(
                        alpha=output.alpha_xray[m],
                        beta=output.beta_xray[m],
                        multi_hot_targets=targets[m.to(device=targets.device)],
                        kl_weight=kl_weight,
                        pos_weight=eff_pos_weight,
                    )
            return loss

        loss = dirichlet_evidential_loss(
            alpha=output.alpha_patient,
            target_one_hot=targets,
            kl_weight=kl_weight,
        )
        if modality_loss_weight > 0.0:
            if (
                output.alpha_rgb is not None
                and output.has_rgb is not None
                and bool(output.has_rgb.any())
            ):
                m = output.has_rgb
                loss = loss + float(modality_loss_weight) * dirichlet_evidential_loss(
                    alpha=output.alpha_rgb[m],
                    target_one_hot=targets[m.to(device=targets.device)],
                    kl_weight=kl_weight,
                )
            if (
                output.alpha_xray is not None
                and output.has_xray is not None
                and bool(output.has_xray.any())
            ):
                m = output.has_xray
                loss = loss + float(modality_loss_weight) * dirichlet_evidential_loss(
                    alpha=output.alpha_xray[m],
                    target_one_hot=targets[m.to(device=targets.device)],
                    kl_weight=kl_weight,
                )
        return loss
