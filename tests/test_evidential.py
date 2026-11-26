"""Tests for Seam 3 (evidential_ops) and Seam 4 (vision_sva, hemf_bridge)."""

import math
import pytest
import torch

from med_vlm.models.evidential_ops import (
    beta_evidential_loss,
    dempster_combine_beta,
    dempster_combine_beta_sequence,
    dempster_combine_dirichlet,
    dempster_combine_sequence,
    dirichlet_evidential_loss,
    evidence_to_beta_opinion,
    evidence_to_dirichlet_opinion,
    vacuous_dirichlet_opinion,
)
from med_vlm.models.vision_sva import HeterogeneousVisionSVA, SpatialVisionAggregator
from med_vlm.models.hemf_bridge import HEMFBridge, TargetMatchedRMSNorm


class TestDirichletSubjectiveLogic:
    def test_evidence_to_dirichlet_opinion_fp32_and_simplex(self):
        # Even with bfloat16 and float16 inputs, outputs must be float32 and valid simplex
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            evidence = torch.tensor([[0.0, 2.0, 5.0], [10.0, 0.5, 1.5]], dtype=dtype)
            belief, uncertainty, alpha = evidence_to_dirichlet_opinion(evidence)

            assert belief.dtype == torch.float32
            assert uncertainty.dtype == torch.float32
            assert alpha.dtype == torch.float32
            assert torch.isfinite(belief).all()
            assert torch.isfinite(uncertainty).all()

            # alpha = evidence + 1
            assert torch.allclose(alpha, evidence.float() + 1.0, atol=1e-5)
            # sum(b) + u == 1
            total_mass = belief.sum(dim=-1, keepdim=True) + uncertainty
            assert torch.allclose(total_mass, torch.ones_like(total_mass), atol=1e-6)
            # u in (0, 1]
            assert (uncertainty > 0.0).all() and (uncertainty <= 1.0).all()

    def test_vacuous_dirichlet_opinion(self):
        b, u = vacuous_dirichlet_opinion((2, 3), num_classes=5, device="cpu", dtype=torch.float32)
        assert b.shape == (2, 3, 5)
        assert u.shape == (2, 3, 1)
        assert torch.all(b == 0.0)
        assert torch.all(u == 1.0)

    def test_dempster_combine_dirichlet_axioms(self):
        torch.manual_seed(42)
        e1 = torch.rand(4, 7) * 5.0
        e2 = torch.rand(4, 7) * 5.0
        e3 = torch.rand(4, 7) * 5.0

        b1, u1, _ = evidence_to_dirichlet_opinion(e1)
        b2, u2, _ = evidence_to_dirichlet_opinion(e2)
        b3, u3, _ = evidence_to_dirichlet_opinion(e3)

        # 1. Vacuous identity
        b_vac, u_vac = vacuous_dirichlet_opinion((4,), num_classes=7)
        b_id, u_id, c_id = dempster_combine_dirichlet(b1, u1, b_vac, u_vac)
        assert torch.allclose(b_id, b1, atol=1e-6)
        assert torch.allclose(u_id, u1, atol=1e-6)
        assert torch.allclose(c_id, torch.zeros_like(c_id), atol=1e-6)

        # 2. Commutativity
        b_12, u_12, c_12 = dempster_combine_dirichlet(b1, u1, b2, u2)
        b_21, u_21, c_21 = dempster_combine_dirichlet(b2, u2, b1, u1)
        assert torch.allclose(b_12, b_21, atol=1e-5)
        assert torch.allclose(u_12, u_21, atol=1e-5)
        assert torch.allclose(c_12, c_21, atol=1e-5)

        # 3. Associativity
        b_12_3, u_12_3, _ = dempster_combine_dirichlet(b_12, u_12, b3, u3)
        b_23, u_23, _ = dempster_combine_dirichlet(b2, u2, b3, u3)
        b_1_23, u_1_23, _ = dempster_combine_dirichlet(b1, u1, b_23, u_23)
        assert torch.allclose(b_12_3, b_1_23, atol=1e-5)
        assert torch.allclose(u_12_3, u_1_23, atol=1e-5)

        # Simplex preservation
        assert torch.allclose(b_12_3.sum(dim=-1, keepdim=True) + u_12_3, torch.ones_like(u_12_3), atol=1e-5)

    def test_dempster_combine_dirichlet_high_conflict_safe(self):
        # Extreme contradicting opinions: conflict -> 1.0
        b1 = torch.tensor([[1.0, 0.0, 0.0], [0.999999, 0.0, 0.0]], dtype=torch.float32)
        u1 = torch.tensor([[0.0], [1e-6]], dtype=torch.float32)
        b2 = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.999999, 0.0]], dtype=torch.float32)
        u2 = torch.tensor([[0.0], [1e-6]], dtype=torch.float32)

        b_f, u_f, conflict = dempster_combine_dirichlet(b1, u1, b2, u2)
        assert torch.isfinite(b_f).all()
        assert torch.isfinite(u_f).all()
        assert torch.isfinite(conflict).all()
        assert (conflict > 0.99).all()

    def test_dempster_combine_sequence_masking_and_order_invariance(self):
        torch.manual_seed(7)
        B, N, K = 3, 5, 6
        evidence = torch.rand(B, N, K) * 4.0
        beliefs, uncertainties, _ = evidence_to_dirichlet_opinion(evidence)

        # Sample 0: all masked -> vacuous
        # Sample 1: 1 valid item (index 2) -> exact item 2
        # Sample 2: 3 valid items (indices 0, 2, 4) -> exact pairwise combination
        mask = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0],
                [1, 0, 1, 0, 1],
            ],
            dtype=torch.bool,
        )

        b_fused, u_fused, mean_conflict = dempster_combine_sequence(beliefs, uncertainties, mask)
        assert b_fused.shape == (B, K)
        assert u_fused.shape == (B, 1)
        assert mean_conflict.shape == (B, 1)

        # Sample 0: vacuous
        assert torch.allclose(b_fused[0], torch.zeros(K), atol=1e-6)
        assert torch.allclose(u_fused[0], torch.ones(1), atol=1e-6)
        assert torch.allclose(mean_conflict[0], torch.zeros(1), atol=1e-6)

        # Sample 1: single valid item
        assert torch.allclose(b_fused[1], beliefs[1, 2], atol=1e-6)
        assert torch.allclose(u_fused[1], uncertainties[1, 2], atol=1e-6)
        assert torch.allclose(mean_conflict[1], torch.zeros(1), atol=1e-6)

        # Sample 2: matches sequential combination of indices 0, 2, 4
        b_02, u_02, _ = dempster_combine_dirichlet(
            beliefs[2, 0], uncertainties[2, 0], beliefs[2, 2], uncertainties[2, 2]
        )
        b_024, u_024, _ = dempster_combine_dirichlet(b_02, u_02, beliefs[2, 4], uncertainties[2, 4])
        assert torch.allclose(b_fused[2], b_024, atol=1e-5)
        assert torch.allclose(u_fused[2], u_024, atol=1e-5)

        # Order invariance under permutation
        perm = torch.tensor([4, 1, 0, 3, 2])
        b_perm, u_perm, _ = dempster_combine_sequence(
            beliefs[:, perm], uncertainties[:, perm], mask[:, perm]
        )
        assert torch.allclose(b_fused, b_perm, atol=1e-5)
        assert torch.allclose(u_fused, u_perm, atol=1e-5)

    def test_dirichlet_evidential_loss_behavior_and_gradients(self):
        target = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

        # Correct evidence vs misleading evidence
        alpha_good = torch.tensor([[10.0, 1.0, 1.0, 1.0], [1.0, 10.0, 1.0, 1.0]], requires_grad=True)
        alpha_bad = torch.tensor([[1.0, 10.0, 1.0, 1.0], [10.0, 1.0, 1.0, 1.0]], requires_grad=True)

        loss_good = dirichlet_evidential_loss(alpha_good, target, kl_weight=0.1)
        loss_bad = dirichlet_evidential_loss(alpha_bad, target, kl_weight=0.1)

        assert loss_good.dtype == torch.float32
        assert torch.isfinite(loss_good) and torch.isfinite(loss_bad)
        assert loss_good < loss_bad

        # Zero misleading evidence => KL term is 0, so varying kl_weight doesn't change loss_good
        loss_good_hi_kl = dirichlet_evidential_loss(alpha_good, target, kl_weight=1.0)
        assert torch.allclose(loss_good, loss_good_hi_kl, atol=1e-6)

        # Misleading evidence => higher kl_weight strictly increases loss_bad
        loss_bad_hi_kl = dirichlet_evidential_loss(alpha_bad, target, kl_weight=1.0)
        assert loss_bad_hi_kl > loss_bad

        loss_bad.backward()
        assert alpha_bad.grad is not None and torch.isfinite(alpha_bad.grad).all()


class TestBetaSubjectiveLogic:
    def test_evidence_to_beta_opinion_fp32_and_simplex(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            pos_e = torch.tensor([[0.0, 3.0, 8.0], [1.5, 0.0, 2.0]], dtype=dtype)
            neg_e = torch.tensor([[0.0, 1.0, 0.5], [4.0, 6.0, 0.0]], dtype=dtype)
            b_pos, b_neg, u, alpha, beta = evidence_to_beta_opinion(pos_e, neg_e)

            for t in (b_pos, b_neg, u, alpha, beta):
                assert t.dtype == torch.float32
                assert torch.isfinite(t).all()

            assert torch.allclose(alpha, pos_e.float() + 1.0, atol=1e-5)
            assert torch.allclose(beta, neg_e.float() + 1.0, atol=1e-5)
            assert torch.allclose(b_pos + b_neg + u, torch.ones_like(u), atol=1e-6)
            assert (u > 0.0).all() and (u <= 1.0).all()
            # Zero evidence -> u == 1.0
            assert torch.isclose(u[0, 0], torch.tensor(1.0), atol=1e-6)

    def test_dempster_combine_beta_axioms_and_sequence(self):
        torch.manual_seed(13)
        B, N, C = 2, 4, 121
        pos_e = torch.rand(B, N, C) * 5.0
        neg_e = torch.rand(B, N, C) * 5.0
        b_pos, b_neg, u, _, _ = evidence_to_beta_opinion(pos_e, neg_e)

        # Vacuous identity
        z = torch.zeros_like(b_pos[:, 0])
        o = torch.ones_like(u[:, 0])
        bp_id, bn_id, u_id, c_id = dempster_combine_beta(b_pos[:, 0], b_neg[:, 0], u[:, 0], z, z, o)
        assert torch.allclose(bp_id, b_pos[:, 0], atol=1e-6)
        assert torch.allclose(bn_id, b_neg[:, 0], atol=1e-6)
        assert torch.allclose(u_id, u[:, 0], atol=1e-6)
        assert torch.allclose(c_id, z, atol=1e-6)

        # Commutativity
        bp_12, bn_12, u_12, c_12 = dempster_combine_beta(
            b_pos[:, 0], b_neg[:, 0], u[:, 0], b_pos[:, 1], b_neg[:, 1], u[:, 1]
        )
        bp_21, bn_21, u_21, c_21 = dempster_combine_beta(
            b_pos[:, 1], b_neg[:, 1], u[:, 1], b_pos[:, 0], b_neg[:, 0], u[:, 0]
        )
        assert torch.allclose(bp_12, bp_21, atol=1e-5)
        assert torch.allclose(bn_12, bn_21, atol=1e-5)
        assert torch.allclose(u_12, u_21, atol=1e-5)
        assert torch.allclose(c_12, c_21, atol=1e-5)

        # Associativity
        bp_12_3, bn_12_3, u_12_3, _ = dempster_combine_beta(
            bp_12, bn_12, u_12, b_pos[:, 2], b_neg[:, 2], u[:, 2]
        )
        bp_23, bn_23, u_23, _ = dempster_combine_beta(
            b_pos[:, 1], b_neg[:, 1], u[:, 1], b_pos[:, 2], b_neg[:, 2], u[:, 2]
        )
        bp_1_23, bn_1_23, u_1_23, _ = dempster_combine_beta(
            b_pos[:, 0], b_neg[:, 0], u[:, 0], bp_23, bn_23, u_23
        )
        assert torch.allclose(bp_12_3, bp_1_23, atol=1e-5)
        assert torch.allclose(bn_12_3, bn_1_23, atol=1e-5)
        assert torch.allclose(u_12_3, u_1_23, atol=1e-5)

        # Sequence folding with all-masked sample 0
        mask = torch.tensor([[0, 0, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)
        bp_s, bn_s, u_s, _ = dempster_combine_beta_sequence(b_pos, b_neg, u, mask)
        assert torch.allclose(bp_s[0], torch.zeros(C), atol=1e-6)
        assert torch.allclose(bn_s[0], torch.zeros(C), atol=1e-6)
        assert torch.allclose(u_s[0], torch.ones(C), atol=1e-6)
        assert torch.allclose(bp_s[1], bp_12_3[1], atol=1e-5)
        assert torch.allclose(u_s[1], u_12_3[1], atol=1e-5)

    def test_beta_evidential_loss_multilabel_and_pos_weight(self):
        targets = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        alpha_good = torch.tensor([[9.0, 1.0, 8.0, 1.0], [1.0, 9.0, 1.0, 1.0]], requires_grad=True)
        beta_good = torch.tensor([[1.0, 9.0, 1.0, 8.0], [9.0, 1.0, 8.0, 9.0]], requires_grad=True)

        alpha_bad = torch.tensor([[1.0, 9.0, 1.0, 8.0], [9.0, 1.0, 8.0, 9.0]], requires_grad=True)
        beta_bad = torch.tensor([[9.0, 1.0, 8.0, 1.0], [1.0, 9.0, 1.0, 1.0]], requires_grad=True)

        loss_good = beta_evidential_loss(alpha_good, beta_good, targets, kl_weight=0.1)
        loss_bad = beta_evidential_loss(alpha_bad, beta_bad, targets, kl_weight=0.1)
        assert loss_good < loss_bad

        # pos_weight increases penalty on missed positives
        pw = torch.tensor([5.0, 5.0, 5.0, 5.0])
        loss_bad_pw = beta_evidential_loss(alpha_bad, beta_bad, targets, kl_weight=0.1, pos_weight=pw)
        assert loss_bad_pw > loss_bad

        loss_bad_pw.backward()
        assert alpha_bad.grad is not None and torch.isfinite(alpha_bad.grad).all()
        assert beta_bad.grad is not None and torch.isfinite(beta_bad.grad).all()


class TestVisionSVA:
    def test_spatial_vision_aggregator_multi_resolution_and_weights(self):
        torch.manual_seed(0)
        sva = SpatialVisionAggregator(dim=64, grid_size=6, num_heads=4, depth=2)
        feat_vit = torch.randn(2, 64, 24, 24, requires_grad=True)
        feat_cnn = torch.randn(2, 64, 12, 12, requires_grad=True)

        spatial_tokens, encoder_weights = sva([feat_vit, feat_cnn])
        assert spatial_tokens.shape == (2, 36, 64)
        assert encoder_weights.shape == (2, 36, 2)
        assert torch.isfinite(spatial_tokens).all()
        assert (encoder_weights >= 0.0).all()
        assert torch.allclose(
            encoder_weights.sum(dim=-1), torch.ones(2, 36), atol=1e-5
        )

        # Gradients flow to both encoders
        spatial_tokens.sum().backward()
        assert feat_vit.grad is not None and torch.isfinite(feat_vit.grad).all()
        assert feat_cnn.grad is not None and torch.isfinite(feat_cnn.grad).all()

    def test_heterogeneous_vision_sva_stub_modes(self):
        torch.manual_seed(1)
        images = torch.randn(2, 3, 3, 96, 96)  # [B=2, N=3, C=3, H=96, W=96]

        for mode, expected_encoders in [("vit_cnn", 2), ("vit_only", 1), ("cnn_only", 1)]:
            model = HeterogeneousVisionSVA(
                vit_name="google/siglip2-so400m-patch14-384",
                cnn_name="convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384",
                out_dim=64,
                grid_size=6,
                mode=mode,
                use_stub=True,
            )
            global_tokens, spatial_tokens, encoder_weights = model(images)
            assert global_tokens.shape == (2, 3, 64)
            assert spatial_tokens.shape == (2, 3, 36, 64)
            assert encoder_weights.shape == (2, 3, 36, expected_encoders)
            assert torch.isfinite(global_tokens).all()
            assert torch.isfinite(spatial_tokens).all()
            assert torch.allclose(
                encoder_weights.sum(dim=-1), torch.ones(2, 3, 36), atol=1e-5
            )


class TestTargetMatchedRMSNorm:
    def test_init_norm_matching_and_frozen_buffers(self):
        torch.manual_seed(42)
        D = 128
        # Realistic LLM embedding matrix with non-trivial per-channel RMS and mean
        embed_weight = torch.randn(2048, D) * 0.03 + torch.linspace(-0.01, 0.01, D)
        norm = TargetMatchedRMSNorm(embed_weight)

        # Buffers are frozen; beta and delta are learnable and initialized to 0
        assert not norm.target_rms.requires_grad
        assert not norm.target_mean.requires_grad
        assert norm.beta.requires_grad and torch.all(norm.beta == 0.0)
        assert norm.delta.requires_grad and torch.all(norm.delta == 0.0)

        embed_rms = torch.sqrt(embed_weight.pow(2).mean()).item()

        # Standard and extreme inputs must match embed_weight RMS within [0.9, 1.1] at init
        for scale_in in (1.0, 1000.0):
            x = torch.randn(4, 32, D) * scale_in
            y = norm(x)
            assert torch.isfinite(y).all()
            out_rms = torch.sqrt(y.pow(2).mean()).item()
            ratio = out_rms / embed_rms
            assert 0.9 <= ratio <= 1.1, f"Expected ratio in [0.9, 1.1], got {ratio}"

    def test_extreme_beta_strictly_bounded_scale(self):
        torch.manual_seed(7)
        D = 128
        embed_weight = torch.randn(1024, D) * 0.05
        norm = TargetMatchedRMSNorm(embed_weight, max_log_scale=math.log(2.0))
        embed_rms = torch.sqrt(embed_weight.pow(2).mean()).item()
        x = torch.randn(8, 32, D)

        with torch.no_grad():
            norm.beta.fill_(100.0)
        y_hi = norm(x)
        ratio_hi = torch.sqrt(y_hi.pow(2).mean()).item() / embed_rms
        assert 1.8 <= ratio_hi <= 2.2

        with torch.no_grad():
            norm.beta.fill_(-100.0)
        y_lo = norm(x)
        ratio_lo = torch.sqrt(y_lo.pow(2).mean()).item() / embed_rms
        assert 0.45 <= ratio_lo <= 0.55

        # Direct effective scale ratio check: strictly in [0.5, 2.0]
        eff_scale_lo = norm.effective_scale() / norm.target_rms
        assert (eff_scale_lo >= 0.5 - 1e-6).all() and (eff_scale_lo <= 2.0 + 1e-6).all()


class TestHEMFBridge:
    def test_multiview_dental_token_budgeting_missing_xray_and_loss(self):
        torch.manual_seed(101)
        B, N, P, D_vis, D_llm = 2, 14, 36, 64, 128
        embed_weight = torch.randn(1024, D_llm) * 0.04
        bridge = HEMFBridge(
            vision_dim=D_vis,
            llm_dim=D_llm,
            embed_weight=embed_weight,
            num_classes=121,
            num_concepts=64,
            token_budget=64,
            grid_size=6,
        )

        global_tokens = torch.randn(B, N, D_vis, requires_grad=True)
        spatial_tokens = torch.randn(B, N, P, D_vis, requires_grad=True)
        # Sample 0: 10 RGB (mod 0) + 4 X-ray (mod 1) = 14 valid images
        # Sample 1: 6 RGB (mod 0) + 0 X-ray + 8 padding = missing X-ray modality!
        image_mask = torch.zeros(B, N, dtype=torch.bool)
        image_mask[0, :] = True
        image_mask[1, :6] = True

        modality_ids = torch.zeros(B, N, dtype=torch.long)
        modality_ids[0, 10:] = 1  # X-ray views for sample 0

        out = bridge(
            global_tokens=global_tokens,
            spatial_tokens=spatial_tokens,
            image_mask=image_mask,
            modality_ids=modality_ids,
            task="multilabel",
        )

        # 504 > 64 -> budgeted to 64 spatial tokens: total M_max = 1 (z_u) + 14 (global) + 64 (spatial) = 79
        assert out.visual_tokens.shape == (B, 1 + N + 64, D_llm)
        assert out.visual_mask.shape == (B, 1 + N + 64)
        assert out.salience_maps.shape == (B, N, P)
        assert torch.isfinite(out.visual_tokens).all()
        assert torch.isfinite(out.salience_maps).all()

        # Norm ratio at init must match embed_weight within [0.9, 1.1]
        assert 0.9 <= out.norm_ratio.item() <= 1.1

        # Missing-modality vacuous handling: sample 1 has NO X-ray -> u_xray == 1.0, u_patient == u_rgb
        assert torch.allclose(out.u_xray[1], torch.ones_like(out.u_xray[1]), atol=1e-6)
        assert (out.u_xray[0] < 1.0).all()
        assert (out.u_rgb[1] < 1.0).all()
        assert torch.allclose(out.u_patient[1], out.u_rgb[1], atol=1e-5)

        # Evidential loss + visual token gradient flow (including through top-K salience gating)
        targets = torch.zeros(B, 121)
        targets[0, [0, 5, 17]] = 1.0
        targets[1, [2, 10]] = 1.0
        ev_loss = bridge.evidential_loss(out, targets, kl_weight=0.1)
        assert ev_loss.dtype == torch.float32 and torch.isfinite(ev_loss)

        total_loss = ev_loss + out.visual_tokens[out.visual_mask].pow(2).mean()
        total_loss.backward()
        assert global_tokens.grad is not None and torch.isfinite(global_tokens.grad).all()
        assert spatial_tokens.grad is not None and torch.isfinite(spatial_tokens.grad).all()
        assert spatial_tokens.grad.abs().sum() > 0

    def test_single_image_slake_keeps_all_tokens_and_question_conditioning(self):
        torch.manual_seed(202)
        B, N, P, D_vis, D_llm = 2, 1, 36, 64, 128
        embed_weight = torch.randn(512, D_llm) * 0.03
        bridge = HEMFBridge(
            vision_dim=D_vis,
            llm_dim=D_llm,
            embed_weight=embed_weight,
            num_classes=121,
            num_concepts=64,
            token_budget=64,
            grid_size=6,
        )

        global_tokens = torch.randn(B, N, D_vis, requires_grad=True)
        spatial_tokens = torch.randn(B, N, P, D_vis, requires_grad=True)
        image_mask = torch.ones(B, N, dtype=torch.bool)
        modality_ids = torch.ones(B, N, dtype=torch.long)  # Single X-ray image (no RGB)
        question_emb = torch.randn(B, D_llm)

        out = bridge(
            global_tokens=global_tokens,
            spatial_tokens=spatial_tokens,
            image_mask=image_mask,
            modality_ids=modality_ids,
            question_emb=question_emb,
            task="dirichlet",
        )

        # 36 <= 64 -> keeps all 36 spatial tokens: M_max = 1 + 1 + 36 = 38
        assert out.visual_tokens.shape == (B, 1 + 1 + 36, D_llm)
        assert out.visual_mask.all()
        assert torch.allclose(out.u_rgb, torch.ones_like(out.u_rgb), atol=1e-6)
        assert (out.u_xray < 1.0).all()
        assert 0.9 <= out.norm_ratio.item() <= 1.1

        target_one_hot = torch.zeros(B, 64)
        target_one_hot[0, 3] = 1.0
        target_one_hot[1, 19] = 1.0
        ev_loss = bridge.evidential_loss(out, target_one_hot, kl_weight=0.1)
        assert ev_loss.dtype == torch.float32 and torch.isfinite(ev_loss)
        ev_loss.backward()
        assert global_tokens.grad is not None and torch.isfinite(global_tokens.grad).all()
        assert spatial_tokens.grad is not None and torch.isfinite(spatial_tokens.grad).all()

    def test_end_to_end_sva_to_hemf_bridge(self):
        torch.manual_seed(303)
        B, N, D_vis, D_llm = 2, 4, 64, 128
        sva_enc = HeterogeneousVisionSVA(out_dim=D_vis, grid_size=6, mode="vit_cnn", use_stub=True)
        embed_weight = torch.randn(512, D_llm) * 0.03
        bridge = HEMFBridge(
            vision_dim=D_vis,
            llm_dim=D_llm,
            embed_weight=embed_weight,
            num_classes=121,
            num_concepts=64,
            token_budget=64,
            grid_size=6,
        )

        images = torch.randn(B, N, 3, 96, 96)
        image_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
        modality_ids = torch.tensor([[0, 0, 1, 1], [0, 0, 0, 0]], dtype=torch.long)

        g_tok, s_tok, enc_w = sva_enc(images)
        out = bridge(g_tok, s_tok, image_mask=image_mask, modality_ids=modality_ids, task="multilabel")

        # 4 * 36 = 144 > 64 -> budgeted to 64 spatial tokens: 1 + 4 + 64 = 69
        assert out.visual_tokens.shape == (B, 1 + N + 64, D_llm)
        assert enc_w.shape == (B, N, 36, 2)
        assert 0.9 <= out.norm_ratio.item() <= 1.1
        assert torch.allclose(out.u_xray[1], torch.ones_like(out.u_xray[1]), atol=1e-6)

        targets = torch.zeros(B, 121)
        targets[:, 0] = 1.0
        loss = bridge.evidential_loss(out, targets) + out.visual_tokens[out.visual_mask].pow(2).mean()
        loss.backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in sva_enc.parameters()
            if p.requires_grad
        )


class _ConstModule(torch.nn.Module):
    def __init__(self, out: torch.Tensor) -> None:
        super().__init__()
        self._out = out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._out


class TestHEMFBridgePhase2Upgrades:
    def _make_bridge(
        self,
        vision_dim: int = 32,
        llm_dim: int = 64,
        num_classes: int = 121,
        num_concepts: int = 64,
        token_budget: int = 16,
        grid_size: int = 6,
        local_pool_temp: float = 0.1,
    ) -> HEMFBridge:
        torch.manual_seed(0)
        embed_weight = torch.randn(256, llm_dim) * 0.04
        return HEMFBridge(
            vision_dim=vision_dim,
            llm_dim=llm_dim,
            embed_weight=embed_weight,
            num_classes=num_classes,
            num_concepts=num_concepts,
            token_budget=token_budget,
            grid_size=grid_size,
            local_pool_temp=local_pool_temp,
        )

    def test_r1_positive_evidence_lesion_salience(self):
        """R1: Lesion patch (pos_e=5 on 1 class) has strictly higher salience than healthy patch (pos_e=0, neg_e=8 on all 121 classes)."""
        C = 121
        P = 36
        bridge = self._make_bridge(num_classes=C, grid_size=6)

        # Construct exact raw logits for _bounded_evidence(..., max_val=10.0):
        # 10 * tanh(softplus(raw) / 10) = target -> raw ~= 10 * atanh(target / 10)
        raw_pos_5 = 10.0 * math.atanh(5.0 / 10.0)
        raw_neg_8 = 10.0 * math.atanh(8.0 / 10.0)
        raw_zero = -20.0

        # Output shape: [B=1, N=1, P=36, 2*C]
        custom_local_raw = torch.full((1, 1, P, 2 * C), raw_zero)
        # Patch 0: focal lesion on class 0 (pos_e ~= 5.0, neg_e ~= 0)
        custom_local_raw[0, 0, 0, 0] = raw_pos_5
        # Patch 1: confident healthy background (pos_e ~= 0, neg_e ~= 8.0 on all 121 classes)
        custom_local_raw[0, 0, 1, C:] = raw_neg_8

        bridge.local_beta_head = _ConstModule(custom_local_raw)

        g = torch.zeros(1, 1, bridge.vision_dim)
        s = torch.zeros(1, 1, P, bridge.vision_dim)
        out = bridge(g, s, task="multilabel")

        lesion_salience = out.salience_maps[0, 0, 0].item()
        healthy_salience = out.salience_maps[0, 0, 1].item()

        assert lesion_salience > healthy_salience
        assert lesion_salience > 0.65  # 5 / (5 + 2) = 0.714
        assert healthy_salience < 1e-4

    def test_r2_focal_lesion_local_pooling_temperature(self):
        """R2: Single lesion patch among 35 empty patches gets >90% pooling weight and u_loc < 0.5."""
        C = 121
        P = 36
        bridge = self._make_bridge(num_classes=C, grid_size=6, local_pool_temp=0.1)

        raw_pos_5 = 10.0 * math.atanh(5.0 / 10.0)
        raw_zero = -20.0

        # 1 lesion patch (index 7) with pos_e ~= 5.0 on class 0; 35 empty patches (pos_e ~= 0, neg_e ~= 0)
        custom_local_raw = torch.full((1, 1, P, 2 * C), raw_zero)
        lesion_idx = 7
        custom_local_raw[0, 0, lesion_idx, 0] = raw_pos_5

        # Make global branch vacuous so patient opinion reflects local pooled opinion directly
        custom_global_raw = torch.full((1, 1, 2 * C), raw_zero)

        bridge.local_beta_head = _ConstModule(custom_local_raw)
        bridge.global_beta_head = _ConstModule(custom_global_raw)

        g = torch.zeros(1, 1, bridge.vision_dim)
        s = torch.zeros(1, 1, P, bridge.vision_dim)
        out = bridge(g, s, task="multilabel")

        # Verify pooling weight on lesion patch > 0.90
        patch_weights = torch.softmax(
            out.salience_maps / bridge.local_pool_temp, dim=-1
        )
        assert patch_weights[0, 0, lesion_idx].item() > 0.90

        # Verify pooled local uncertainty u_loc < 0.5 on class 0
        loc_e = bridge._bounded_evidence(custom_local_raw, max_val=bridge.max_evidence_beta)
        pos_e_p, neg_e_p = loc_e.chunk(2, dim=-1)
        pos_e_loc = (patch_weights.unsqueeze(-1) * pos_e_p).sum(dim=2)
        neg_e_loc = (patch_weights.unsqueeze(-1) * neg_e_p).sum(dim=2)
        _, _, u_loc, _, _ = evidence_to_beta_opinion(pos_e_loc, neg_e_loc)
        assert u_loc[0, 0, 0].item() < 0.5

    def test_r3_dirichlet_k64_uncertainty_range(self):
        """R3: With num_concepts=64, strong evidence on 1 concept achieves u_patient < 0.3."""
        K = 64
        P = 36
        bridge = self._make_bridge(num_concepts=K, grid_size=6)
        assert bridge.max_evidence_dir >= 5.0 * K

        raw_strong = 300.0
        raw_zero = -20.0

        custom_global_raw = torch.full((1, 1, K), raw_zero)
        custom_global_raw[0, 0, 0] = raw_strong

        custom_local_raw = torch.full((1, 1, P, K), raw_zero)
        custom_local_raw[0, 0, 0, 0] = raw_strong

        bridge.global_dir_head = _ConstModule(custom_global_raw)
        bridge.local_dir_head = _ConstModule(custom_local_raw)

        g = torch.zeros(1, 1, bridge.vision_dim)
        s = torch.zeros(1, 1, P, bridge.vision_dim)
        out = bridge(g, s, task="dirichlet")

        assert out.u_patient.shape == (1, 1)
        assert out.u_patient.item() < 0.3

    def test_r6_and_p1_6_belief_token_view_pos_embed_and_modality_supervision(self):
        """R6 & P1-6: Gradients flow through belief_token_mlp_beta, view_pos_embed, and modality aux loss."""
        torch.manual_seed(77)
        B, N, P, D_vis, D_llm = 2, 6, 36, 32, 64
        bridge = self._make_bridge(
            vision_dim=D_vis,
            llm_dim=D_llm,
            num_classes=121,
            num_concepts=64,
            token_budget=16,
            grid_size=6,
        )

        g = torch.randn(B, N, D_vis, requires_grad=True)
        s = torch.randn(B, N, P, D_vis, requires_grad=True)
        image_mask = torch.tensor(
            [[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]], dtype=torch.bool
        )
        modality_ids = torch.tensor(
            [[0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0]], dtype=torch.long
        )

        out = bridge(g, s, image_mask=image_mask, modality_ids=modality_ids, task="multilabel")

        # Visual tokens preserve 1 + N + S count
        assert out.visual_tokens.shape == (B, 1 + N + 16, D_llm)
        assert (out.conflict >= 0.0).all() and (out.conflict <= 1.0).all()
        assert out.alpha_rgb is not None and out.beta_rgb is not None
        assert out.alpha_xray is not None and out.beta_xray is not None
        assert out.has_rgb is not None and out.has_xray is not None
        assert out.has_rgb.tolist() == [True, True]
        assert out.has_xray.tolist() == [True, False]

        targets = torch.zeros(B, 121)
        targets[0, [1, 4]] = 1.0
        targets[1, [2]] = 1.0

        loss_no_mod = bridge.evidential_loss(out, targets, kl_weight=0.1, modality_loss_weight=0.0)
        loss_with_mod = bridge.evidential_loss(out, targets, kl_weight=0.1, modality_loss_weight=0.2)
        assert torch.isfinite(loss_with_mod)
        assert loss_with_mod.item() > loss_no_mod.item()

        total_loss = loss_with_mod + out.visual_tokens[out.visual_mask].pow(2).mean()
        total_loss.backward()

        # Gradients must flow through belief_token_mlp_beta and view_pos_embed
        belief_grad_norm = sum(
            p.grad.abs().sum().item()
            for p in bridge.belief_token_mlp_beta.parameters()
            if p.grad is not None
        )
        assert belief_grad_norm > 0.0
        assert bridge.view_pos_embed.weight.grad is not None
        assert bridge.view_pos_embed.weight.grad[:N].abs().sum().item() > 0.0
