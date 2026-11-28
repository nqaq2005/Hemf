"""Tests for the 6 cohesive HEMF & engineering upgrades (Dental + VQA compatible)."""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image

from med_vlm.data.unified_dataset import LetterboxSquareResize, build_vision_transforms
from med_vlm.evaluation.inference import _infer_grid_size_from_checkpoint
from med_vlm.models.hemf_bridge import HEMFBridge
from med_vlm.models.hemf_llm import HEMFConfig
from med_vlm.models.vision_sva import HeterogeneousVisionSVA, SpatialVisionAggregator
from med_vlm.training.trainer import TrainConfig, parse_args
from med_vlm.training.trainer_ddp import DDPTrainConfig, parse_args_ddp


class _ConstHead(nn.Module):
    def __init__(self, out: torch.Tensor) -> None:
        super().__init__()
        self._out = out

    def forward(self, _x: torch.Tensor) -> torch.Tensor:
        return self._out


def test_letterbox_square_resize_preserves_aspect_ratio_and_is_picklable() -> None:
    op = LetterboxSquareResize(size=384, fill=(127, 127, 127))
    # Must be picklable for DataLoader multiprocessing workers
    restored = pickle.loads(pickle.dumps(op))
    assert restored.size == 384

    # 448x224 (2:1 panoramic X-ray) -> 384x192 content centered vertically (top=96, bottom=288)
    wide = Image.new("RGB", (448, 224), color=(240, 20, 10))
    out_wide = restored(wide)
    assert out_wide.size == (384, 384)
    # Top/bottom border is neutral gray; center is red content
    assert out_wide.getpixel((192, 10)) == (127, 127, 127)
    assert out_wide.getpixel((192, 370)) == (127, 127, 127)
    r, g, b = out_wide.getpixel((192, 192))
    assert r > 220 and g < 40 and b < 30

    # 224x448 (1:2 vertical) -> 192x384 content centered horizontally
    tall = Image.new("RGB", (224, 448), color=(10, 230, 20))
    out_tall = restored(tall)
    assert out_tall.size == (384, 384)
    assert out_tall.getpixel((10, 192)) == (127, 127, 127)
    assert out_tall.getpixel((370, 192)) == (127, 127, 127)
    _, g_c, _ = out_tall.getpixel((192, 192))
    assert g_c > 210

    vit_tf, cnn_tf = build_vision_transforms(image_size=384)
    assert vit_tf(wide).shape == (3, 384, 384)
    assert cnn_tf(wide).shape == (3, 384, 384)


def test_defaults_grid_size_8_token_budget_128_and_checkpoint_grid_inference(
    tmp_path: Path,
) -> None:
    assert HEMFConfig().grid_size == 8
    assert HEMFConfig().token_budget == 128
    assert SpatialVisionAggregator(dim=64).grid_size == 8
    assert HeterogeneousVisionSVA(out_dim=64, use_stub=True).grid_size == 8
    assert TrainConfig().grid_size == 8
    assert TrainConfig().token_budget == 128
    assert DDPTrainConfig().grid_size == 8
    assert DDPTrainConfig().token_budget == 128
    assert parse_args([]).grid_size == 8
    assert parse_args_ddp([]).token_budget == 128

    bridge = HEMFBridge(vision_dim=32, llm_dim=64, embed_weight=torch.randn(128, 64) * 0.03)
    assert bridge.grid_size == 8
    assert bridge.num_patches == 64
    assert bridge.token_budget == 128

    # Legacy grid_size=6 checkpoint auto-detection for backward-compatible evaluation
    ckpt_g6 = tmp_path / "legacy_g6.pt"
    torch.save(
        {"trainable_state_dict": {"vision_encoder.sva.latent_queries": torch.zeros(1, 36, 64)}},
        ckpt_g6,
    )
    assert _infer_grid_size_from_checkpoint(ckpt_g6, default=8) == 6

    ckpt_g8 = tmp_path / "new_g8.pt"
    torch.save(
        {"trainable_state_dict": {"vision_encoder.sva.latent_queries": torch.zeros(1, 64, 64)}},
        ckpt_g8,
    )
    assert _infer_grid_size_from_checkpoint(ckpt_g8, default=6) == 8


def test_anti_dilution_embedding_init_and_2d_bicubic_pos_interpolation() -> None:
    torch.manual_seed(42)
    D_vis, D_llm = 128, 256
    bridge = HEMFBridge(
        vision_dim=D_vis,
        llm_dim=D_llm,
        embed_weight=torch.randn(512, D_llm) * 0.03,
        grid_size=8,
        token_budget=128,
    )
    assert bridge.modality_embed.weight.std().item() < 0.035
    assert bridge.view_pos_embed.weight.std().item() < 0.035
    assert bridge.spatial_pos_embed.std().item() < 0.035

    # Unit-variance spatial_tokens must retain >98% of combined vector energy at init
    spatial_tokens = torch.randn(2, 4, 64, D_vis)
    mod_emb = bridge.modality_embed(torch.zeros((2, 4), dtype=torch.long)).unsqueeze(2)
    view_emb = bridge.view_pos_embed(torch.arange(4)).unsqueeze(0).unsqueeze(2)
    combined = spatial_tokens + mod_emb + view_emb + bridge.spatial_pos_embed
    semantic_cos = torch.nn.functional.cosine_similarity(
        spatial_tokens.reshape(-1, D_vis),
        combined.reshape(-1, D_vis),
        dim=-1,
    ).mean()
    assert semantic_cos.item() > 0.99

    # 2D bicubic interpolation when runtime P (e.g. 12x12=144) != default 8x8=64
    with torch.no_grad():
        # Set smooth horizontal ramp along x in [0..7] on 8x8 grid
        xs = torch.linspace(-1.0, 1.0, 8).view(1, 1, 1, 8, 1).expand(1, 1, 8, 8, D_vis)
        bridge.spatial_pos_embed.copy_(xs.reshape(1, 1, 64, D_vis) * 0.02)

    g = torch.randn(1, 2, D_vis)
    s_12x12 = torch.randn(1, 2, 144, D_vis)
    out = bridge(g, s_12x12, task="multilabel")
    assert out.visual_tokens.shape == (1, 1 + 2 + 128, D_llm)
    assert torch.isfinite(out.visual_tokens).all()


def test_disentangled_evidential_mil_pooling_preserves_cooccurring_focal_lesion() -> None:
    """Broad Gingivitis on 15 patches must NOT drown out a 1-patch focal Pulpitis lesion."""
    C = 6
    P = 64  # 8x8 grid
    bridge = HEMFBridge(
        vision_dim=32,
        llm_dim=64,
        embed_weight=torch.randn(128, 64) * 0.03,
        num_classes=C,
        grid_size=8,
        token_budget=32,
        local_pool_temp=0.1,
    )

    raw_pos_8 = 10.0 * math.atanh(8.0 / 10.0)
    raw_pos_7 = 10.0 * math.atanh(7.0 / 10.0)
    raw_neg_8 = 10.0 * math.atanh(8.0 / 10.0)
    raw_zero = -20.0

    local_raw = torch.full((1, 1, P, 2 * C), raw_zero)
    # Patches 0..14: strong Gingivitis (class 0 pos_e=8), strong NEGATIVE for Pulpitis (class 1 neg_e=8)
    local_raw[0, 0, :15, 0] = raw_pos_8
    local_raw[0, 0, :15, C + 1] = raw_neg_8
    # Patch 42 (single focal tooth apex): Pulpitis (class 1 pos_e=7, neg_e=0)
    local_raw[0, 0, 42, 1] = raw_pos_7

    bridge.local_beta_head = _ConstHead(local_raw)
    bridge.global_beta_head = _ConstHead(torch.full((1, 1, 2 * C), raw_zero))

    out = bridge(torch.zeros(1, 1, 32), torch.zeros(1, 1, P, 32), task="multilabel")
    assert out.b_patient is not None
    b_gingivitis = out.b_patient[0, 0].item()
    b_pulpitis = out.b_patient[0, 1].item()
    # With vacuous global (u=1) + confident local (bp_loc=0.80 -> 0.8/1.2 = 0.667, and 7/9 -> 0.609),
    # BOTH broad Gingivitis AND 1-patch focal Pulpitis achieve strong positive belief (>0.55)!
    assert b_gingivitis > 0.65
    assert b_pulpitis > 0.55

    # Verify Dirichlet concept-disentangled pooling for VQA as well
    K = 8
    bridge_vqa = HEMFBridge(
        vision_dim=32,
        llm_dim=64,
        embed_weight=torch.randn(128, 64) * 0.03,
        num_concepts=K,
        grid_size=8,
        token_budget=32,
    )
    dir_raw = torch.full((1, 1, P, K), raw_zero)
    dir_raw[0, 0, 5, 2] = 50.0
    bridge_vqa.local_dir_head = _ConstHead(dir_raw)
    bridge_vqa.global_dir_head = _ConstHead(torch.full((1, 1, K), raw_zero))
    out_vqa = bridge_vqa(torch.zeros(1, 1, 32), torch.zeros(1, 1, P, 32), task="dirichlet")
    assert out_vqa.b_patient is not None
    assert int(out_vqa.b_patient[0].argmax().item()) == 2


def test_informativeness_proportional_budgeting_protects_xray_and_degenerates_cleanly() -> None:
    torch.manual_seed(9)
    C, P = 6, 64  # 8x8
    bridge = HEMFBridge(
        vision_dim=32,
        llm_dim=64,
        embed_weight=torch.randn(128, 64) * 0.03,
        num_classes=C,
        grid_size=8,
        token_budget=64,
    )

    # 8 RGB views + 1 X-ray view = 9 views (576 patches total, budget = 64)
    # Give RGB slightly higher patch salience everywhere so naive global top-64 would pick 0 X-ray tokens!
    N = 9
    raw_rgb = 10.0 * math.atanh(6.0 / 10.0)
    raw_xray = 10.0 * math.atanh(5.0 / 10.0)
    raw_zero = -20.0

    local_raw = torch.full((2, N, P, 2 * C), raw_zero)
    local_raw[:, :8, :, 0] = raw_rgb   # All 512 RGB patches have higher score than X-ray!
    local_raw[:, 8:, :, 1] = raw_xray  # 64 X-ray patches have slightly smaller score, low u_xray

    bridge.local_beta_head = _ConstHead(local_raw)
    bridge.global_beta_head = _ConstHead(torch.full((2, N, 2 * C), raw_zero))

    # Row 0: 8 RGB + 1 X-ray valid
    # Row 1: 8 RGB valid + X-ray masked out (missing X-ray -> u_xray == 1.0)
    modality_ids = torch.tensor([[0] * 8 + [1], [0] * 8 + [1]], dtype=torch.long)
    image_mask = torch.ones((2, N), dtype=torch.bool)
    image_mask[1, 8] = False

    # Spy on _select_modality_proportional_indices output
    flat_scores = torch.ones((2, N * P))
    flat_scores[:, : 8 * P] = 0.9
    flat_scores[:, 8 * P :] = 0.5
    patch_valid = image_mask.unsqueeze(-1).expand(2, N, P).reshape(2, N * P)
    flat_mods = modality_ids.unsqueeze(-1).expand(2, N, P).reshape(2, N * P)
    u_mods = torch.tensor(
        [
            [0.30, 0.30, 1.0],  # Row 0: equal informativeness (0.70 vs 0.70) -> 32 RGB + 32 X-ray!
            [0.30, 1.00, 1.0],  # Row 1: missing X-ray -> 64 RGB + 0 X-ray!
        ]
    )
    chosen = bridge._select_modality_proportional_indices(
        flat_scores=flat_scores,
        patch_valid_mask=patch_valid,
        flat_mod_ids=flat_mods,
        u_mod_scalars=u_mods,
    )
    assert chosen.shape == (2, 64)
    # Anatomical order strictly preserved
    assert torch.equal(chosen[0], chosen[0].sort().values)
    # Row 0 must preserve 32 X-ray tokens (indices >= 8*64 = 512) despite lower raw patch scores!
    xray_chosen_row0 = (chosen[0] >= 8 * P).sum().item()
    assert xray_chosen_row0 == 32
    # Row 1 (missing X-ray) allocates all 64 tokens to valid RGB patches (< 8*64)
    assert (chosen[1] < 8 * P).all()

    # Also test water-filling cap when budget=128 exceeds single X-ray capacity (64 patches)
    quotas_capped = HEMFBridge._allocate_modality_quotas(
        capacities=[512, 64, 0],
        u_scalars=[0.5, 0.1, 1.0],  # X-ray wants >64 tokens -> capped at 64, remainder goes to RGB (64)
        target_k=128,
    )
    assert quotas_capped == [64, 64, 0]

    # Single-modality SLAKE CT/MRI (MODALITY_OTHER = 2) gets 100% of budget cleanly
    quotas_vqa_ct = HEMFBridge._allocate_modality_quotas(
        capacities=[0, 0, 144],
        u_scalars=[1.0, 1.0, 0.4],
        target_k=128,
    )
    assert quotas_vqa_ct == [0, 0, 128]


def test_uncertainty_gated_belief_token_suppresses_vacuous_noise() -> None:
    torch.manual_seed(17)
    C, P = 6, 16
    bridge = HEMFBridge(
        vision_dim=32,
        llm_dim=64,
        embed_weight=torch.randn(128, 64) * 0.03,
        num_classes=C,
        grid_size=4,
        token_budget=32,
    )
    # Set uncertainty_token_mlp to zero and projector to identity-like so we isolate z_belief in z_u
    for p in bridge.uncertainty_token_mlp.parameters():
        nn.init.zeros_(p)

    # Make belief_token_mlp_beta bias non-zero so even when b_pat ~= 0, un-gated z_belief would be large
    with torch.no_grad():
        bridge.belief_token_mlp_beta[-1].bias.fill_(5.0)

    captured_z_u: list[torch.Tensor] = []
    hook = bridge.projector.register_forward_pre_hook(
        lambda _mod, inp: captured_z_u.append(inp[0][:, 0, :].detach().clone())
    )
    try:
        # Case A: Near-vacuous input (u_pat ~= 1.0) -> gate (1 - u_pat) ~= 0 suppresses z_belief
        raw_vac = -30.0
        bridge.global_beta_head = _ConstHead(torch.full((1, 1, 2 * C), raw_vac))
        bridge.local_beta_head = _ConstHead(torch.full((1, 1, P, 2 * C), raw_vac))
        out_vac = bridge(torch.zeros(1, 1, 32), torch.zeros(1, 1, P, 32), task="multilabel")
        assert out_vac.u_patient_scalar is not None
        assert out_vac.u_patient_scalar.item() > 0.999

        # Case B: Confident input (class 0 positive, classes 1..5 negative -> u_pat < 0.2)
        raw_conf = 10.0 * math.atanh(9.0 / 10.0)
        conf_glob = torch.full((1, 1, 2 * C), raw_vac)
        conf_glob[0, 0, 0] = raw_conf
        conf_glob[0, 0, C + 1 :] = raw_conf
        conf_loc = torch.full((1, 1, P, 2 * C), raw_vac)
        conf_loc[0, 0, :, 0] = raw_conf
        conf_loc[0, 0, :, C + 1 :] = raw_conf
        bridge.global_beta_head = _ConstHead(conf_glob)
        bridge.local_beta_head = _ConstHead(conf_loc)
        out_conf = bridge(torch.zeros(1, 1, 32), torch.zeros(1, 1, P, 32), task="multilabel")
        assert out_conf.u_patient_scalar is not None
        assert out_conf.u_patient_scalar.item() < 0.20

        # Pre-projector z_u norm is near 0 under vacuous gate and >4.0 under confident gate
        z_u_vac_norm = captured_z_u[0].abs().mean().item()
        z_u_conf_norm = captured_z_u[1].abs().mean().item()
        assert z_u_vac_norm < 1e-4
        assert z_u_conf_norm > 4.0
    finally:
        hook.remove()


def test_dynamic_vocab_head_dims_and_checkpoint_arch_inference(tmp_path) -> None:
    import json

    from med_vlm.evaluation.inference import _infer_arch_from_checkpoint
    from med_vlm.training.trainer import resolve_vocab_head_dims

    vocab_14 = tmp_path / "chest14_vocab.json"
    vocab_14.write_text(json.dumps({"labels": [f"disease_{i}" for i in range(14)]}), encoding="utf-8")
    nc, nk = resolve_vocab_head_dims(str(vocab_14), task_type="multilabel")
    assert (nc, nk) == (14, 64)

    vocab_48 = tmp_path / "vqa_concepts.json"
    vocab_48.write_text(json.dumps([f"concept_{i}" for i in range(48)]), encoding="utf-8")
    nc_vqa, nk_vqa = resolve_vocab_head_dims(str(vocab_48), task_type="dirichlet")
    assert (nc_vqa, nk_vqa) == (121, 48)

    # Checkpoint inference recovers custom grid_size, num_classes, and num_concepts
    ckpt_path = tmp_path / "custom_ckpt.pt"
    torch.save(
        {
            "trainable_state_dict": {
                "hemf_bridge.spatial_pos_embed": torch.zeros(1, 1, 64, 32),
                "hemf_bridge.global_beta_head.3.weight": torch.zeros(2 * 14, 32),
                "hemf_bridge.global_dir_head.3.weight": torch.zeros(48, 32),
            }
        },
        ckpt_path,
    )
    assert _infer_arch_from_checkpoint(ckpt_path) == (8, 14, 48)
