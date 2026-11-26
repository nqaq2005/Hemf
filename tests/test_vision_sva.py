"""Unit tests for SpatialVisionAggregator and HeterogeneousVisionSVA."""

from __future__ import annotations

import pytest
import torch

from med_vlm.models.vision_sva import (
    HeterogeneousVisionSVA,
    SpatialVisionAggregator,
    _build_2d_sincos_pos_embed,
    _fuse_multiscale_cnn_feats,
)


def test_sva_pos_embed_is_non_trainable_2d_sincos_buffer() -> None:
    """pos_embed must be a non-trainable buffer with distinct 2D cell vectors; latent_queries trainable."""
    grid_size = 6
    dim = 64
    sva = SpatialVisionAggregator(dim=dim, grid_size=grid_size, num_heads=8, depth=2)

    buffers = dict(sva.named_buffers())
    params = dict(sva.named_parameters())

    assert "pos_embed" in buffers
    assert "pos_embed" not in params
    assert not sva.pos_embed.requires_grad
    assert sva.pos_embed.shape == (1, grid_size * grid_size, dim)
    assert sva.pos_embed.dtype == torch.float32

    assert "latent_queries" in params
    assert sva.latent_queries.requires_grad

    # Every 2D grid cell must have a distinct positional embedding vector
    vecs = sva.pos_embed.squeeze(0)  # [36, 64]
    pairwise_dists = torch.cdist(vecs, vecs)
    eye_mask = torch.eye(grid_size * grid_size, dtype=torch.bool)
    off_diag_min = pairwise_dists.masked_fill(eye_mask, float("inf")).min().item()
    assert off_diag_min > 1e-3

    # Helper directly produces expected shape and float32 dtype
    direct = _build_2d_sincos_pos_embed(grid_size=4, dim=32)
    assert direct.shape == (1, 16, 32)
    assert direct.dtype == torch.float32


def test_sva_unbiased_encoder_weights_for_mismatched_key_counts() -> None:
    """Mismatched 24x24 (16 keys/cell) vs 12x12 (4 keys/cell) must yield [0.5, 0.5] under uniform attn."""
    torch.manual_seed(0)
    B, D, L = 2, 64, 6
    sva = SpatialVisionAggregator(dim=D, grid_size=L, num_heads=8, depth=2)

    # Zero out Q/K projections in the final block so attention logits are identically zero (uniform attention)
    last_block = sva.blocks[-1]
    with torch.no_grad():
        last_block.q_proj.weight.zero_()
        last_block.q_proj.bias.zero_()
        last_block.k_proj.weight.zero_()
        last_block.k_proj.bias.zero_()

    # 24x24 -> 4x4 = 16 keys per cell; 12x12 -> 2x2 = 4 keys per cell
    vit_feat = torch.randn(B, D, 24, 24)
    cnn_feat = torch.randn(B, D, 12, 12)

    spatial_tokens, enc_weights = sva([vit_feat, cnn_feat])

    assert spatial_tokens.shape == (B, L * L, D)
    assert enc_weights.shape == (B, L * L, 2)
    # Must be exactly [0.5, 0.5] rather than 80:20 key-count bias
    expected = torch.full_like(enc_weights, 0.5)
    assert torch.allclose(enc_weights, expected, atol=1e-5)


def test_sva_pos_embed_casts_to_query_dtype() -> None:
    """Forward pass casts float32 pos_embed buffer cleanly to latent_queries dtype (e.g. bfloat16)."""
    sva = SpatialVisionAggregator(dim=32, grid_size=4, num_heads=4, depth=1).to(dtype=torch.bfloat16)
    f1 = torch.randn(1, 32, 16, 16, dtype=torch.bfloat16)
    f2 = torch.randn(1, 32, 8, 8, dtype=torch.bfloat16)
    tokens, weights = sva([f1, f2])
    assert tokens.dtype == torch.bfloat16
    assert tokens.shape == (1, 16, 32)
    assert weights.shape == (1, 16, 2)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 16, dtype=weights.dtype), atol=1e-2)


def test_fuse_multiscale_cnn_feats_fuses_stride16_and_stride32() -> None:
    """_fuse_multiscale_cnn_feats upsamples stride-32 (12x12) to stride-16 (24x24) and concats channels."""
    B = 2
    s4 = torch.randn(B, 192, 96, 96)
    s8 = torch.randn(B, 384, 48, 48)
    s16 = torch.randn(B, 768, 24, 24)
    s32 = torch.randn(B, 1536, 12, 12)

    fused = _fuse_multiscale_cnn_feats([s4, s8, s16, s32])
    assert fused.shape == (B, 768 + 1536, 24, 24)
    # First 768 channels must match stride-16 map exactly
    assert torch.equal(fused[:, :768], s16)

    # Also accessible as staticmethod on HeterogeneousVisionSVA
    fused_2 = HeterogeneousVisionSVA._fuse_multiscale_cnn_feats([s16, s32])
    assert torch.equal(fused_2, fused)


def test_fuse_multiscale_cnn_feats_single_and_empty() -> None:
    """Single-element feature list returns that tensor unchanged; empty list raises ValueError."""
    single = torch.randn(2, 512, 12, 12)
    out = _fuse_multiscale_cnn_feats([single])
    assert out is single

    with pytest.raises(ValueError):
        _fuse_multiscale_cnn_feats([])


@pytest.mark.parametrize(
    ("mode", "expected_num_encoders"),
    [
        ("vit_cnn", 2),
        ("vit_only", 1),
        ("cnn_only", 1),
    ],
)
def test_heterogeneous_vision_sva_stub_modes_forward_and_backward(
    mode: str, expected_num_encoders: int
) -> None:
    """HeterogeneousVisionSVA stub modes support forward + backward with expected shapes."""
    B, N, H, W = 2, 3, 64, 64
    out_dim = 64
    grid_size = 4

    model = HeterogeneousVisionSVA(
        out_dim=out_dim,
        grid_size=grid_size,
        mode=mode,
        use_stub=True,
        num_heads=4,
        depth=2,
    )
    images = torch.randn(B, N, 3, H, W)
    global_tokens, spatial_tokens, encoder_weights = model(images)

    assert global_tokens.shape == (B, N, out_dim)
    assert spatial_tokens.shape == (B, N, grid_size * grid_size, out_dim)
    assert encoder_weights.shape == (B, N, grid_size * grid_size, expected_num_encoders)
    assert torch.allclose(
        encoder_weights.sum(dim=-1),
        torch.ones(B, N, grid_size * grid_size),
        atol=1e-5,
    )

    loss = global_tokens.mean() + spatial_tokens.mean()
    loss.backward()

    assert model.sva.latent_queries.grad is not None
    assert model.sva.pos_embed.grad is None
    assert model.global_proj[1].weight.grad is not None

    # 4D single-view input [B, C, H, W] should expand to N=1
    single_view = torch.randn(B, 3, H, W)
    g4, s4, w4 = model(single_view)
    assert g4.shape == (B, 1, out_dim)
    assert s4.shape == (B, 1, grid_size * grid_size, out_dim)
    assert w4.shape == (B, 1, grid_size * grid_size, expected_num_encoders)


def test_heterogeneous_vision_sva_valid_image_packing() -> None:
    """image_mask packs only valid views through encoders while matching unmasked valid outputs."""
    torch.manual_seed(7)
    B, N, H, W = 2, 4, 64, 64
    out_dim = 64
    grid_size = 4

    model = HeterogeneousVisionSVA(
        out_dim=out_dim,
        grid_size=grid_size,
        mode="vit_cnn",
        use_stub=True,
        num_heads=4,
        depth=2,
    )
    model.eval()

    vit_batch_sizes: list[int] = []
    cnn_batch_sizes: list[int] = []
    assert model.vit_encoder is not None and model.cnn_encoder is not None
    h_vit = model.vit_encoder.register_forward_hook(
        lambda _mod, inp, _out: vit_batch_sizes.append(int(inp[0].shape[0]))
    )
    h_cnn = model.cnn_encoder.register_forward_hook(
        lambda _mod, inp, _out: cnn_batch_sizes.append(int(inp[0].shape[0]))
    )

    try:
        images = torch.randn(B, N, 3, H, W)
        mask = torch.tensor(
            [[True, True, False, True], [True, False, False, True]],
            dtype=torch.bool,
        )
        m_valid = int(mask.sum().item())
        assert m_valid == 5

        with torch.no_grad():
            g_full, s_full, w_full = model(images)
        assert vit_batch_sizes == [B * N]
        assert cnn_batch_sizes == [B * N]

        vit_batch_sizes.clear()
        cnn_batch_sizes.clear()

        g_packed, s_packed, w_packed = model(images, image_mask=mask)
        assert vit_batch_sizes == [m_valid]
        assert cnn_batch_sizes == [m_valid]

        assert g_packed.shape == g_full.shape
        assert s_packed.shape == s_full.shape
        assert w_packed.shape == w_full.shape

        # Valid positions match unmasked forward identically
        assert torch.allclose(g_packed[mask], g_full[mask], atol=1e-5)
        assert torch.allclose(s_packed[mask], s_full[mask], atol=1e-5)
        assert torch.allclose(w_packed[mask], w_full[mask], atol=1e-5)

        # Padded positions are strictly zero
        assert torch.equal(g_packed[~mask], torch.zeros_like(g_packed[~mask]))
        assert torch.equal(s_packed[~mask], torch.zeros_like(s_packed[~mask]))
        assert torch.equal(w_packed[~mask], torch.zeros_like(w_packed[~mask]))

        # Backward pass through packed scatter works cleanly
        loss = g_packed.sum() + s_packed.sum()
        loss.backward()
        assert model.sva.latent_queries.grad is not None
        assert torch.isfinite(model.sva.latent_queries.grad).all()

        # All-False mask skips encoders completely and returns properly shaped zeros
        vit_batch_sizes.clear()
        cnn_batch_sizes.clear()
        empty_mask = torch.zeros((B, N), dtype=torch.bool)
        with torch.no_grad():
            g_zero, s_zero, w_zero = model(images, image_mask=empty_mask)
        assert vit_batch_sizes == []
        assert cnn_batch_sizes == []
        assert g_zero.shape == (B, N, out_dim)
        assert s_zero.shape == (B, N, grid_size * grid_size, out_dim)
        assert w_zero.shape == (B, N, grid_size * grid_size, 2)
        assert torch.equal(g_zero, torch.zeros_like(g_zero))
        assert torch.equal(s_zero, torch.zeros_like(s_zero))
        assert torch.equal(w_zero, torch.zeros_like(w_zero))
    finally:
        h_vit.remove()
        h_cnn.remove()


def test_hemf_llm_encode_vision_dual_branch_valid_image_packing() -> None:
    """HEMFMedLLM._encode_vision with dual vit/cnn tensors + image_mask skips padded views."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from med_vlm.models.hemf_llm import HEMFConfig, HEMFMedLLM

    torch.manual_seed(11)
    qwen_cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    llm = Qwen2ForCausalLM(qwen_cfg)
    cfg = HEMFConfig(
        backbone_mode="pure_llm",
        vision_dim=64,
        grid_size=4,
        num_classes=4,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(cfg, llm=llm)
    model.eval()

    assert model.vision_encoder is not None
    assert model.vision_encoder.vit_encoder is not None
    assert model.vision_encoder.cnn_encoder is not None

    vit_batch_sizes: list[int] = []
    cnn_batch_sizes: list[int] = []
    h_vit = model.vision_encoder.vit_encoder.register_forward_hook(
        lambda _mod, inp, _out: vit_batch_sizes.append(int(inp[0].shape[0]))
    )
    h_cnn = model.vision_encoder.cnn_encoder.register_forward_hook(
        lambda _mod, inp, _out: cnn_batch_sizes.append(int(inp[0].shape[0]))
    )

    try:
        B, N = 2, 3
        vit_pixels = torch.randn(B, N, 3, 32, 32)
        cnn_pixels = torch.randn(B, N, 3, 32, 32)
        mask = torch.tensor([[True, False, True], [False, True, False]], dtype=torch.bool)
        m_valid = int(mask.sum().item())
        assert m_valid == 3

        with torch.no_grad():
            g_full, s_full, w_full = model._encode_vision(vit_pixels, cnn_pixels)
        assert vit_batch_sizes == [B * N]
        assert cnn_batch_sizes == [B * N]

        vit_batch_sizes.clear()
        cnn_batch_sizes.clear()

        with torch.no_grad():
            g_packed, s_packed, w_packed = model._encode_vision(
                vit_pixels, cnn_pixels, image_mask=mask
            )
        assert vit_batch_sizes == [m_valid]
        assert cnn_batch_sizes == [m_valid]

        assert torch.allclose(g_packed[mask], g_full[mask], atol=1e-5)
        assert torch.allclose(s_packed[mask], s_full[mask], atol=1e-5)
        assert torch.allclose(w_packed[mask], w_full[mask], atol=1e-5)
        assert torch.equal(g_packed[~mask], torch.zeros_like(g_packed[~mask]))
        assert torch.equal(s_packed[~mask], torch.zeros_like(s_packed[~mask]))
        assert torch.equal(w_packed[~mask], torch.zeros_like(w_packed[~mask]))

        # All-False mask skips both encoders
        vit_batch_sizes.clear()
        cnn_batch_sizes.clear()
        with torch.no_grad():
            g_zero, s_zero, w_zero = model._encode_vision(
                vit_pixels, cnn_pixels, image_mask=torch.zeros((B, N), dtype=torch.bool)
            )
        assert vit_batch_sizes == []
        assert cnn_batch_sizes == []
        assert g_zero.shape == (B, N, 64)
        assert s_zero.shape == (B, N, 16, 64)
        assert w_zero.shape == (B, N, 16, 2)
        assert torch.equal(g_zero, torch.zeros_like(g_zero))
    finally:
        h_vit.remove()
        h_cnn.remove()


def test_hemf_llm_stage2_lora_targets_attention_and_mlp() -> None:
    """configure_training_stage(2, use_lora=True) attaches LoRA to Qwen2.5 attention + MLP projections."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from med_vlm.models.hemf_llm import HEMFConfig, HEMFMedLLM

    qwen_cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    llm = Qwen2ForCausalLM(qwen_cfg)
    cfg = HEMFConfig(
        backbone_mode="pure_llm",
        vision_dim=64,
        grid_size=4,
        num_classes=4,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(cfg, llm=llm)
    model.configure_training_stage(2, use_lora=True, lora_r=8)

    trainable_lora_names = [
        name
        for name, param in model.llm.named_parameters()
        if "lora_" in name and param.requires_grad
    ]
    assert len(trainable_lora_names) > 0

    expected_targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    for target in expected_targets:
        assert any(
            f".{target}." in name for name in trainable_lora_names
        ), f"Expected LoRA adapter on {target}, got: {trainable_lora_names[:10]}"


def test_heterogeneous_vision_sva_keeps_frozen_backbones_in_eval_on_train() -> None:
    """Calling model.train(True) keeps frozen vit/cnn backbones in eval() while trainable modules train."""
    model = HeterogeneousVisionSVA(
        out_dim=64,
        grid_size=4,
        mode="vit_cnn",
        use_stub=True,
        num_heads=4,
        depth=2,
    )
    assert model.vit_encoder is not None and model.cnn_encoder is not None
    assert model.vit_proj is not None and model.cnn_proj is not None

    for p in model.vit_encoder.parameters():
        p.requires_grad = False
    for p in model.cnn_encoder.parameters():
        p.requires_grad = False

    model.train(True)

    assert not model.vit_encoder.training
    assert not model.cnn_encoder.training
    assert model.vit_proj.training
    assert model.cnn_proj.training
    assert model.sva.training
    assert model.global_proj.training

    # Unfreezing one backbone allows it to enter train mode while the other remains eval
    for p in model.vit_encoder.parameters():
        p.requires_grad = True
    model.train(True)

    assert model.vit_encoder.training
    assert not model.cnn_encoder.training
    assert model.vit_proj.training
    assert model.cnn_proj.training
    assert model.sva.training
    assert model.global_proj.training
