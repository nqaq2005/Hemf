"""Spatial Vision Aggregator (Cambrian-1 Eq. 1) & Heterogeneous Vision Encoder wrapper.

Fuses multi-encoder 2D feature maps (e.g. SigLIP2 ViT + ConvNeXt-L CNN) onto a
compact L x L spatial token grid via spatially-localized sub-grid cross-attention.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _build_1d_sincos_pos_embed(positions: Tensor, dim: int) -> Tensor:
    """Build 1D sinusoidal positional embeddings of shape [N, dim] in float32."""
    half = dim // 2
    if half > 0:
        omega = torch.arange(half, dtype=torch.float32) / float(half)
        omega = 1.0 / (10000.0 ** omega)
        angles = torch.outer(positions.to(dtype=torch.float32), omega)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    else:
        emb = torch.empty((positions.shape[0], 0), dtype=torch.float32)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def _build_2d_sincos_pos_embed(grid_size: int, dim: int) -> Tensor:
    """Build 2D sinusoidal positional embeddings of shape [1, grid_size * grid_size, dim]."""
    grid_y = torch.arange(grid_size, dtype=torch.float32)
    grid_x = torch.arange(grid_size, dtype=torch.float32)
    mesh_y, mesh_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
    dim_y = dim // 2
    dim_x = dim - dim_y
    emb_y = _build_1d_sincos_pos_embed(mesh_y.reshape(-1), dim_y)
    emb_x = _build_1d_sincos_pos_embed(mesh_x.reshape(-1), dim_x)
    pos_embed = torch.cat([emb_y, emb_x], dim=-1)
    return pos_embed.unsqueeze(0)


def _fuse_multiscale_cnn_feats(feats: List[Tensor]) -> Tensor:
    """Fuse stride-16 (feats[-2]) and upsampled stride-32 (feats[-1]) CNN feature maps."""
    if not feats:
        raise ValueError("feats must contain at least one feature map")
    if len(feats) == 1:
        return feats[-1]
    stride16 = feats[-2]
    stride32 = feats[-1]
    up_last = F.interpolate(
        stride32,
        size=stride16.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    return torch.cat([stride16, up_last], dim=1)


class _LocalCrossAttentionBlock(nn.Module):
    """Single layer of Cambrian-1 Eq. 1 spatially-localized sub-grid cross-attention + FFN."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.norm_ffn = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, queries: Tensor, kv_local: Tensor) -> Tuple[Tensor, Tensor]:
        """Attend each spatial query to its local sub-grid tokens across all encoders.

        Args:
            queries: [B, P, D] where P = L * L.
            kv_local: [B, P, K_loc, D] local sub-grid tokens from all encoders.

        Returns:
            (updated_queries [B, P, D], mean_attn_weights [B, P, K_loc]).
        """
        B, P, D = queries.shape
        K_loc = kv_local.shape[2]
        H = self.num_heads
        Dh = self.head_dim

        q = self.q_proj(self.norm_q(queries)).view(B, P, 1, H, Dh).permute(0, 1, 3, 2, 4)
        kv_norm = self.norm_kv(kv_local)
        k = self.k_proj(kv_norm).view(B, P, K_loc, H, Dh).permute(0, 1, 3, 2, 4)
        v = self.v_proj(kv_norm).view(B, P, K_loc, H, Dh).permute(0, 1, 3, 2, 4)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, P, H, 1, K_loc]
        attn = F.softmax(attn_logits, dim=-1)

        out = torch.matmul(attn, v)  # [B, P, H, 1, Dh]
        out = out.squeeze(3).reshape(B, P, D)
        queries = queries + self.out_proj(out)
        queries = queries + self.ffn(self.norm_ffn(queries))

        # Average attention across heads -> [B, P, K_loc]
        mean_attn = attn.squeeze(3).mean(dim=2)
        return queries, mean_attn


class SpatialVisionAggregator(nn.Module):
    """Cambrian-1 Eq. 1 sub-grid spatial cross-attention aggregator.

    Fuses a list of 2D encoder feature maps (each [B, D, H_m, W_m]) onto a
    compact grid_size x grid_size spatial token grid.
    """

    def __init__(
        self,
        dim: int,
        grid_size: int = 8,
        num_heads: int = 8,
        depth: int = 2,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.grid_size = grid_size
        self.num_tokens = grid_size * grid_size
        self.num_heads = num_heads
        self.depth = depth

        self.latent_queries = nn.Parameter(
            torch.randn(1, self.num_tokens, dim) * (1.0 / math.sqrt(dim))
        )
        self.register_buffer("pos_embed", _build_2d_sincos_pos_embed(grid_size, dim))
        self.blocks = nn.ModuleList(
            [_LocalCrossAttentionBlock(dim=dim, num_heads=num_heads) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(dim)

    def _extract_subgrid_tokens(self, feat: Tensor) -> Tensor:
        """Partition a 2D feature map [B, D, H, W] into [B, L*L, s*s, D] sub-grids."""
        B, D, H, W = feat.shape
        L = self.grid_size
        s = max(1, min(4, H // L, W // L))
        target_hw = L * s
        if H != target_hw or W != target_hw:
            feat = F.adaptive_avg_pool2d(feat, (target_hw, target_hw))
        # [B, D, L, s, L, s] -> [B, L, L, s, s, D] -> [B, L*L, s*s, D]
        feat = feat.view(B, D, L, s, L, s)
        feat = feat.permute(0, 2, 4, 3, 5, 1).contiguous()
        return feat.view(B, L * L, s * s, D)

    def forward(self, encoder_feats: List[Tensor]) -> Tuple[Tensor, Tensor]:
        """Fuse multi-encoder 2D feature maps onto the compact spatial grid.

        Args:
            encoder_feats: Non-empty list of 2D feature maps, each [B, D, H_m, W_m].

        Returns:
            spatial_tokens: [B, L*L, D]
            encoder_weights: [B, L*L, num_encoders] (probabilities summing to 1 per token).
        """
        if not encoder_feats:
            raise ValueError("encoder_feats must contain at least one feature map")

        B = encoder_feats[0].shape[0]
        local_chunks: List[Tensor] = []
        slices: List[Tuple[int, int]] = []
        offset = 0
        for feat in encoder_feats:
            sub = self._extract_subgrid_tokens(feat)  # [B, L*L, s_m^2, D]
            k_m = sub.shape[2]
            local_chunks.append(sub)
            slices.append((offset, offset + k_m))
            offset += k_m

        kv_local = torch.cat(local_chunks, dim=2)  # [B, L*L, K_loc, D]
        queries = (
            self.latent_queries + self.pos_embed.to(dtype=self.latent_queries.dtype)
        ).expand(B, -1, -1)

        last_attn: Optional[Tensor] = None
        for block in self.blocks:
            queries, last_attn = block(queries, kv_local)

        spatial_tokens = self.final_norm(queries)

        assert last_attn is not None
        enc_weights = torch.stack(
            [last_attn[:, :, start:end].mean(dim=-1) for start, end in slices],
            dim=-1,
        )  # [B, L*L, num_encoders]
        enc_weights = enc_weights / enc_weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return spatial_tokens, enc_weights


class _StubViTEncoder(nn.Module):
    """Lightweight patchify conv stub mimicking a ViT 2D feature grid."""

    def __init__(self, out_channels: int = 128) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.net = nn.Sequential(
            nn.Conv2d(3, out_channels, kernel_size=8, stride=8),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class _StubCNNEncoder(nn.Module):
    """Lightweight multi-stride conv stub mimicking a ConvNeXt 2D feature grid."""

    def __init__(self, out_channels: int = 128) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.net = nn.Sequential(
            nn.Conv2d(3, out_channels // 2, kernel_size=4, stride=4),
            nn.GELU(),
            nn.Conv2d(out_channels // 2, out_channels, kernel_size=4, stride=4),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class HeterogeneousVisionSVA(nn.Module):
    """Heterogeneous Vision Encoder (SigLIP2 ViT + ConvNeXt-L CNN) + SpatialVisionAggregator.

    Supports lazy loading of real backbones when use_stub=False, and fast lightweight
    stub encoders when use_stub=True for CPU unit testing.
    """

    def __init__(
        self,
        vit_name: str = "google/siglip2-so400m-patch14-384",
        cnn_name: str = "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384",
        out_dim: int = 768,
        grid_size: int = 8,
        mode: str = "vit_cnn",
        use_stub: bool = False,
        num_heads: int = 8,
        depth: int = 2,
    ) -> None:
        super().__init__()
        if mode not in ("vit_cnn", "vit_only", "cnn_only"):
            raise ValueError(f"Unsupported mode: {mode}. Expected vit_cnn, vit_only, or cnn_only.")

        self.vit_name = vit_name
        self.cnn_name = cnn_name
        self.out_dim = out_dim
        self.grid_size = grid_size
        self.mode = mode
        self.use_stub = use_stub

        self.use_vit = mode in ("vit_cnn", "vit_only")
        self.use_cnn = mode in ("vit_cnn", "cnn_only")

        self.vit_encoder: Optional[nn.Module] = None
        self.cnn_encoder: Optional[nn.Module] = None
        self.vit_proj: Optional[nn.Conv2d] = None
        self.cnn_proj: Optional[nn.Conv2d] = None

        if use_stub:
            stub_dim = min(128, out_dim)
            if self.use_vit:
                self.vit_encoder = _StubViTEncoder(out_channels=stub_dim)
                self.vit_proj = nn.Conv2d(stub_dim, out_dim, kernel_size=1)
            if self.use_cnn:
                self.cnn_encoder = _StubCNNEncoder(out_channels=stub_dim)
                self.cnn_proj = nn.Conv2d(stub_dim, out_dim, kernel_size=1)

        eff_heads = num_heads if out_dim % num_heads == 0 else math.gcd(out_dim, num_heads)
        self.sva = SpatialVisionAggregator(
            dim=out_dim,
            grid_size=grid_size,
            num_heads=max(1, eff_heads),
            depth=depth,
        )
        self.global_proj = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, out_dim),
        )

    def train(self, mode: bool = True) -> "HeterogeneousVisionSVA":
        super().train(mode)
        if mode:
            for backbone in (self.vit_encoder, self.cnn_encoder):
                if backbone is not None and not any(p.requires_grad for p in backbone.parameters()):
                    backbone.eval()
        return self

    @staticmethod
    def _is_offline_env() -> bool:
        return any(
            os.environ.get(k, "").strip().lower() in ("1", "true", "yes")
            for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
        )

    @staticmethod
    def _load_timm_cnn(cnn_name: str) -> nn.Module:
        """Load timm CNN feature extractor supporting offline local folders and checkpoints."""
        import timm

        if "::" in cnn_name:
            arch, weight_path = cnn_name.split("::", 1)
            return timm.create_model(
                arch.strip(),
                pretrained=True,
                features_only=True,
                pretrained_cfg_overlay={"file": weight_path.strip()},
            )

        local_dir: Optional[Path] = None
        if cnn_name.startswith("local-dir:"):
            local_dir = Path(cnn_name[len("local-dir:") :])
        elif ":" not in cnn_name and Path(cnn_name).is_dir():
            local_dir = Path(cnn_name)

        if local_dir is not None:
            try:
                return timm.create_model(
                    f"local-dir:{local_dir}",
                    pretrained=True,
                    features_only=True,
                )
            except (ValueError, RuntimeError):
                cfg_file = local_dir / "config.json"
                arch = local_dir.name
                if cfg_file.is_file():
                    with cfg_file.open("r", encoding="utf-8") as f:
                        meta = json.load(f)
                    arch = str(meta.get("architecture") or arch)
                weight_candidates = [
                    local_dir / "model.safetensors",
                    local_dir / "pytorch_model.bin",
                    *sorted(local_dir.glob("*.safetensors")),
                    *sorted(local_dir.glob("*.bin")),
                    *sorted(local_dir.glob("*.pth")),
                ]
                weight_file = next((p for p in weight_candidates if p.is_file()), None)
                if weight_file is None:
                    raise FileNotFoundError(
                        f"No model weight file (.safetensors/.bin/.pth) found in local CNN directory: {local_dir}"
                    )
                return timm.create_model(
                    arch,
                    pretrained=True,
                    features_only=True,
                    pretrained_cfg_overlay={"file": str(weight_file)},
                )

        return timm.create_model(cnn_name, pretrained=True, features_only=True)

    def _ensure_backbones_loaded(
        self,
        device: torch.device,
        dtype: torch.dtype,
        freeze_backbones: bool = True,
    ) -> None:
        """Load SigLIP2 and/or ConvNeXt-L backbones when use_stub=False."""
        if self.use_stub:
            return
        if self.use_vit and self.vit_encoder is None:
            from transformers import AutoModel

            vit_kwargs = (
                {"local_files_only": True}
                if (self._is_offline_env() or Path(self.vit_name).exists())
                else {}
            )
            model = AutoModel.from_pretrained(self.vit_name, **vit_kwargs)
            vision_model = getattr(model, "vision_model", model)
            if freeze_backbones:
                for p in vision_model.parameters():
                    p.requires_grad = False
                vision_model.eval()
            self.vit_encoder = vision_model.to(device=device, dtype=dtype)
            hidden_size = getattr(vision_model.config, "hidden_size", 1152)
            self.vit_proj = nn.Conv2d(hidden_size, self.out_dim, kernel_size=1).to(
                device=device, dtype=torch.float32
            )
        if self.use_cnn and self.cnn_encoder is None:
            cnn = self._load_timm_cnn(self.cnn_name)
            if freeze_backbones:
                for p in cnn.parameters():
                    p.requires_grad = False
                cnn.eval()
            self.cnn_encoder = cnn.to(device=device, dtype=dtype)
            channels = cnn.feature_info.channels()
            cnn_channels = sum(channels[-2:]) if len(channels) >= 2 else channels[-1]
            self.cnn_proj = nn.Conv2d(cnn_channels, self.out_dim, kernel_size=1).to(
                device=device, dtype=torch.float32
            )

    def _encode_vit(self, x: Tensor) -> Tensor:
        assert self.vit_encoder is not None and self.vit_proj is not None
        enc_param = next(self.vit_encoder.parameters())
        x = x.to(device=enc_param.device, dtype=enc_param.dtype)
        vit_trainable = any(p.requires_grad for p in self.vit_encoder.parameters())
        with torch.set_grad_enabled(vit_trainable):
            if self.use_stub:
                feat = self.vit_encoder(x)
            else:
                expected_size = getattr(getattr(self.vit_encoder, "config", None), "image_size", None)
                if isinstance(expected_size, int) and (x.shape[-2] != expected_size or x.shape[-1] != expected_size):
                    x = F.interpolate(
                        x, size=(expected_size, expected_size), mode="bilinear", align_corners=False
                    )
                out = self.vit_encoder(pixel_values=x)
                tokens = out.last_hidden_state  # [BN, S, C]
                BN, S, C = tokens.shape
                side = int(math.isqrt(S))
                if side * side != S:
                    # Drop CLS token if present
                    tokens = tokens[:, 1:, :]
                    side = int(math.isqrt(tokens.shape[1]))
                feat = tokens.transpose(1, 2).reshape(BN, C, side, side)
        proj_param = next(self.vit_proj.parameters())
        return self.vit_proj(feat.to(dtype=proj_param.dtype))

    _fuse_multiscale_cnn_feats = staticmethod(_fuse_multiscale_cnn_feats)

    def _encode_cnn(self, x: Tensor) -> Tensor:
        assert self.cnn_encoder is not None and self.cnn_proj is not None
        enc_param = next(self.cnn_encoder.parameters())
        x = x.to(device=enc_param.device, dtype=enc_param.dtype)
        cnn_trainable = any(p.requires_grad for p in self.cnn_encoder.parameters())
        with torch.set_grad_enabled(cnn_trainable):
            if self.use_stub:
                feat = self.cnn_encoder(x)
            else:
                feats = self.cnn_encoder(x)
                feat = _fuse_multiscale_cnn_feats(feats)
        proj_param = next(self.cnn_proj.parameters())
        return self.cnn_proj(feat.to(dtype=proj_param.dtype))

    def _encode_flat(self, flat_imgs: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Encode a flat batch [M, C, H, W] through enabled branches, SVA, and global_proj."""
        encoder_feats: List[Tensor] = []
        global_pools: List[Tensor] = []

        if self.use_vit:
            v_feat = self._encode_vit(flat_imgs)
            encoder_feats.append(v_feat)
            global_pools.append(v_feat.mean(dim=(-2, -1)))

        if self.use_cnn:
            c_feat = self._encode_cnn(flat_imgs)
            encoder_feats.append(c_feat)
            global_pools.append(c_feat.mean(dim=(-2, -1)))

        spatial_flat, weights_flat = self.sva(encoder_feats)
        global_flat = self.global_proj(torch.stack(global_pools, dim=0).mean(dim=0))
        return global_flat, spatial_flat, weights_flat

    def forward(
        self,
        images: Tensor,
        image_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Encode multi-view images into global tokens and SVA spatial tokens.

        Args:
            images: [B, N, C, H, W] or [B, C, H, W].
            image_mask: Optional boolean/binary mask [B, N] (or [B]) indicating valid views.
                When provided and some views are padded (False), only valid views are
                packed and passed through the vision encoders and SVA.

        Returns:
            global_tokens: [B, N, out_dim]
            spatial_tokens: [B, N, L*L, out_dim]
            encoder_weights: [B, N, L*L, num_encoders]
        """
        if images.ndim == 4:
            images = images.unsqueeze(1)
        B, N, C, H, W = images.shape
        self._ensure_backbones_loaded(images.device, images.dtype)

        flat_imgs = images.reshape(B * N, C, H, W)
        L2 = self.grid_size * self.grid_size
        num_enc = int(self.use_vit) + int(self.use_cnn)

        if image_mask is not None:
            flat_mask = image_mask.reshape(B * N).to(dtype=torch.bool, device=images.device)
            if not flat_mask.all():
                valid_imgs = flat_imgs[flat_mask]
                if valid_imgs.shape[0] == 0:
                    ref_param = next(self.global_proj.parameters())
                    out_dtype, out_device = ref_param.dtype, ref_param.device
                    return (
                        torch.zeros((B, N, self.out_dim), dtype=out_dtype, device=out_device),
                        torch.zeros((B, N, L2, self.out_dim), dtype=out_dtype, device=out_device),
                        torch.zeros((B, N, L2, num_enc), dtype=out_dtype, device=out_device),
                    )

                valid_global, valid_spatial, valid_weights = self._encode_flat(valid_imgs)
                out_device = valid_global.device
                scatter_mask = flat_mask.to(device=out_device)

                global_flat = torch.zeros(
                    (B * N, self.out_dim), dtype=valid_global.dtype, device=out_device
                )
                spatial_flat = torch.zeros(
                    (B * N, L2, self.out_dim), dtype=valid_spatial.dtype, device=out_device
                )
                weights_flat = torch.zeros(
                    (B * N, L2, num_enc), dtype=valid_weights.dtype, device=out_device
                )
                global_flat[scatter_mask] = valid_global
                spatial_flat[scatter_mask] = valid_spatial
                weights_flat[scatter_mask] = valid_weights

                return (
                    global_flat.view(B, N, self.out_dim),
                    spatial_flat.view(B, N, L2, self.out_dim),
                    weights_flat.view(B, N, L2, num_enc),
                )

        global_flat, spatial_flat, weights_flat = self._encode_flat(flat_imgs)
        global_tokens = global_flat.view(B, N, self.out_dim)
        spatial_tokens = spatial_flat.view(B, N, L2, self.out_dim)
        encoder_weights = weights_flat.view(B, N, L2, num_enc)
        return global_tokens, spatial_tokens, encoder_weights
