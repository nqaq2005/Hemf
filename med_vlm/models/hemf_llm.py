"""3-Way Controlled HEMFMedLLM Backbone & Stage-Wise Training Controller.

Supports three controlled architectural modes:
1. "pure_llm": Pure text LLM (Qwen2.5-3B-Instruct) + HeterogeneousVisionSVA + HEMFBridge.
2. "vlm_decoder_only": Language decoder extracted from Qwen2.5-VL-3B-Instruct (native ViT
   discarded) + identical HeterogeneousVisionSVA + HEMFBridge.
3. "native_vlm": Native Qwen2.5-VL-3B-Instruct baseline for LoRA comparison.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from med_vlm.constants import VALID_BACKBONES
from med_vlm.models.evidential_ops import dirichlet_evidential_loss
from med_vlm.models.hemf_bridge import HEMFBridge, HEMFBridgeOutput
from med_vlm.models.vision_sva import HeterogeneousVisionSVA


@dataclass
class HEMFConfig:
    """Configuration for HEMFMedLLM."""

    backbone_mode: str = "pure_llm"  # "pure_llm" | "vlm_decoder_only" | "native_vlm"
    llm_model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    vlm_model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    vit_name: str = "google/siglip2-so400m-patch14-384"
    cnn_name: str = "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384"
    vision_mode: str = "vit_cnn"
    vision_dim: int = 768
    grid_size: int = 8
    sva_num_heads: int = 8
    sva_depth: int = 2
    num_classes: int = 121
    num_concepts: int = 64
    token_budget: int = 128
    use_stub_vision: bool = False
    torch_dtype: Optional[str] = None


@dataclass
class HEMFMedLLMOutput:
    """Structured forward output from HEMFMedLLM."""

    loss: Optional[Tensor]
    lm_loss: Optional[Tensor]
    edl_loss: Optional[Tensor]
    logits: Tensor
    u_patient: Optional[Tensor] = None
    u_rgb: Optional[Tensor] = None
    u_xray: Optional[Tensor] = None
    conflict: Optional[Tensor] = None
    norm_ratio: Optional[Tensor] = None
    salience_maps: Optional[Tensor] = None
    u_patient_scalar: Optional[Tensor] = None
    encoder_weights: Optional[Tensor] = None

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


class _ExtractedCausalLM(nn.Module):
    """Language-decoder-only CausalLM extracted from a VLM (native ViT discarded).

    Preserves only `language_model` (aliased as `model`) and `lm_head` so PEFT LoRA
    and standard CausalLM forward/generation interfaces work identically to pure LLM.
    """

    def __init__(self, language_model: nn.Module, lm_head: nn.Module, config: Any) -> None:
        super().__init__()
        self.model = language_model
        self.lm_head = lm_head
        self.config = config

    def get_input_embeddings(self) -> nn.Module:
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def gradient_checkpointing_enable(self, *args: Any, **kwargs: Any) -> None:
        if self.config is not None:
            setattr(self.config, "use_cache", False)
        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable(*args, **kwargs)

    def gradient_checkpointing_disable(self) -> None:
        if hasattr(self.model, "gradient_checkpointing_disable"):
            self.model.gradient_checkpointing_disable()

    def enable_input_require_grads(self) -> None:
        if hasattr(self.model, "enable_input_require_grads"):
            self.model.enable_input_require_grads()
            return

        def _make_inputs_require_grad(_module: nn.Module, _inputs: Any, output: Any) -> None:
            if isinstance(output, Tensor):
                output.requires_grad_(True)

        self._require_grads_hook = self.get_input_embeddings().register_forward_hook(
            _make_inputs_require_grad
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {"attention_mask": attention_mask, **kwargs}
        if inputs_embeds is not None:
            out["inputs_embeds"] = inputs_embeds
        else:
            out["input_ids"] = input_ids
        return out

    def forward(
        self,
        input_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> Any:
        from transformers.modeling_outputs import CausalLMOutputWithPast

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        hidden_states = outputs[0] if isinstance(outputs, tuple) else outputs.last_hidden_state
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        past_key_values = getattr(outputs, "past_key_values", None)
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values,
        )


def _is_extracted_causal_lm(module: nn.Module) -> bool:
    """Return True if module is an _ExtractedCausalLM or a PEFT wrapper around one."""
    visited: set[int] = set()
    stack: list[Any] = [module]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in visited:
            continue
        visited.add(id(cur))
        if isinstance(cur, _ExtractedCausalLM):
            return True
        get_base = getattr(cur, "get_base_model", None)
        if callable(get_base):
            try:
                base = get_base()
            except Exception:
                base = None
            if base is not None and id(base) not in visited:
                stack.append(base)
        for attr in ("base_model", "model"):
            child = getattr(cur, attr, None)
            if isinstance(child, nn.Module) and id(child) not in visited:
                stack.append(child)
    return False


def _guard_incompatible_torchao() -> None:
    """Guard PEFT against incompatible preinstalled torchao versions (e.g. Kaggle images)."""
    try:
        import peft.import_utils as piu
    except Exception:
        return
    orig = getattr(piu, "is_torchao_available", None)
    if not callable(orig) or getattr(orig, "_med_vlm_guarded", False):
        return

    def _safe_is_torchao_available(*args: Any, **kwargs: Any) -> bool:
        try:
            return bool(orig(*args, **kwargs))
        except Exception:
            return False

    _safe_is_torchao_available._med_vlm_guarded = True  # type: ignore[attr-defined]
    piu.is_torchao_available = _safe_is_torchao_available  # type: ignore[assignment]
    # Also rebind already-imported `from peft.import_utils import is_torchao_available` references
    # (e.g. `peft.tuners.lora.torchao.is_torchao_available`).
    for mod_name, mod in list(sys.modules.items()):
        if mod is not None and (mod_name == "peft" or mod_name.startswith("peft.")):
            if getattr(mod, "is_torchao_available", None) is orig:
                setattr(mod, "is_torchao_available", _safe_is_torchao_available)


def _resolve_torch_dtype(dtype_name: Optional[str]) -> Optional[torch.dtype]:
    if dtype_name is None:
        return None
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = dtype_name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported torch_dtype: {dtype_name!r}")
    return mapping[key]


def _extract_vlm_decoder(vlm: nn.Module) -> _ExtractedCausalLM:
    """Extract only (language_model, lm_head) from a VLM, discarding its native ViT."""
    if hasattr(vlm, "language_model"):
        language_model = vlm.language_model
    elif hasattr(vlm, "model") and hasattr(vlm.model, "language_model"):
        language_model = vlm.model.language_model
    elif hasattr(vlm, "model"):
        language_model = vlm.model
    else:
        raise ValueError("Cannot locate language_model on provided VLM backbone.")

    if not hasattr(vlm, "lm_head"):
        raise ValueError("Cannot locate lm_head on provided VLM backbone.")
    lm_head = vlm.lm_head

    config = getattr(language_model, "config", None) or getattr(vlm, "config", None)
    return _ExtractedCausalLM(language_model=language_model, lm_head=lm_head, config=config)


class HEMFMedLLM(nn.Module):
    """3-Way Controlled Multimodal Medical LLM with HEMF Bridge."""

    VALID_MODES = VALID_BACKBONES

    def __init__(
        self,
        config: HEMFConfig,
        llm: Optional[nn.Module] = None,
        tokenizer: Optional[Any] = None,
        processor: Optional[Any] = None,
    ) -> None:
        super().__init__()
        if config.backbone_mode not in self.VALID_MODES:
            raise ValueError(
                f"Unsupported backbone_mode: {config.backbone_mode!r}. "
                f"Expected one of {self.VALID_MODES}."
            )
        self.config = config
        self.backbone_mode = config.backbone_mode
        self.tokenizer = tokenizer
        self.processor = processor
        self._lora_applied = False

        dtype = _resolve_torch_dtype(config.torch_dtype)
        offline_env = any(
            os.environ.get(k, "").strip().lower() in ("1", "true", "yes")
            for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
        )
        load_kwargs: dict[str, Any] = {}
        if dtype is not None:
            load_kwargs["torch_dtype"] = dtype

        def _hf_kwargs(model_id: str, with_dtype: bool = False) -> dict[str, Any]:
            kw = dict(load_kwargs) if with_dtype else {}
            if offline_env or Path(model_id).exists():
                kw["local_files_only"] = True
            return kw

        if self.backbone_mode == "pure_llm":
            if llm is None:
                from transformers import AutoModelForCausalLM, AutoTokenizer

                self.llm = AutoModelForCausalLM.from_pretrained(
                    config.llm_model_name, **_hf_kwargs(config.llm_model_name, with_dtype=True)
                )
                if self.tokenizer is None:
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        config.llm_model_name, **_hf_kwargs(config.llm_model_name)
                    )
            else:
                self.llm = llm
        elif self.backbone_mode == "vlm_decoder_only":
            if llm is None:
                from transformers import AutoModelForImageTextToText, AutoTokenizer

                raw_vlm = AutoModelForImageTextToText.from_pretrained(
                    config.vlm_model_name, **_hf_kwargs(config.vlm_model_name, with_dtype=True)
                )
                self.llm = _extract_vlm_decoder(raw_vlm)
                if self.tokenizer is None:
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        config.vlm_model_name, **_hf_kwargs(config.vlm_model_name)
                    )
            else:
                self.llm = _extract_vlm_decoder(llm)
        else:  # native_vlm
            if llm is None:
                from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

                self.llm = AutoModelForImageTextToText.from_pretrained(
                    config.vlm_model_name, **_hf_kwargs(config.vlm_model_name, with_dtype=True)
                )
                if self.processor is None:
                    self.processor = AutoProcessor.from_pretrained(
                        config.vlm_model_name, **_hf_kwargs(config.vlm_model_name)
                    )
                if self.tokenizer is None:
                    self.tokenizer = getattr(self.processor, "tokenizer", None)
                if self.tokenizer is None:
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        config.vlm_model_name, **_hf_kwargs(config.vlm_model_name)
                    )
            else:
                self.llm = llm
                if self.tokenizer is None and self.processor is not None:
                    self.tokenizer = getattr(self.processor, "tokenizer", None)

        self.vision_encoder: Optional[HeterogeneousVisionSVA] = None
        self.hemf_bridge: Optional[HEMFBridge] = None

        if self.backbone_mode in ("pure_llm", "vlm_decoder_only"):
            embed_weight = self.llm.get_input_embeddings().weight
            llm_dim = int(embed_weight.shape[-1])
            self.vision_encoder = HeterogeneousVisionSVA(
                vit_name=config.vit_name,
                cnn_name=config.cnn_name,
                out_dim=config.vision_dim,
                grid_size=config.grid_size,
                mode=config.vision_mode,
                use_stub=config.use_stub_vision,
                num_heads=config.sva_num_heads,
                depth=config.sva_depth,
            )
            self.hemf_bridge = HEMFBridge(
                vision_dim=config.vision_dim,
                llm_dim=llm_dim,
                embed_weight=embed_weight,
                num_classes=config.num_classes,
                num_concepts=config.num_concepts,
                token_budget=config.token_budget,
                grid_size=config.grid_size,
            )

    def _set_vision_and_bridge_grad(self, train_bridge: bool) -> None:
        if self.vision_encoder is not None:
            if not self.vision_encoder.use_stub:
                ref_param = next(self.llm.parameters())
                self.vision_encoder._ensure_backbones_loaded(
                    device=ref_param.device,
                    dtype=ref_param.dtype,
                    freeze_backbones=True,
                )
            # Always keep raw pretrained vision backbones frozen
            for p in self.vision_encoder.parameters():
                p.requires_grad = False
            # SVA and adapter projections follow train_bridge
            for attr in ("vit_proj", "cnn_proj", "sva", "global_proj"):
                submod = getattr(self.vision_encoder, attr, None)
                if submod is not None:
                    for p in submod.parameters():
                        p.requires_grad = train_bridge

        if self.hemf_bridge is not None:
            for p in self.hemf_bridge.parameters():
                p.requires_grad = train_bridge

    def configure_training_stage(
        self,
        stage: int,
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: Optional[int] = None,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[list[str]] = None,
    ) -> None:
        """Configure parameter freezing and LoRA adapters for Stage 1 or Stage 2."""
        if stage not in (1, 2):
            raise ValueError(f"Unsupported training stage: {stage}. Expected 1 or 2.")

        if stage == 1:
            # Stage 1: Freeze LLM decoder and raw vision backbones; train only SVA + HEMFBridge
            # (or native multimodal projector in native_vlm mode)
            for p in self.llm.parameters():
                p.requires_grad = False
            if self.backbone_mode == "native_vlm":
                projector_tokens = ("merger", "multi_modal_projector", "mm_projector")
                matched = False
                for name, p in self.llm.named_parameters():
                    if any(tok in name for tok in projector_tokens):
                        p.requires_grad = True
                        matched = True
                if not matched:
                    for name, p in self.llm.named_parameters():
                        if "visual" in name:
                            p.requires_grad = True
            self._set_vision_and_bridge_grad(train_bridge=True)
            return

        # Stage 2: Train SVA + HEMFBridge + LoRA (or full LLM if use_lora=False)
        self._set_vision_and_bridge_grad(train_bridge=True)

        if use_lora:
            if not self._lora_applied:
                _guard_incompatible_torchao()
                from peft import LoraConfig, TaskType, get_peft_model

                target_modules = (
                    list(lora_target_modules)
                    if lora_target_modules is not None
                    else [
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ]
                )
                lora_kwargs: dict[str, Any] = {
                    "r": lora_r,
                    "lora_alpha": lora_alpha if lora_alpha is not None else 2 * lora_r,
                    "lora_dropout": lora_dropout,
                    "target_modules": target_modules,
                    "bias": "none",
                }
                if hasattr(self.llm, "prepare_inputs_for_generation"):
                    lora_kwargs["task_type"] = TaskType.CAUSAL_LM
                lora_cfg = LoraConfig(**lora_kwargs)
                self.llm = get_peft_model(self.llm, lora_cfg)
                self._lora_applied = True
            else:
                for name, p in self.llm.named_parameters():
                    p.requires_grad = "lora_" in name
        else:
            for p in self.llm.parameters():
                p.requires_grad = True

    def _encode_vision(
        self,
        vit_pixels: Tensor,
        cnn_pixels: Optional[Tensor] = None,
        image_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Encode multi-view images through HeterogeneousVisionSVA, returning (global, spatial, encoder_weights)."""
        assert self.vision_encoder is not None
        ve = self.vision_encoder

        if cnn_pixels is None or cnn_pixels is vit_pixels:
            global_tokens, spatial_tokens, encoder_weights = ve(vit_pixels, image_mask=image_mask)
            return global_tokens, spatial_tokens, encoder_weights

        if ve.use_vit and not ve.use_cnn:
            global_tokens, spatial_tokens, encoder_weights = ve(vit_pixels, image_mask=image_mask)
            return global_tokens, spatial_tokens, encoder_weights
        if ve.use_cnn and not ve.use_vit:
            global_tokens, spatial_tokens, encoder_weights = ve(cnn_pixels, image_mask=image_mask)
            return global_tokens, spatial_tokens, encoder_weights

        # Dual-branch with distinct ViT and CNN pixel tensors
        v_in = vit_pixels.unsqueeze(1) if vit_pixels.ndim == 4 else vit_pixels
        c_in = cnn_pixels.unsqueeze(1) if cnn_pixels.ndim == 4 else cnn_pixels
        B, N = v_in.shape[0], v_in.shape[1]
        ve._ensure_backbones_loaded(v_in.device, v_in.dtype)

        flat_v = v_in.reshape(B * N, *v_in.shape[2:])
        flat_c = c_in.reshape(B * N, *c_in.shape[2:])
        L2 = ve.grid_size * ve.grid_size

        if image_mask is not None:
            flat_mask = image_mask.reshape(B * N).to(dtype=torch.bool, device=v_in.device)
            if not flat_mask.all():
                if not flat_mask.any():
                    ref_param = next(ve.global_proj.parameters())
                    out_dtype, out_device = ref_param.dtype, ref_param.device
                    return (
                        torch.zeros((B, N, ve.out_dim), dtype=out_dtype, device=out_device),
                        torch.zeros((B, N, L2, ve.out_dim), dtype=out_dtype, device=out_device),
                        torch.zeros((B, N, L2, 2), dtype=out_dtype, device=out_device),
                    )

                valid_v = flat_v[flat_mask]
                valid_c = flat_c[flat_mask.to(device=flat_c.device)]
                v_feat = ve._encode_vit(valid_v)
                c_feat = ve._encode_cnn(valid_c)
                encoder_feats = [v_feat, c_feat]
                global_pools = [v_feat.mean(dim=(-2, -1)), c_feat.mean(dim=(-2, -1))]

                valid_spatial, valid_weights = ve.sva(encoder_feats)
                valid_global = ve.global_proj(torch.stack(global_pools, dim=0).mean(dim=0))

                out_device = valid_global.device
                scatter_mask = flat_mask.to(device=out_device)
                global_flat = torch.zeros(
                    (B * N, ve.out_dim), dtype=valid_global.dtype, device=out_device
                )
                spatial_flat = torch.zeros(
                    (B * N, L2, ve.out_dim), dtype=valid_spatial.dtype, device=out_device
                )
                enc_w_flat = torch.zeros(
                    (B * N, L2, 2), dtype=valid_weights.dtype, device=out_device
                )
                global_flat[scatter_mask] = valid_global
                spatial_flat[scatter_mask] = valid_spatial
                enc_w_flat[scatter_mask] = valid_weights

                return (
                    global_flat.view(B, N, ve.out_dim),
                    spatial_flat.view(B, N, L2, ve.out_dim),
                    enc_w_flat.view(B, N, L2, 2),
                )

        v_feat = ve._encode_vit(flat_v)
        c_feat = ve._encode_cnn(flat_c)
        encoder_feats = [v_feat, c_feat]
        global_pools = [v_feat.mean(dim=(-2, -1)), c_feat.mean(dim=(-2, -1))]

        spatial_flat, enc_w_flat = ve.sva(encoder_feats)
        global_flat = ve.global_proj(torch.stack(global_pools, dim=0).mean(dim=0))

        global_tokens = global_flat.view(B, N, ve.out_dim)
        spatial_tokens = spatial_flat.view(B, N, L2, ve.out_dim)
        encoder_weights = enc_w_flat.view(B, N, L2, -1)
        return global_tokens, spatial_tokens, encoder_weights

    def _extract_prompt_embedding(
        self,
        text_embeds: Tensor,
        attention_mask: Optional[Tensor],
        labels: Optional[Tensor] = None,
    ) -> Optional[Tensor]:
        """Mean-pool text_embeds strictly over prompt tokens (labels == -100 during training) to prevent answer leakage."""
        B, T, _ = text_embeds.shape
        device = text_embeds.device
        valid = (
            attention_mask.to(dtype=torch.bool, device=device)
            if attention_mask is not None
            else torch.ones((B, T), dtype=torch.bool, device=device)
        )
        if labels is not None:
            prompt_mask = valid & (labels.to(device=device) == -100)
            # If any sample has no masked prompt tokens (e.g. raw synthetic test), skip to avoid leakage
            if not prompt_mask.any(dim=1).all():
                return None
        else:
            prompt_mask = valid
            if not prompt_mask.any(dim=1).all():
                return None

        m = prompt_mask.to(dtype=text_embeds.dtype).unsqueeze(-1)  # [B, T, 1]
        pooled = (text_embeds.detach() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return pooled  # [B, D_llm]

    def _sanitize_modality_ids(
        self,
        modality_ids: Optional[Tensor],
        batch_size: int,
        num_views: int,
        device: torch.device,
    ) -> Tensor:
        """Preserve valid modality IDs in [0, num_modalities - 1]; map negative padding to 0."""
        if modality_ids is None:
            return torch.zeros((batch_size, num_views), dtype=torch.long, device=device)
        mod = modality_ids.to(dtype=torch.long, device=device)
        max_mod = (
            int(self.hemf_bridge.num_modalities) - 1
            if self.hemf_bridge is not None
            else 2
        )
        return mod.clamp(min=0, max=max(0, max_mod))

    def _run_bridge(
        self,
        vit_pixels: Tensor,
        cnn_pixels: Optional[Tensor],
        modality_ids: Optional[Tensor],
        image_mask: Optional[Tensor],
        task_type: str,
        question_emb: Optional[Tensor] = None,
    ) -> tuple[HEMFBridgeOutput, Tensor]:
        assert self.hemf_bridge is not None
        global_tokens, spatial_tokens, encoder_weights = self._encode_vision(
            vit_pixels, cnn_pixels, image_mask=image_mask
        )
        B, N = global_tokens.shape[0], global_tokens.shape[1]
        safe_mod = self._sanitize_modality_ids(modality_ids, B, N, global_tokens.device)
        q_emb = (
            question_emb.to(device=global_tokens.device, dtype=global_tokens.dtype)
            if question_emb is not None
            else None
        )
        bridge_out = self.hemf_bridge(
            global_tokens=global_tokens,
            spatial_tokens=spatial_tokens,
            image_mask=image_mask,
            modality_ids=safe_mod,
            question_emb=q_emb,
            task=task_type,
        )
        return bridge_out, encoder_weights

    def forward(
        self,
        vit_pixels: Optional[Tensor] = None,
        cnn_pixels: Optional[Tensor] = None,
        modality_ids: Optional[Tensor] = None,
        image_mask: Optional[Tensor] = None,
        input_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        aux_labels: Optional[Tensor] = None,
        task_type: str = "multilabel",
        kl_weight: float = 0.1,
        edl_weight: float = 0.5,
        pos_weight: Optional[Tensor | float] = None,
        pixel_values: Optional[Tensor] = None,
        image_grid_thw: Optional[Tensor] = None,
    ) -> HEMFMedLLMOutput:
        """Forward pass combining calibrated visual tokens and text embeddings."""
        if self.backbone_mode == "native_vlm":
            vlm_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
            if pixel_values is not None:
                vlm_kwargs["pixel_values"] = pixel_values
            if image_grid_thw is not None:
                vlm_kwargs["image_grid_thw"] = image_grid_thw
            llm_out = self.llm(**vlm_kwargs)
            return HEMFMedLLMOutput(
                loss=llm_out.loss,
                lm_loss=llm_out.loss,
                edl_loss=None,
                logits=llm_out.logits,
            )

        if vit_pixels is None:
            raise ValueError("vit_pixels is required for pure_llm and vlm_decoder_only modes.")
        if input_ids is None:
            raise ValueError("input_ids is required.")

        text_embeds = self.llm.get_input_embeddings()(input_ids)
        question_emb = self._extract_prompt_embedding(text_embeds, attention_mask, labels=labels)
        bridge_out, encoder_weights = self._run_bridge(
            vit_pixels=vit_pixels,
            cnn_pixels=cnn_pixels,
            modality_ids=modality_ids,
            image_mask=image_mask,
            task_type=task_type,
            question_emb=question_emb,
        )
        B, M, _ = bridge_out.visual_tokens.shape
        visual_tokens = bridge_out.visual_tokens.to(dtype=text_embeds.dtype, device=text_embeds.device)
        inputs_embeds = torch.cat([visual_tokens, text_embeds], dim=1)

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        vis_mask_cast = bridge_out.visual_mask.to(
            dtype=attention_mask.dtype, device=attention_mask.device
        )
        full_attention_mask = torch.cat([vis_mask_cast, attention_mask], dim=1)

        full_labels = None
        if labels is not None:
            visual_ignore = torch.full((B, M), -100, dtype=labels.dtype, device=labels.device)
            full_labels = torch.cat([visual_ignore, labels], dim=1)

        llm_out = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
            labels=full_labels,
        )
        lm_loss = llm_out.loss

        edl_loss = None
        if aux_labels is not None:
            assert self.hemf_bridge is not None
            aux_targets = aux_labels.to(device=bridge_out.alpha_patient.device)
            if task_type in ("dirichlet", "closed_vqa"):
                expected_dim = bridge_out.alpha_patient.shape[-1]
                if aux_targets.shape[-1] != expected_dim:
                    if float(aux_targets.abs().sum().item()) == 0.0:
                        edl_loss = None
                    else:
                        raise ValueError(
                            f"aux_labels last dimension ({aux_targets.shape[-1]}) does not match "
                            f"Dirichlet alpha_patient dimension ({expected_dim}) for task_type={task_type!r}."
                        )
                else:
                    valid_rows = aux_targets.sum(dim=-1) > 0
                    if valid_rows.all():
                        edl_loss = self.hemf_bridge.evidential_loss(
                            output=bridge_out,
                            targets=aux_targets,
                            kl_weight=kl_weight,
                        )
                    elif valid_rows.any():
                        edl_loss = dirichlet_evidential_loss(
                            alpha=bridge_out.alpha_patient[valid_rows],
                            target_one_hot=aux_targets[valid_rows],
                            kl_weight=kl_weight,
                        )
                    else:
                        edl_loss = None
            else:
                edl_loss = self.hemf_bridge.evidential_loss(
                    output=bridge_out,
                    targets=aux_targets,
                    kl_weight=kl_weight,
                    pos_weight=pos_weight,
                )

        if lm_loss is not None and edl_loss is not None:
            total_loss: Optional[Tensor] = lm_loss + float(edl_weight) * edl_loss.to(dtype=lm_loss.dtype)
        elif lm_loss is not None:
            total_loss = lm_loss
        elif edl_loss is not None:
            total_loss = float(edl_weight) * edl_loss
        else:
            total_loss = None

        return HEMFMedLLMOutput(
            loss=total_loss,
            lm_loss=lm_loss,
            edl_loss=edl_loss,
            logits=llm_out.logits,
            u_patient=bridge_out.u_patient,
            u_rgb=bridge_out.u_rgb,
            u_xray=bridge_out.u_xray,
            conflict=bridge_out.conflict,
            norm_ratio=bridge_out.norm_ratio,
            salience_maps=bridge_out.salience_maps,
            u_patient_scalar=bridge_out.u_patient_scalar,
            encoder_weights=encoder_weights,
        )

    @torch.no_grad()
    def generate(
        self,
        vit_pixels: Optional[Tensor] = None,
        cnn_pixels: Optional[Tensor] = None,
        modality_ids: Optional[Tensor] = None,
        image_mask: Optional[Tensor] = None,
        input_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        max_new_tokens: int = 32,
        task_type: str = "multilabel",
        pixel_values: Optional[Tensor] = None,
        image_grid_thw: Optional[Tensor] = None,
        **generate_kwargs: Any,
    ) -> dict[str, Any]:
        """Run inference and return generated text alongside evidential uncertainty outputs."""
        if input_ids is None:
            raise ValueError("input_ids is required for generate().")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        bridge_out: Optional[HEMFBridgeOutput] = None
        encoder_weights: Optional[Tensor] = None
        if self.backbone_mode == "native_vlm":
            if hasattr(self.llm, "generate"):
                vlm_gen_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "max_new_tokens": max_new_tokens,
                    **generate_kwargs,
                }
                if pixel_values is not None:
                    vlm_gen_kwargs["pixel_values"] = pixel_values
                if image_grid_thw is not None:
                    vlm_gen_kwargs["image_grid_thw"] = image_grid_thw
                gen_ids = self.llm.generate(**vlm_gen_kwargs)
                prompt_len = input_ids.shape[1]
                if (
                    gen_ids.ndim == 2
                    and prompt_len > 0
                    and gen_ids.shape[1] >= prompt_len
                    and torch.equal(gen_ids[:, :prompt_len], input_ids.to(device=gen_ids.device))
                ):
                    gen_ids = gen_ids[:, prompt_len:]
            else:
                gen_ids = self._greedy_decode_embeds(
                    inputs_embeds=self.llm.get_input_embeddings()(input_ids),
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                )
        else:
            if vit_pixels is None:
                raise ValueError("vit_pixels is required for HEMF generate().")
            text_embeds = self.llm.get_input_embeddings()(input_ids)
            question_emb = self._extract_prompt_embedding(text_embeds, attention_mask, labels=None)
            bridge_out, encoder_weights = self._run_bridge(
                vit_pixels=vit_pixels,
                cnn_pixels=cnn_pixels,
                modality_ids=modality_ids,
                image_mask=image_mask,
                task_type=task_type,
                question_emb=question_emb,
            )
            visual_tokens = bridge_out.visual_tokens.to(
                dtype=text_embeds.dtype, device=text_embeds.device
            )
            vis_mask_cast = bridge_out.visual_mask.to(
                dtype=attention_mask.dtype, device=attention_mask.device
            )
            has_left_pad = bool(
                attention_mask.shape[1] > 0 and (attention_mask[:, 0] == 0).any().item()
            )
            if has_left_pad:
                B_gen, T_gen = attention_mask.shape
                packed_embeds: list[Tensor] = []
                packed_masks: list[Tensor] = []
                for b in range(B_gen):
                    row_mask = attention_mask[b]
                    nonzero = (row_mask != 0).nonzero(as_tuple=False)
                    pad_len = int(nonzero[0].item()) if nonzero.numel() > 0 else T_gen
                    packed_embeds.append(
                        torch.cat(
                            [text_embeds[b, :pad_len], visual_tokens[b], text_embeds[b, pad_len:]],
                            dim=0,
                        )
                    )
                    packed_masks.append(
                        torch.cat(
                            [row_mask[:pad_len], vis_mask_cast[b], row_mask[pad_len:]],
                            dim=0,
                        )
                    )
                inputs_embeds = torch.stack(packed_embeds, dim=0)
                full_attention_mask = torch.stack(packed_masks, dim=0)
            else:
                inputs_embeds = torch.cat([visual_tokens, text_embeds], dim=1)
                full_attention_mask = torch.cat([vis_mask_cast, attention_mask], dim=1)

            if hasattr(self.llm, "generate") and not _is_extracted_causal_lm(self.llm):
                gen_ids = self.llm.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=full_attention_mask,
                    max_new_tokens=max_new_tokens,
                    **generate_kwargs,
                )
            else:
                gen_ids = self._greedy_decode_embeds(
                    inputs_embeds=inputs_embeds,
                    attention_mask=full_attention_mask,
                    max_new_tokens=max_new_tokens,
                )

        if self.tokenizer is not None:
            texts = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        else:
            texts = [" ".join(str(int(t)) for t in row) for row in gen_ids]

        return {
            "texts": texts,
            "generated_ids": gen_ids,
            "u_patient": bridge_out.u_patient if bridge_out is not None else None,
            "u_patient_scalar": bridge_out.u_patient_scalar if bridge_out is not None else None,
            "u_rgb": bridge_out.u_rgb if bridge_out is not None else None,
            "u_xray": bridge_out.u_xray if bridge_out is not None else None,
            "conflict": bridge_out.conflict if bridge_out is not None else None,
            "salience_maps": bridge_out.salience_maps if bridge_out is not None else None,
            "encoder_weights": encoder_weights,
        }

    def _greedy_decode_embeds(
        self,
        inputs_embeds: Tensor,
        attention_mask: Tensor,
        max_new_tokens: int,
    ) -> Tensor:
        """Simple greedy autoregressive decode loop for backbones without HF generate()."""
        embed_layer = self.llm.get_input_embeddings()
        eos_id = getattr(self.tokenizer, "eos_token_id", None) if self.tokenizer is not None else None
        pad_id = getattr(self.tokenizer, "pad_token_id", None) if self.tokenizer is not None else None
        if pad_id is None:
            pad_id = eos_id
        B = inputs_embeds.shape[0]
        cur_embeds = inputs_embeds
        cur_mask = attention_mask
        generated: list[Tensor] = []
        finished = torch.zeros(B, dtype=torch.bool, device=inputs_embeds.device)

        for _ in range(max_new_tokens):
            out = self.llm(inputs_embeds=cur_embeds, attention_mask=cur_mask)
            next_token = out.logits[:, -1, :].argmax(dim=-1)  # [B]
            if pad_id is not None:
                next_token = torch.where(
                    finished,
                    torch.full_like(next_token, pad_id),
                    next_token,
                )
            generated.append(next_token)
            if eos_id is not None:
                finished = finished | (next_token == eos_id)
                if finished.all():
                    break
            next_emb = embed_layer(next_token).unsqueeze(1)
            cur_embeds = torch.cat([cur_embeds, next_emb], dim=1)
            next_mask = (~finished).to(dtype=cur_mask.dtype, device=cur_mask.device).unsqueeze(1)
            cur_mask = torch.cat([cur_mask, next_mask], dim=1)

        return (
            torch.stack(generated, dim=1)
            if generated
            else torch.empty((B, 0), dtype=torch.long, device=inputs_embeds.device)
        )
