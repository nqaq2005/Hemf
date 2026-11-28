"""2-Stage Training Pipeline for HEMFMedLLM (A100 80GB / RTX PRO 6000 & CPU-testable).

Stage 1: Multimodal Connector & Evidential Alignment (freeze LLM & vision backbones; train SVA + HEMFBridge).
Stage 2: Generative Classification / VQA (train SVA + HEMFBridge + PEFT LoRA on LLM).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Sampler

from med_vlm.data.prompting import prepare_text_tensors
from med_vlm.models.hemf_llm import HEMFConfig, HEMFMedLLM
from med_vlm.training.checkpointing import (
    BEST_CHECKPOINT_FILENAME,
     _atomic_torch_save,
    _build_payload,
    load_resume_state,
    load_trainable_checkpoint,
    save_checkpoint,
    save_epoch_checkpoint,
    save_resume_backup,
)

logger = logging.getLogger(__name__)

# Backward-compatible alias for tests/callers importing _prepare_text_tensors
_prepare_text_tensors = prepare_text_tensors


class _ResumableEpochSampler(Sampler[int]):
    """Deterministic per-epoch shuffler supporting O(1) sample skipping on mid-epoch resume."""

    def __init__(self, num_samples: int, seed: int = 42) -> None:
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.epoch = 0
        self.skip_samples = 0

    def set_epoch(self, epoch: int, skip_samples: int = 0) -> None:
        self.epoch = int(epoch)
        self.skip_samples = max(0, min(self.num_samples, int(skip_samples)))

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        perm = torch.randperm(self.num_samples, generator=g).tolist()
        return iter(perm[self.skip_samples :])

    def __len__(self) -> int:
        return max(0, self.num_samples - self.skip_samples)


@dataclass
class TrainConfig:
    """Configuration for 2-stage HEMFMedLLM training."""

    backbone_mode: str = "pure_llm"
    llm_model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    vlm_model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    vit_model_name: str = "google/siglip2-so400m-patch14-384"
    cnn_model_name: str = "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384"
    vision_mode: str = "vit_cnn"
    grid_size: int = 8
    token_budget: int = 128
    stage: int = 1
    use_lora: bool = True
    lora_r: int = 16
    train_data: Optional[str] = None
    val_data: Optional[str] = None
    data_root: str = "."
    label_vocab: Optional[str] = None
    task_type: str = "multilabel"
    batch_size: int = 4
    grad_accum_steps: int = 4
    lr: float = 1e-4
    bridge_lr: Optional[float] = None
    weight_decay: float = 0.01
    warmup_steps: int = 100
    num_epochs: Optional[int] = None
    max_steps: Optional[int] = None
    max_grad_norm: float = 1.0
    kl_weight: float = 0.1
    kl_anneal_steps: int = 500
    edl_weight: float = 0.5
    rgb_drop_prob: float = 0.0
    text_dropout_prob: Optional[float] = None
    bf16: bool = True
    gradient_checkpointing: bool = True
    log_every: int = 10
    backup_every: int = 200
    save_every: int = 0
    eval_every: int = 0
    output_dir: str = "outputs/hemf_run"
    init_from: Optional[str] = None
    resume_from: Optional[str] = None
    num_workers: int = 4
    seed: int = 42


_NO_DECAY_NAME_TOKENS: tuple[str, ...] = (
    "bias",
    "norm",
    "embed",
    "latent_queries",
    "target_norm",
)


_BRIDGE_PARAM_PREFIXES: tuple[str, ...] = (
    "hemf_bridge.",
    "vision_encoder.",
)


def _is_bridge_param(name: str) -> bool:
    clean = name[7:] if name.startswith("module.") else name
    return clean.startswith(_BRIDGE_PARAM_PREFIXES)


def build_optimizer_param_groups(
    model: nn.Module,
    weight_decay: float,
    lr: Optional[float] = None,
    bridge_lr: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Split trainable parameters into decoupled weight-decay and no-decay groups.

    Parameters with ``ndim < 2`` (e.g., biases, 1D norm scales/shifts) or whose
    names match normalization, embedding, or learned query tokens are placed in
    the ``weight_decay=0.0`` group so AdamW does not decay calibrated biases
    (such as ``-3.0`` evidential head biases) or norm parameters.

    When ``bridge_lr`` is provided, Stage-1 connector parameters
    (``hemf_bridge.*`` and ``vision_encoder.*``) are placed in separate
    parameter groups with ``lr=bridge_lr`` so Stage-2 LLM LoRA can train at a
    higher ``lr`` without perturbing calibrated evidential heads.
    """
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    bridge_decay_params: list[nn.Parameter] = []
    bridge_no_decay_params: list[nn.Parameter] = []

    use_diff_lr = bridge_lr is not None
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lower_name = name.lower()
        is_no_decay = param.ndim < 2 or any(tok in lower_name for tok in _NO_DECAY_NAME_TOKENS)
        if use_diff_lr and _is_bridge_param(name):
            if is_no_decay:
                bridge_no_decay_params.append(param)
            else:
                bridge_decay_params.append(param)
        else:
            if is_no_decay:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

    param_groups: list[dict[str, Any]] = []
    if decay_params:
        grp: dict[str, Any] = {"params": decay_params, "weight_decay": float(weight_decay)}
        if lr is not None and use_diff_lr:
            grp["lr"] = float(lr)
        param_groups.append(grp)
    if no_decay_params:
        grp = {"params": no_decay_params, "weight_decay": 0.0}
        if lr is not None and use_diff_lr:
            grp["lr"] = float(lr)
        param_groups.append(grp)
    if bridge_decay_params:
        param_groups.append(
            {
                "params": bridge_decay_params,
                "weight_decay": float(weight_decay),
                "lr": float(bridge_lr),
            }
        )
    if bridge_no_decay_params:
        param_groups.append(
            {
                "params": bridge_no_decay_params,
                "weight_decay": 0.0,
                "lr": float(bridge_lr),
            }
        )
    return param_groups


def _build_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
) -> LambdaLR:
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return LambdaLR(optimizer, lr_lambda)


def _to_scalar(val: Optional[torch.Tensor]) -> float:
    if val is None:
        return 0.0
    return float(val.detach().float().mean().item())


def resolve_vocab_head_dims(
    label_vocab: Optional[str],
    task_type: str,
    default_num_classes: int = 121,
    default_num_concepts: int = 64,
) -> tuple[int, int]:
    """Infer ``(num_classes, num_concepts)`` dynamically from ``label_vocab`` when provided."""
    num_classes = int(default_num_classes)
    num_concepts = int(default_num_concepts)
    if not label_vocab:
        return num_classes, num_concepts
    from med_vlm.data.unified_dataset import _resolve_label_to_id

    vocab_size = len(_resolve_label_to_id(label_vocab))
    if vocab_size > 0:
        if task_type == "multilabel":
            num_classes = vocab_size
        elif task_type in ("dirichlet", "closed_vqa"):
            num_concepts = vocab_size
    return num_classes, num_concepts


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            moved[k] = v.to(device=device, non_blocking=True)
        else:
            moved[k] = v
    return moved


def train_one_step(
    model: HEMFMedLLM,
    batch: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any] = None,
    kl_weight: float = 0.1,
    edl_weight: float = 0.5,
    task_type: str = "multilabel",
    grad_accum_steps: int = 1,
    max_grad_norm: float = 1.0,
    use_bf16: bool = False,
    step_optimizer: bool = True,
) -> dict[str, float]:
    """Execute one micro-batch forward + backward (and optional optimizer step)."""
    model.train()
    device = next(model.parameters()).device
    if (
        getattr(model, "backbone_mode", None) == "native_vlm"
        and "input_ids" not in batch
        and getattr(model, "processor", None) is not None
        and "pil_images" in batch
    ):
        from med_vlm.data.prompting import prepare_native_vlm_inputs

        prepared = prepare_native_vlm_inputs(batch, model.processor, training=True)
    else:
        prepared = _prepare_text_tensors(batch, getattr(model, "tokenizer", None))
    moved = _move_batch_to_device(prepared, device)

    extra_kwargs: dict[str, Any] = {}
    if moved.get("pixel_values") is not None:
        extra_kwargs["pixel_values"] = moved["pixel_values"]
    if moved.get("image_grid_thw") is not None:
        extra_kwargs["image_grid_thw"] = moved["image_grid_thw"]

    autocast_enabled = bool(use_bf16 and device.type == "cuda")
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
        out = model(
            vit_pixels=moved.get("vit_pixels"),
            cnn_pixels=moved.get("cnn_pixels"),
            modality_ids=moved.get("modality_ids"),
            image_mask=moved.get("image_mask"),
            input_ids=moved.get("input_ids"),
            attention_mask=moved.get("attention_mask"),
            labels=moved.get("labels"),
            aux_labels=moved.get("aux_labels"),
            task_type=task_type,
            kl_weight=kl_weight,
            edl_weight=edl_weight,
            **extra_kwargs,
        )

    if out.loss is None:
        raise ValueError("Model forward returned loss=None; ensure labels or aux_labels are provided.")

    scaled_loss = out.loss / float(max(1, grad_accum_steps))
    scaled_loss.backward()

    if step_optimizer:
        trainable = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
        if max_grad_norm > 0 and trainable:
            torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()

    u_pat_logged = out.u_patient_scalar if getattr(out, "u_patient_scalar", None) is not None else out.u_patient
    return {
        "loss": _to_scalar(out.loss),
        "lm_loss": _to_scalar(out.lm_loss),
        "edl_loss": _to_scalar(out.edl_loss),
        "norm_ratio": _to_scalar(out.norm_ratio),
        "u_patient": _to_scalar(u_pat_logged),
        "conflict": _to_scalar(out.conflict),
    }


@torch.no_grad()
def evaluate_validation_loss(
    model: HEMFMedLLM,
    val_dataloader: Iterable[dict[str, Any]],
    task_type: str = "multilabel",
    kl_weight: float = 0.1,
    edl_weight: float = 0.5,
    use_bf16: bool = False,
) -> dict[str, float]:
    """Evaluate average validation loss, LM loss, and EDL loss without gradients."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    autocast_enabled = bool(use_bf16 and device.type == "cuda")

    total_loss = 0.0
    total_lm_loss = 0.0
    total_edl_loss = 0.0
    count = 0

    try:
        for batch in val_dataloader:
            if (
                getattr(model, "backbone_mode", None) == "native_vlm"
                and "input_ids" not in batch
                and getattr(model, "processor", None) is not None
                and "pil_images" in batch
            ):
                from med_vlm.data.prompting import prepare_native_vlm_inputs

                prepared = prepare_native_vlm_inputs(batch, model.processor, training=True)
            else:
                prepared = _prepare_text_tensors(batch, getattr(model, "tokenizer", None))
            moved = _move_batch_to_device(prepared, device)

            extra_kwargs: dict[str, Any] = {}
            if moved.get("pixel_values") is not None:
                extra_kwargs["pixel_values"] = moved["pixel_values"]
            if moved.get("image_grid_thw") is not None:
                extra_kwargs["image_grid_thw"] = moved["image_grid_thw"]

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                out = model(
                    vit_pixels=moved.get("vit_pixels"),
                    cnn_pixels=moved.get("cnn_pixels"),
                    modality_ids=moved.get("modality_ids"),
                    image_mask=moved.get("image_mask"),
                    input_ids=moved.get("input_ids"),
                    attention_mask=moved.get("attention_mask"),
                    labels=moved.get("labels"),
                    aux_labels=moved.get("aux_labels"),
                    task_type=task_type,
                    kl_weight=kl_weight,
                    edl_weight=edl_weight,
                    **extra_kwargs,
                )

            if out.loss is None:
                continue
            total_loss += _to_scalar(out.loss)
            total_lm_loss += _to_scalar(out.lm_loss)
            total_edl_loss += _to_scalar(out.edl_loss)
            count += 1
    finally:
        model.train(was_training if was_training else True)

    if count == 0:
        return {
            "val_loss": float("nan"),
            "val_lm_loss": float("nan"),
            "val_edl_loss": float("nan"),
        }
    denom = float(count)
    return {
        "val_loss": total_loss / denom,
        "val_lm_loss": total_lm_loss / denom,
        "val_edl_loss": total_edl_loss / denom,
    }


def _save_best_checkpoint(
    model: HEMFMedLLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    output_dir: Path,
    val_loss: float,
    scheduler: Optional[Any] = None,
    epoch: Optional[int] = None,
) -> Path:
    """Save best-validation checkpoint atomically to ``output_dir / 'checkpoint_best.pt'``."""
    ckpt_file = output_dir / BEST_CHECKPOINT_FILENAME
    payload = _build_payload(
        model=model,
        optimizer=optimizer,
        step=step,
        scheduler=scheduler,
        epoch=epoch,
        batches_seen_in_epoch=0,
        best_val_loss=val_loss,
        val_loss=val_loss,
    )
    return _atomic_torch_save(payload, ckpt_file)


def run_training(
    cfg: TrainConfig,
    model: Optional[HEMFMedLLM] = None,
    dataloader: Optional[Iterable[dict[str, Any]]] = None,
    val_dataloader: Optional[Iterable[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Run the configured Stage 1 or Stage 2 training loop (epoch-based + periodic resume backup)."""
    torch.manual_seed(cfg.seed)

    if model is None:
        num_classes, num_concepts = resolve_vocab_head_dims(
            label_vocab=cfg.label_vocab,
            task_type=cfg.task_type,
        )
        hemf_cfg = HEMFConfig(
            backbone_mode=cfg.backbone_mode,
            llm_model_name=cfg.llm_model_name,
            vlm_model_name=cfg.vlm_model_name,
            vit_name=cfg.vit_model_name,
            cnn_name=cfg.cnn_model_name,
            vision_mode=cfg.vision_mode,
            num_classes=num_classes,
            num_concepts=num_concepts,
            grid_size=cfg.grid_size,
            token_budget=cfg.token_budget,
            torch_dtype="bfloat16" if cfg.bf16 else None,
        )
        model = HEMFMedLLM(hemf_cfg)
        if torch.cuda.is_available():
            model = model.to("cuda")

    model.configure_training_stage(
        stage=cfg.stage,
        use_lora=cfg.use_lora,
        lora_r=cfg.lora_r,
    )

    if cfg.gradient_checkpointing:
        if hasattr(model.llm, "gradient_checkpointing_enable"):
            model.llm.gradient_checkpointing_enable()
        if hasattr(model.llm, "enable_input_require_grads"):
            model.llm.enable_input_require_grads()

    if cfg.init_from:
        load_trainable_checkpoint(model, cfg.init_from)

    vit_transform = None
    cnn_transform = None
    eff_workers = cfg.num_workers if torch.cuda.is_available() else 0
    if dataloader is None or (val_dataloader is None and cfg.val_data):
        from torch.utils.data import DataLoader

        from med_vlm.data.unified_dataset import (
            MultiImageCollator,
            UnifiedMedicalDataset,
            build_vision_transforms,
        )

        vit_transform, cnn_transform = build_vision_transforms(image_size=384)

    epoch_sampler: Optional[_ResumableEpochSampler] = None
    full_num_batches: Optional[int] = None

    if dataloader is None:
        if not cfg.train_data or not cfg.label_vocab:
            raise ValueError("train_data and label_vocab are required when dataloader is not injected.")
        eff_text_drop = (
            cfg.text_dropout_prob
            if cfg.text_dropout_prob is not None
            else (0.3 if cfg.stage == 2 else 0.0)
        )
        dataset = UnifiedMedicalDataset(
            records_or_path=cfg.train_data,
            data_root=cfg.data_root,
            label_vocab=cfg.label_vocab,
            vit_transform=vit_transform,
            cnn_transform=cnn_transform,
            text_dropout_prob=eff_text_drop,
            rgb_drop_prob=cfg.rgb_drop_prob,
            seed=cfg.seed,
            return_pil_images=(cfg.backbone_mode == "native_vlm"),
        )
        epoch_sampler = _ResumableEpochSampler(len(dataset), seed=cfg.seed)
        full_num_batches = math.ceil(len(dataset) / max(1, cfg.batch_size))
        dl_kwargs: dict[str, Any] = {
            "batch_size": cfg.batch_size,
            "sampler": epoch_sampler,
            "num_workers": eff_workers,
            "pin_memory": torch.cuda.is_available(),
            "collate_fn": MultiImageCollator(),
        }
        if eff_workers > 0:
            dl_kwargs["persistent_workers"] = True
            dl_kwargs["prefetch_factor"] = 2
        dataloader = DataLoader(dataset, **dl_kwargs)
    elif hasattr(dataloader, "__len__"):
        full_num_batches = len(dataloader)  # type: ignore[arg-type]

    if val_dataloader is None and cfg.val_data:
        if not cfg.label_vocab:
            raise ValueError("label_vocab is required when val_data is provided.")
        val_dataset = UnifiedMedicalDataset(
            records_or_path=cfg.val_data,
            data_root=cfg.data_root,
            label_vocab=cfg.label_vocab,
            vit_transform=vit_transform,
            cnn_transform=cnn_transform,
            text_dropout_prob=0.0,
            rgb_drop_prob=0.0,
            seed=cfg.seed,
            return_pil_images=(cfg.backbone_mode == "native_vlm"),
        )
        val_dl_kwargs: dict[str, Any] = {
            "batch_size": cfg.batch_size,
            "shuffle": False,
            "num_workers": eff_workers,
            "pin_memory": torch.cuda.is_available(),
            "collate_fn": MultiImageCollator(),
        }
        if eff_workers > 0:
            val_dl_kwargs["persistent_workers"] = True
            val_dl_kwargs["prefetch_factor"] = 2
        val_dataloader = DataLoader(val_dataset, **val_dl_kwargs)

    accum = max(1, cfg.grad_accum_steps)
    epoch_mode = cfg.num_epochs is not None and cfg.num_epochs > 0
    step_cap = cfg.max_steps if (cfg.max_steps is not None and cfg.max_steps > 0) else None
    if not epoch_mode and step_cap is None:
        if full_num_batches is not None:
            epoch_mode = True
            target_epochs = 3
        else:
            target_epochs = 0
            step_cap = 1000
    else:
        target_epochs = int(cfg.num_epochs) if epoch_mode and cfg.num_epochs is not None else 0

    if epoch_mode and full_num_batches is not None and full_num_batches > 0:
        steps_per_epoch = math.ceil(full_num_batches / accum)
        planned_total_steps = max(1, target_epochs * steps_per_epoch)
        if step_cap is not None:
            planned_total_steps = min(planned_total_steps, step_cap)
    elif step_cap is not None:
        planned_total_steps = max(1, step_cap)
    else:
        planned_total_steps = 1000

    eff_warmup = min(cfg.warmup_steps, max(1, planned_total_steps // 5)) if planned_total_steps < cfg.warmup_steps else cfg.warmup_steps

    param_groups = build_optimizer_param_groups(
        model,
        cfg.weight_decay,
        lr=cfg.lr,
        bridge_lr=cfg.bridge_lr,
    )
    optimizer = AdamW(param_groups, lr=cfg.lr)
    if cfg.bridge_lr is not None:
        logger.info(
            "Differential LR enabled: llm_lr=%.2e, bridge_lr=%.2e (%d param groups)",
            cfg.lr,
            cfg.bridge_lr,
            len(param_groups),
        )
    scheduler = _build_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=eff_warmup,
        num_training_steps=planned_total_steps,
    )

    global_step = 0
    start_epoch = 0
    resume_batches_seen = 0
    best_val_loss = float("inf")

    if cfg.resume_from:
        resume_state = load_resume_state(
            model=model,
            ckpt_path=cfg.resume_from,
            optimizer=optimizer,
            scheduler=scheduler,
        )
        global_step = int(resume_state["step"])
        start_epoch = int(resume_state["epoch"])
        resume_batches_seen = int(resume_state["batches_seen_in_epoch"])
        if full_num_batches is not None and full_num_batches > 0 and resume_batches_seen >= full_num_batches:
            start_epoch += resume_batches_seen // full_num_batches
            resume_batches_seen = resume_batches_seen % full_num_batches
        if resume_state["best_val_loss"] is not None:
            best_val_loss = float(resume_state["best_val_loss"])

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "train_config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    history: list[dict[str, float]] = []
    saved_checkpoints: list[str] = []
    best_checkpoint: Optional[str] = (
        str(out_dir / BEST_CHECKPOINT_FILENAME)
        if (out_dir / BEST_CHECKPOINT_FILENAME).is_file()
        else None
    )
    resume_backup_path: Optional[str] = None
    optimizer.zero_grad(set_to_none=True)

    metric_keys = ("loss", "lm_loss", "edl_loss", "norm_ratio", "u_patient", "conflict")
    accum_metrics: dict[str, float] = {k: 0.0 for k in metric_keys}
    accum_count = 0
    micro_step_in_group = 0
    history_file = out_dir / "train_history.jsonl"
    last_saved_step = -1

    try:
        from tqdm.auto import tqdm

        pbar = tqdm(
            total=planned_total_steps,
            initial=global_step,
            desc=f"Stage {cfg.stage} ({cfg.backbone_mode})",
            unit="step",
            dynamic_ncols=True,
        )
    except Exception:  # pragma: no cover
        pbar = None

    current_epoch = start_epoch
    hit_step_cap = False

    try:
        while True:
            if epoch_mode and current_epoch >= target_epochs:
                break
            if step_cap is not None and global_step >= step_cap:
                hit_step_cap = True
                break

            skip_batches = resume_batches_seen if current_epoch == start_epoch else 0
            if epoch_sampler is not None:
                epoch_sampler.set_epoch(
                    current_epoch, skip_samples=skip_batches * max(1, cfg.batch_size)
                )
                manual_skip_batches = 0
            else:
                manual_skip_batches = skip_batches

            progressed = False
            completed_full_epoch = True

            for raw_idx, batch in enumerate(dataloader):
                if manual_skip_batches > 0 and raw_idx < manual_skip_batches:
                    continue
                batch_idx_in_epoch = (
                    raw_idx + skip_batches if epoch_sampler is not None else raw_idx
                )
                progressed = True

                is_last_batch_of_epoch = (
                    epoch_mode
                    and full_num_batches is not None
                    and (batch_idx_in_epoch + 1) >= full_num_batches
                )
                micro_step_in_group += 1
                should_step = (micro_step_in_group >= accum) or is_last_batch_of_epoch

                if epoch_mode and full_num_batches is not None:
                    group_start = batch_idx_in_epoch - (micro_step_in_group - 1)
                    eff_accum_div = max(1, min(accum, full_num_batches - group_start))
                else:
                    eff_accum_div = accum

                anneal_factor = (
                    min(1.0, float(global_step + 1) / float(max(1, cfg.kl_anneal_steps)))
                    if cfg.kl_anneal_steps > 0
                    else 1.0
                )
                eff_kl = cfg.kl_weight * anneal_factor

                metrics = train_one_step(
                    model=model,
                    batch=batch,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    kl_weight=eff_kl,
                    edl_weight=cfg.edl_weight,
                    task_type=cfg.task_type,
                    grad_accum_steps=eff_accum_div,
                    max_grad_norm=cfg.max_grad_norm,
                    use_bf16=cfg.bf16,
                    step_optimizer=should_step,
                )

                for k in metric_keys:
                    accum_metrics[k] += metrics[k]
                accum_count += 1

                if pbar is not None:
                    pbar.set_postfix(
                        ep=f"{current_epoch + 1}/{target_epochs}" if epoch_mode else str(current_epoch + 1),
                        micro=f"{micro_step_in_group}/{eff_accum_div}",
                        loss=f"{metrics['loss']:.3f}",
                        lm=f"{metrics['lm_loss']:.3f}",
                        edl=f"{metrics['edl_loss']:.3f}",
                        u=f"{metrics['u_patient']:.2f}",
                        lr=f"{optimizer.param_groups[0]['lr']:.1e}",
                        refresh=True,
                    )

                if should_step:
                    avg_metrics: dict[str, float] = {
                        k: accum_metrics[k] / float(max(1, accum_count))
                        for k in metric_keys
                    }
                    accum_metrics = {k: 0.0 for k in metric_keys}
                    accum_count = 0
                    micro_step_in_group = 0

                    global_step += 1
                    avg_metrics["step"] = float(global_step)
                    avg_metrics["epoch"] = float(current_epoch + 1)
                    avg_metrics["lr"] = float(optimizer.param_groups[0]["lr"])

                    ran_mid_step_val = False
                    if (
                        val_dataloader is not None
                        and cfg.eval_every > 0
                        and global_step % cfg.eval_every == 0
                    ):
                        val_metrics = evaluate_validation_loss(
                            model=model,
                            val_dataloader=val_dataloader,
                            task_type=cfg.task_type,
                            kl_weight=eff_kl,
                            edl_weight=cfg.edl_weight,
                            use_bf16=cfg.bf16,
                        )
                        ran_mid_step_val = True
                        avg_metrics.update(val_metrics)
                        if val_metrics["val_loss"] < best_val_loss:
                            best_val_loss = val_metrics["val_loss"]
                            best_ckpt_path = _save_best_checkpoint(
                                model=model,
                                optimizer=optimizer,
                                step=global_step,
                                output_dir=out_dir,
                                val_loss=best_val_loss,
                                scheduler=scheduler,
                                epoch=current_epoch + 1,
                            )
                            best_checkpoint = str(best_ckpt_path)

                    # End-of-epoch validation runs right on the final step of the epoch (when eval_every is not already triggered)
                    if (
                        epoch_mode
                        and is_last_batch_of_epoch
                        and val_dataloader is not None
                        and not ran_mid_step_val
                    ):
                        val_metrics = evaluate_validation_loss(
                            model=model,
                            val_dataloader=val_dataloader,
                            task_type=cfg.task_type,
                            kl_weight=eff_kl,
                            edl_weight=cfg.edl_weight,
                            use_bf16=cfg.bf16,
                        )
                        avg_metrics.update(val_metrics)
                        if val_metrics["val_loss"] < best_val_loss:
                            best_val_loss = val_metrics["val_loss"]
                            best_ckpt_path = _save_best_checkpoint(
                                model=model,
                                optimizer=optimizer,
                                step=global_step,
                                output_dir=out_dir,
                                val_loss=best_val_loss,
                                scheduler=scheduler,
                                epoch=current_epoch + 1,
                            )
                            best_checkpoint = str(best_ckpt_path)

                    history.append(avg_metrics)
                    with history_file.open("a", encoding="utf-8") as hf:
                        hf.write(json.dumps(avg_metrics) + "\n")

                    if pbar is not None:
                        pbar.update(1)

                    if cfg.log_every > 0 and global_step % cfg.log_every == 0:
                        logger.info(
                            "epoch=%d step=%d/%d loss=%.4f lm_loss=%.4f edl_loss=%.4f norm_ratio=%.3f u_patient=%.3f conflict=%.3f lr=%.2e",
                            current_epoch + 1,
                            global_step,
                            planned_total_steps,
                            avg_metrics["loss"],
                            avg_metrics["lm_loss"],
                            avg_metrics["edl_loss"],
                            avg_metrics["norm_ratio"],
                            avg_metrics["u_patient"],
                            avg_metrics["conflict"],
                            avg_metrics["lr"],
                        )

                    at_pass_end = (
                        full_num_batches is not None
                        and (batch_idx_in_epoch + 1) >= full_num_batches
                    )
                    next_ep = current_epoch + 1 if at_pass_end else current_epoch
                    next_batches = 0 if at_pass_end else (batch_idx_in_epoch + 1)

                    # Rolling atomic resume backup every `backup_every` steps (e.g. every 200 steps)
                    if cfg.backup_every > 0 and global_step % cfg.backup_every == 0:
                        bkp = save_resume_backup(
                            model=model,
                            optimizer=optimizer,
                            step=global_step,
                            output_dir=out_dir,
                            epoch=next_ep,
                            batches_seen_in_epoch=next_batches,
                            scheduler=scheduler,
                            best_val_loss=best_val_loss,
                        )
                        resume_backup_path = str(bkp)

                    # Optional periodic step checkpoints when save_every > 0
                    if cfg.save_every > 0 and global_step % cfg.save_every == 0:
                        ckpt_path = save_checkpoint(
                            model,
                            optimizer,
                            global_step,
                            out_dir,
                            scheduler=scheduler,
                            epoch=next_ep,
                            batches_seen_in_epoch=next_batches,
                            best_val_loss=best_val_loss,
                        )
                        saved_checkpoints.append(str(ckpt_path))
                        last_saved_step = global_step

                    if step_cap is not None and global_step >= step_cap:
                        if not is_last_batch_of_epoch:
                            completed_full_epoch = False
                        hit_step_cap = True
                        break

            if not progressed:
                break

            # Save permanent epoch milestone at the completion of each epoch
            if epoch_mode and completed_full_epoch:
                epoch_num = current_epoch + 1
                ep_val_loss = history[-1].get("val_loss") if history else None
                ep_ckpt = save_epoch_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch_num,
                    step=global_step,
                    output_dir=out_dir,
                    scheduler=scheduler,
                    best_val_loss=best_val_loss,
                    val_loss=ep_val_loss,
                )
                saved_checkpoints.append(str(ep_ckpt))
                last_saved_step = global_step

                if cfg.backup_every > 0:
                    bkp = save_resume_backup(
                        model=model,
                        optimizer=optimizer,
                        step=global_step,
                        output_dir=out_dir,
                        epoch=epoch_num,
                        batches_seen_in_epoch=0,
                        scheduler=scheduler,
                        best_val_loss=best_val_loss,
                    )
                    resume_backup_path = str(bkp)

                logger.info(
                    "Completed epoch %d/%d at step %d -> saved %s%s",
                    epoch_num,
                    target_epochs,
                    global_step,
                    ep_ckpt.name,
                    f" (val_loss={ep_val_loss:.4f})" if ep_val_loss is not None else "",
                )

            current_epoch += 1
            resume_batches_seen = 0

            if hit_step_cap:
                break
    finally:
        if pbar is not None:
            pbar.close()

    # In step-capped runs (or non-epoch mode), guarantee the final step is saved
    if global_step > 0 and last_saved_step != global_step:
        ckpt_path = save_checkpoint(
            model,
            optimizer,
            global_step,
            out_dir,
            scheduler=scheduler,
            epoch=current_epoch,
            batches_seen_in_epoch=0,
            best_val_loss=best_val_loss,
        )
        saved_checkpoints.append(str(ckpt_path))

    return {
        "steps": global_step,
        "epochs": current_epoch,
        "history": history,
        "checkpoints": saved_checkpoints,
        "resume_backup": resume_backup_path,
        "best_val_loss": best_val_loss if best_checkpoint is not None else None,
        "best_checkpoint": best_checkpoint,
    }


def parse_args(argv: Optional[list[str]] = None) -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train HEMFMedLLM (Stage 1 / Stage 2).")
    parser.add_argument("--backbone-mode", default="pure_llm", choices=["pure_llm", "vlm_decoder_only", "native_vlm"])
    parser.add_argument("--llm-model-name", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--vlm-model-name", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--vit-model-name", default="google/siglip2-so400m-patch14-384")
    parser.add_argument("--cnn-model-name", default="convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384")
    parser.add_argument("--vision-mode", default="vit_cnn", choices=["vit_cnn", "vit_only", "cnn_only"])
    parser.add_argument("--grid-size", type=int, default=8)
    parser.add_argument("--token-budget", type=int, default=128)
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2])
    parser.add_argument("--no-lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--train-data", type=str, default=None)
    parser.add_argument("--val-data", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=".")
    parser.add_argument("--label-vocab", type=str, default=None)
    parser.add_argument("--task-type", type=str, default="multilabel")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--bridge-lr",
        type=float,
        default=None,
        help="Optional separate learning rate for HEMFBridge + vision SVA adapters (default: same as --lr).",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--num-epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--kl-weight", type=float, default=0.1)
    parser.add_argument("--kl-anneal-steps", type=int, default=500)
    parser.add_argument("--edl-weight", type=float, default=0.5)
    parser.add_argument("--rgb-drop-prob", type=float, default=0.0)
    parser.add_argument("--text-dropout-prob", type=float, default=None)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--backup-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="outputs/hemf_run")
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    return TrainConfig(
        backbone_mode=args.backbone_mode,
        llm_model_name=args.llm_model_name,
        vlm_model_name=args.vlm_model_name,
        vit_model_name=args.vit_model_name,
        cnn_model_name=args.cnn_model_name,
        vision_mode=args.vision_mode,
        grid_size=args.grid_size,
        token_budget=args.token_budget,
        stage=args.stage,
        use_lora=not args.no_lora,
        lora_r=args.lora_r,
        train_data=args.train_data,
        val_data=args.val_data,
        data_root=args.data_root,
        label_vocab=args.label_vocab,
        task_type=args.task_type,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        bridge_lr=args.bridge_lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        num_epochs=args.num_epochs,
        max_steps=args.max_steps,
        kl_weight=args.kl_weight,
        kl_anneal_steps=args.kl_anneal_steps,
        edl_weight=args.edl_weight,
        rgb_drop_prob=args.rgb_drop_prob,
        text_dropout_prob=args.text_dropout_prob,
        bf16=not args.no_bf16,
        gradient_checkpointing=not args.no_grad_ckpt,
        log_every=args.log_every,
        backup_every=args.backup_every,
        save_every=args.save_every,
        eval_every=args.eval_every,
        output_dir=args.output_dir,
        init_from=args.init_from,
        resume_from=args.resume_from,
        num_workers=args.num_workers,
        seed=args.seed,
    )


def main(argv: Optional[list[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = parse_args(argv)
    run_training(cfg)


if __name__ == "__main__":
    main()
