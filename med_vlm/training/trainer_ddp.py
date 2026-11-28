"""Multi-GPU DistributedDataParallel (DDP) 2-Stage Trainer for HEMFMedLLM.

Designed for multi-GPU setups (e.g. 4x NVIDIA L4 24GB on Kaggle Offline) launched via ``torchrun``:
- Rank-aware NCCL/Gloo process group lifecycle with per-process GPU pinning (``LOCAL_RANK``).
- Clean single-stream ``stdout`` logging + live ``tqdm`` progress bar strictly on Rank 0
  (zero duplicate bars, zero interleaved pink ``stderr`` boxes in Kaggle/Jupyter notebooks).
- ``_DistributedResumableEpochSampler`` supporting deterministic multi-GPU sharding and O(1)
  mid-epoch crash recovery from ``checkpoint_resume.pt``.
- ``ddp_model.no_sync()`` during gradient accumulation micro-steps + ``use_reentrant=False``
  gradient checkpointing + automatic inactive task-head freezing for zero-deadlock static DDP.
- Distributed sample-weighted validation across all GPUs and unwrapped Rank-0 atomic checkpoints
  100% compatible with single-GPU ``trainer.py`` and ``scripts/run_eval_checkpoint.py``.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import logging
import math
import os
import sys
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import Sampler, Subset

from med_vlm.models.hemf_llm import HEMFConfig, HEMFMedLLM
from med_vlm.training.checkpointing import (
    BEST_CHECKPOINT_FILENAME,
    load_resume_state,
    load_trainable_checkpoint,
    save_checkpoint,
    save_epoch_checkpoint,
    save_resume_backup,
)
from med_vlm.training.trainer import (
    TrainConfig,
    _build_cosine_schedule_with_warmup,
    _move_batch_to_device,
    _prepare_text_tensors,
    _save_best_checkpoint,
    _to_scalar,
    build_optimizer_param_groups,
    resolve_vocab_head_dims,
)

logger = logging.getLogger(__name__)


@dataclass
class DDPTrainConfig(TrainConfig):
    """Multi-GPU DDP extension of ``TrainConfig`` (``batch_size`` is per-GPU micro-batch size)."""

    ddp_backend: Optional[str] = None
    ddp_timeout_minutes: int = 30
    find_unused_parameters: bool = False


@dataclass
class DDPContext:
    """Runtime distributed topology and device state."""

    is_distributed: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    owns_process_group: bool = False

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


class _TqdmStdoutHandler(logging.Handler):
    """Logging handler routing Rank-0 messages via ``tqdm.write`` to ``sys.stdout``."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            try:
                from tqdm import tqdm

                tqdm.write(msg, file=sys.stdout)
            except Exception:
                sys.stdout.write(msg + "\n")
            sys.stdout.flush()
        except Exception:  # pragma: no cover
            self.handleError(record)


def configure_rank_logging(is_main_process: bool) -> None:
    """Configure clean stdout logging on Rank 0 and silence duplicate logs/bars on worker ranks."""
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)

    if is_main_process:
        handler = _TqdmStdoutHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [Rank 0] %(levelname)s %(message)s", datefmt="%H:%M:%S")
        )
        root.addHandler(handler)
        root.setLevel(logging.INFO)
    else:
        os.environ["TQDM_DISABLE"] = "1"
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        root.addHandler(logging.NullHandler())
        root.setLevel(logging.ERROR)
        try:
            import transformers

            transformers.utils.logging.set_verbosity_error()
            transformers.utils.logging.disable_progress_bar()
        except Exception:
            pass


def setup_ddp_context(
    backend: Optional[str] = None,
    timeout_minutes: int = 30,
) -> DDPContext:
    """Initialize (or attach to) the ``torch.distributed`` process group when launched with ``torchrun``."""
    cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0

    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        active_backend = str(dist.get_backend()).lower()
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, cuda_count or 1)))
        use_cuda = (
            cuda_count > 0
            and backend != "gloo"
            and active_backend != "gloo"
            and 0 <= local_rank < cuda_count
        )
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return DDPContext(
            is_distributed=world_size > 1,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            device=device,
            owns_process_group=False,
        )

    env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    env_rank = int(os.environ.get("RANK", "0"))
    env_local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if env_world_size > 1 or ("RANK" in os.environ and "LOCAL_RANK" in os.environ):
        can_use_nccl = cuda_count > 0 and 0 <= env_local_rank < cuda_count and env_world_size <= cuda_count
        chosen_backend = backend or ("nccl" if can_use_nccl else "gloo")
        use_cuda = (
            cuda_count > 0
            and chosen_backend != "gloo"
            and 0 <= env_local_rank < cuda_count
        )
        if use_cuda:
            torch.cuda.set_device(env_local_rank)
            device = torch.device(f"cuda:{env_local_rank}")
        else:
            device = torch.device("cpu")

        init_kwargs: dict[str, Any] = {
            "backend": chosen_backend,
            "timeout": timedelta(minutes=max(1, int(timeout_minutes))),
        }
        if chosen_backend == "nccl" and device.type == "cuda":
            sig = inspect.signature(dist.init_process_group)
            if "device_id" in sig.parameters:
                init_kwargs["device_id"] = device

        dist.init_process_group(**init_kwargs)
        return DDPContext(
            is_distributed=env_world_size > 1,
            rank=env_rank,
            local_rank=env_local_rank,
            world_size=env_world_size,
            device=device,
            owns_process_group=True,
        )

    use_single_cuda = cuda_count > 0 and backend != "gloo"
    device = torch.device("cuda:0" if use_single_cuda else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)
    return DDPContext(
        is_distributed=False,
        rank=0,
        local_rank=0,
        world_size=1,
        device=device,
        owns_process_group=False,
    )


def cleanup_ddp_context(ctx: DDPContext) -> None:
    """Destroy process group cleanly if owned by this trainer invocation."""
    if ctx.owns_process_group and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _ddp_barrier(ctx: DDPContext) -> None:
    if ctx.is_distributed and dist.is_available() and dist.is_initialized():
        if ctx.device.type == "cuda":
            dist.barrier(device_ids=[ctx.local_rank])
        else:
            dist.barrier()


class _DistributedResumableEpochSampler(Sampler[int]):
    """Deterministic multi-GPU epoch shuffler with even rank padding and O(1) mid-epoch skip."""

    def __init__(
        self,
        num_samples: int,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 42,
    ) -> None:
        if num_replicas < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        if not (0 <= rank < num_replicas):
            raise ValueError(f"rank {rank} out of range for num_replicas={num_replicas}")
        self.num_samples = int(num_samples)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.skip_samples = 0
        self.num_samples_per_rank = (
            math.ceil(self.num_samples / self.num_replicas) if self.num_samples > 0 else 0
        )
        self.total_size = self.num_samples_per_rank * self.num_replicas

    def set_epoch(self, epoch: int, skip_samples: int = 0) -> None:
        self.epoch = int(epoch)
        self.skip_samples = max(0, min(self.num_samples_per_rank, int(skip_samples)))

    def __iter__(self) -> Iterator[int]:
        if self.num_samples == 0:
            return iter(())
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        perm = torch.randperm(self.num_samples, generator=g).tolist()
        if len(perm) < self.total_size:
            pad_len = self.total_size - len(perm)
            if pad_len <= len(perm):
                perm = perm + perm[:pad_len]
            else:
                repeats = math.ceil(pad_len / len(perm))
                perm = perm + (perm * repeats)[:pad_len]
        rank_slice = perm[self.rank : self.total_size : self.num_replicas]
        return iter(rank_slice[self.skip_samples :])

    def __len__(self) -> int:
        return max(0, self.num_samples_per_rank - self.skip_samples)


def freeze_inactive_task_heads(model: nn.Module, task_type: str) -> None:
    """Freeze inactive evidential task heads so DDP never waits on unexecuted branch parameters."""
    bridge = getattr(model, "hemf_bridge", None)
    if bridge is None:
        return
    if task_type == "multilabel":
        inactive_attrs = ("global_dir_head", "local_dir_head", "belief_token_mlp_dir")
    else:
        inactive_attrs = ("global_beta_head", "local_beta_head", "belief_token_mlp_beta")
    for attr in inactive_attrs:
        submod = getattr(bridge, attr, None)
        if isinstance(submod, nn.Module):
            for p in submod.parameters():
                p.requires_grad = False


def _enable_ddp_gradient_checkpointing(llm: nn.Module) -> None:
    """Enable non-reentrant gradient checkpointing compatible with PyTorch DDP + ``no_sync()``."""
    if hasattr(llm, "gradient_checkpointing_enable"):
        try:
            llm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            llm.gradient_checkpointing_enable()
    if hasattr(llm, "enable_input_require_grads"):
        llm.enable_input_require_grads()


def _all_reduce_metrics_avg(
    metrics: dict[str, float],
    keys: tuple[str, ...],
    ctx: DDPContext,
) -> dict[str, float]:
    """Average scalar step metrics across all DDP ranks."""
    if not ctx.is_distributed or not dist.is_initialized():
        return dict(metrics)
    vec = torch.tensor(
        [float(metrics[k]) for k in keys],
        dtype=torch.float64,
        device=ctx.device,
    )
    dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    vec /= float(ctx.world_size)
    vals = vec.cpu().tolist()
    reduced = dict(metrics)
    for k, v in zip(keys, vals):
        reduced[k] = float(v)
    return reduced


def train_one_step_ddp(
    forward_model: nn.Module,
    raw_model: HEMFMedLLM,
    batch: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scheduler: Optional[Any] = None,
    kl_weight: float = 0.1,
    edl_weight: float = 0.5,
    task_type: str = "multilabel",
    grad_accum_steps: int = 1,
    max_grad_norm: float = 1.0,
    use_bf16: bool = False,
    step_optimizer: bool = True,
) -> dict[str, float]:
    """Execute one DDP micro-batch forward + backward (using ``no_sync`` until ``step_optimizer``)."""
    forward_model.train()
    if (
        getattr(raw_model, "backbone_mode", None) == "native_vlm"
        and "input_ids" not in batch
        and getattr(raw_model, "processor", None) is not None
        and "pil_images" in batch
    ):
        from med_vlm.data.prompting import prepare_native_vlm_inputs

        prepared = prepare_native_vlm_inputs(batch, raw_model.processor, training=True)
    else:
        prepared = _prepare_text_tensors(batch, getattr(raw_model, "tokenizer", None))
    moved = _move_batch_to_device(prepared, device)

    extra_kwargs: dict[str, Any] = {}
    if moved.get("pixel_values") is not None:
        extra_kwargs["pixel_values"] = moved["pixel_values"]
    if moved.get("image_grid_thw") is not None:
        extra_kwargs["image_grid_thw"] = moved["image_grid_thw"]

    autocast_enabled = bool(use_bf16 and device.type == "cuda")
    no_sync_fn = getattr(forward_model, "no_sync", None)
    sync_ctx = (
        no_sync_fn()
        if (callable(no_sync_fn) and not step_optimizer)
        else contextlib.nullcontext()
    )

    with sync_ctx:
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled
        ):
            out = forward_model(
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
            raise ValueError(
                "Model forward returned loss=None; ensure labels or aux_labels are provided."
            )

        scaled_loss = out.loss / float(max(1, grad_accum_steps))
        scaled_loss.backward()

    if step_optimizer:
        trainable = [p for p in raw_model.parameters() if p.requires_grad and p.grad is not None]
        if max_grad_norm > 0 and trainable:
            torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()

    u_pat_logged = (
        out.u_patient_scalar
        if getattr(out, "u_patient_scalar", None) is not None
        else out.u_patient
    )
    return {
        "loss": _to_scalar(out.loss),
        "lm_loss": _to_scalar(out.lm_loss),
        "edl_loss": _to_scalar(out.edl_loss),
        "norm_ratio": _to_scalar(out.norm_ratio),
        "u_patient": _to_scalar(u_pat_logged),
        "conflict": _to_scalar(out.conflict),
    }


@torch.no_grad()
def evaluate_validation_loss_ddp(
    raw_model: HEMFMedLLM,
    val_dataloader: Iterable[dict[str, Any]],
    ctx: DDPContext,
    task_type: str = "multilabel",
    kl_weight: float = 0.1,
    edl_weight: float = 0.5,
    use_bf16: bool = False,
) -> dict[str, float]:
    """Evaluate sample-weighted validation loss across all DDP ranks using unwrapped ``raw_model``."""
    was_training = raw_model.training
    raw_model.eval()
    device = ctx.device
    autocast_enabled = bool(use_bf16 and device.type == "cuda")

    sum_loss = 0.0
    sum_lm_loss = 0.0
    sum_edl_loss = 0.0
    sample_count = 0.0

    try:
        for batch in val_dataloader:
            if (
                getattr(raw_model, "backbone_mode", None) == "native_vlm"
                and "input_ids" not in batch
                and getattr(raw_model, "processor", None) is not None
                and "pil_images" in batch
            ):
                from med_vlm.data.prompting import prepare_native_vlm_inputs

                prepared = prepare_native_vlm_inputs(batch, raw_model.processor, training=True)
            else:
                prepared = _prepare_text_tensors(batch, getattr(raw_model, "tokenizer", None))
            moved = _move_batch_to_device(prepared, device)

            extra_kwargs: dict[str, Any] = {}
            if moved.get("pixel_values") is not None:
                extra_kwargs["pixel_values"] = moved["pixel_values"]
            if moved.get("image_grid_thw") is not None:
                extra_kwargs["image_grid_thw"] = moved["image_grid_thw"]

            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled
            ):
                out = raw_model(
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
            input_ids = moved.get("input_ids")
            bs = float(input_ids.shape[0]) if isinstance(input_ids, torch.Tensor) else 1.0
            sum_loss += _to_scalar(out.loss) * bs
            sum_lm_loss += _to_scalar(out.lm_loss) * bs
            sum_edl_loss += _to_scalar(out.edl_loss) * bs
            sample_count += bs
    finally:
        raw_model.train(was_training if was_training else True)

    totals = torch.tensor(
        [sum_loss, sum_lm_loss, sum_edl_loss, sample_count],
        dtype=torch.float64,
        device=device,
    )
    if ctx.is_distributed and dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)

    tot_loss, tot_lm, tot_edl, tot_count = totals.cpu().tolist()
    if tot_count <= 0.0:
        return {
            "val_loss": float("nan"),
            "val_lm_loss": float("nan"),
            "val_edl_loss": float("nan"),
        }
    return {
        "val_loss": float(tot_loss / tot_count),
        "val_lm_loss": float(tot_lm / tot_count),
        "val_edl_loss": float(tot_edl / tot_count),
    }


def run_training_ddp(
    cfg: DDPTrainConfig | TrainConfig,
    model: Optional[HEMFMedLLM] = None,
    dataloader: Optional[Iterable[dict[str, Any]]] = None,
    val_dataloader: Optional[Iterable[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Run multi-GPU DDP Stage 1 or Stage 2 training with Rank-0 progress bar & atomic checkpoints."""
    ddp_backend = getattr(cfg, "ddp_backend", None)
    ddp_timeout = int(getattr(cfg, "ddp_timeout_minutes", 30))
    find_unused = bool(getattr(cfg, "find_unused_parameters", False))

    ctx = setup_ddp_context(backend=ddp_backend, timeout_minutes=ddp_timeout)
    configure_rank_logging(ctx.is_main_process)

    try:
        torch.manual_seed(cfg.seed)
        if ctx.device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.seed)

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
            raw_model = HEMFMedLLM(hemf_cfg)
            raw_model = raw_model.to(ctx.device)
        else:
            raw_model = model.to(ctx.device)

        raw_model.configure_training_stage(
            stage=cfg.stage,
            use_lora=cfg.use_lora,
            lora_r=cfg.lora_r,
        )
        freeze_inactive_task_heads(raw_model, cfg.task_type)

        if cfg.gradient_checkpointing:
            _enable_ddp_gradient_checkpointing(raw_model.llm)

        if cfg.init_from:
            load_trainable_checkpoint(raw_model, cfg.init_from, map_location="cpu")

        vit_transform = None
        cnn_transform = None
        eff_workers = cfg.num_workers if ctx.device.type == "cuda" else 0
        if dataloader is None or (val_dataloader is None and cfg.val_data):
            from torch.utils.data import DataLoader

            from med_vlm.data.unified_dataset import (
                MultiImageCollator,
                UnifiedMedicalDataset,
                build_vision_transforms,
            )

            vit_transform, cnn_transform = build_vision_transforms(image_size=384)

        epoch_sampler: Optional[_DistributedResumableEpochSampler] = None
        full_num_batches: Optional[int] = None

        if dataloader is None:
            if not cfg.train_data or not cfg.label_vocab:
                raise ValueError(
                    "train_data and label_vocab are required when dataloader is not injected."
                )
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
                seed=cfg.seed + ctx.rank * 10007,
                return_pil_images=(cfg.backbone_mode == "native_vlm"),
            )
            epoch_sampler = _DistributedResumableEpochSampler(
                len(dataset),
                num_replicas=ctx.world_size,
                rank=ctx.rank,
                seed=cfg.seed,
            )
            full_num_batches = math.ceil(
                epoch_sampler.num_samples_per_rank / max(1, cfg.batch_size)
            )
            dl_kwargs: dict[str, Any] = {
                "batch_size": cfg.batch_size,
                "sampler": epoch_sampler,
                "num_workers": eff_workers,
                "pin_memory": (ctx.device.type == "cuda"),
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
                deterministic_per_index=True,
            )
            val_shard: Any = (
                Subset(val_dataset, list(range(ctx.rank, len(val_dataset), ctx.world_size)))
                if ctx.world_size > 1
                else val_dataset
            )
            val_dl_kwargs: dict[str, Any] = {
                "batch_size": cfg.batch_size,
                "shuffle": False,
                "num_workers": eff_workers,
                "pin_memory": (ctx.device.type == "cuda"),
                "collate_fn": MultiImageCollator(),
            }
            if eff_workers > 0:
                val_dl_kwargs["persistent_workers"] = True
                val_dl_kwargs["prefetch_factor"] = 2
            val_dataloader = DataLoader(val_shard, **val_dl_kwargs)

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

        eff_warmup = (
            min(cfg.warmup_steps, max(1, planned_total_steps // 5))
            if planned_total_steps < cfg.warmup_steps
            else cfg.warmup_steps
        )

        param_groups = build_optimizer_param_groups(
            raw_model,
            cfg.weight_decay,
            lr=cfg.lr,
            bridge_lr=cfg.bridge_lr,
        )
        optimizer = AdamW(param_groups, lr=cfg.lr)
        if cfg.bridge_lr is not None and ctx.is_main_process:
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
                model=raw_model,
                ckpt_path=cfg.resume_from,
                optimizer=optimizer,
                scheduler=scheduler,
                map_location="cpu",
            )
            global_step = int(resume_state["step"])
            start_epoch = int(resume_state["epoch"])
            resume_batches_seen = int(resume_state["batches_seen_in_epoch"])
            if (
                full_num_batches is not None
                and full_num_batches > 0
                and resume_batches_seen >= full_num_batches
            ):
                start_epoch += resume_batches_seen // full_num_batches
                resume_batches_seen = resume_batches_seen % full_num_batches
            if resume_state["best_val_loss"] is not None:
                best_val_loss = float(resume_state["best_val_loss"])

        if ctx.is_distributed:
            ddp_sig = inspect.signature(DDP.__init__).parameters
            ddp_kwargs: dict[str, Any] = {
                "find_unused_parameters": find_unused,
            }
            if "forward_sync_buffers" in ddp_sig:
                ddp_kwargs["forward_sync_buffers"] = False
            else:
                ddp_kwargs["broadcast_buffers"] = False
            if ctx.device.type == "cuda":
                ddp_kwargs["device_ids"] = [ctx.local_rank]
                ddp_kwargs["output_device"] = ctx.local_rank
            forward_model: nn.Module = DDP(raw_model, **ddp_kwargs)
        else:
            forward_model = raw_model

        out_dir = Path(cfg.output_dir)
        if ctx.is_main_process:
            out_dir.mkdir(parents=True, exist_ok=True)
            cfg_dict = asdict(cfg)
            cfg_dict["world_size"] = ctx.world_size
            cfg_dict["global_effective_batch_size"] = (
                cfg.batch_size * ctx.world_size * accum
            )
            with (out_dir / "train_config.json").open("w", encoding="utf-8") as f:
                json.dump(cfg_dict, f, indent=2)

            gpu_label = (
                torch.cuda.get_device_name(ctx.local_rank)
                if ctx.device.type == "cuda"
                else "CPU"
            )
            trainable_cnt = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
            logger.info(
                "DDP Ready | world_size=%d (%s) | stage=%d | mode=%s | trainable_params=%.2fM | "
                "per_gpu_bs=%d x %d GPUs x accum=%d => global_bs=%d | planned_steps=%d",
                ctx.world_size,
                gpu_label,
                cfg.stage,
                cfg.backbone_mode,
                trainable_cnt / 1e6,
                cfg.batch_size,
                ctx.world_size,
                accum,
                cfg.batch_size * ctx.world_size * accum,
                planned_total_steps,
            )

        _ddp_barrier(ctx)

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

        pbar = None
        if ctx.is_main_process:
            try:
                from tqdm import tqdm

                is_tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
                pbar = tqdm(
                    total=planned_total_steps,
                    initial=global_step,
                    desc=f"DDP[{ctx.world_size}xGPU] S{cfg.stage} ({cfg.backbone_mode})",
                    unit="step",
                    file=sys.stdout,
                    dynamic_ncols=is_tty,
                    ncols=None if is_tty else 118,
                    mininterval=0.5 if is_tty else 2.0,
                    smoothing=0.1,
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

                    metrics = train_one_step_ddp(
                        forward_model=forward_model,
                        raw_model=raw_model,
                        batch=batch,
                        optimizer=optimizer,
                        device=ctx.device,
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

                    if should_step:
                        local_avg: dict[str, float] = {
                            k: accum_metrics[k] / float(max(1, accum_count))
                            for k in metric_keys
                        }
                        avg_metrics = _all_reduce_metrics_avg(local_avg, metric_keys, ctx)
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
                            val_metrics = evaluate_validation_loss_ddp(
                                raw_model=raw_model,
                                val_dataloader=val_dataloader,
                                ctx=ctx,
                                task_type=cfg.task_type,
                                kl_weight=eff_kl,
                                edl_weight=cfg.edl_weight,
                                use_bf16=cfg.bf16,
                            )
                            ran_mid_step_val = True
                            avg_metrics.update(val_metrics)
                            if val_metrics["val_loss"] < best_val_loss:
                                best_val_loss = val_metrics["val_loss"]
                                if ctx.is_main_process:
                                    best_ckpt_path = _save_best_checkpoint(
                                        model=raw_model,
                                        optimizer=optimizer,
                                        step=global_step,
                                        output_dir=out_dir,
                                        val_loss=best_val_loss,
                                        scheduler=scheduler,
                                        epoch=current_epoch + 1,
                                    )
                                    best_checkpoint = str(best_ckpt_path)
                                else:
                                    best_checkpoint = str(out_dir / BEST_CHECKPOINT_FILENAME)
                                _ddp_barrier(ctx)

                        if (
                            epoch_mode
                            and is_last_batch_of_epoch
                            and val_dataloader is not None
                            and not ran_mid_step_val
                        ):
                            val_metrics = evaluate_validation_loss_ddp(
                                raw_model=raw_model,
                                val_dataloader=val_dataloader,
                                ctx=ctx,
                                task_type=cfg.task_type,
                                kl_weight=eff_kl,
                                edl_weight=cfg.edl_weight,
                                use_bf16=cfg.bf16,
                            )
                            avg_metrics.update(val_metrics)
                            if val_metrics["val_loss"] < best_val_loss:
                                best_val_loss = val_metrics["val_loss"]
                                if ctx.is_main_process:
                                    best_ckpt_path = _save_best_checkpoint(
                                        model=raw_model,
                                        optimizer=optimizer,
                                        step=global_step,
                                        output_dir=out_dir,
                                        val_loss=best_val_loss,
                                        scheduler=scheduler,
                                        epoch=current_epoch + 1,
                                    )
                                    best_checkpoint = str(best_ckpt_path)
                                else:
                                    best_checkpoint = str(out_dir / BEST_CHECKPOINT_FILENAME)
                                _ddp_barrier(ctx)

                        history.append(avg_metrics)
                        if ctx.is_main_process:
                            with history_file.open("a", encoding="utf-8") as hf:
                                hf.write(json.dumps(avg_metrics) + "\n")
                                hf.flush()

                            if pbar is not None:
                                pbar.set_postfix(
                                    ep=f"{current_epoch + 1}/{target_epochs}"
                                    if epoch_mode
                                    else str(current_epoch + 1),
                                    loss=f"{avg_metrics['loss']:.3f}",
                                    lm=f"{avg_metrics['lm_loss']:.3f}",
                                    edl=f"{avg_metrics['edl_loss']:.3f}",
                                    u=f"{avg_metrics['u_patient']:.2f}",
                                    lr=f"{avg_metrics['lr']:.1e}",
                                    refresh=False,
                                )
                                pbar.update(1)

                            if cfg.log_every > 0 and global_step % cfg.log_every == 0:
                                val_str = (
                                    f" val_loss={avg_metrics['val_loss']:.4f}"
                                    if "val_loss" in avg_metrics
                                    else ""
                                )
                                logger.info(
                                    "epoch=%d step=%d/%d loss=%.4f lm_loss=%.4f edl_loss=%.4f "
                                    "norm_ratio=%.3f u_patient=%.3f conflict=%.3f lr=%.2e%s",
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
                                    val_str,
                                )

                        at_pass_end = (
                            full_num_batches is not None
                            and (batch_idx_in_epoch + 1) >= full_num_batches
                        )
                        next_ep = current_epoch + 1 if at_pass_end else current_epoch
                        next_batches = 0 if at_pass_end else (batch_idx_in_epoch + 1)

                        if cfg.backup_every > 0 and global_step % cfg.backup_every == 0:
                            if ctx.is_main_process:
                                bkp = save_resume_backup(
                                    model=raw_model,
                                    optimizer=optimizer,
                                    step=global_step,
                                    output_dir=out_dir,
                                    epoch=next_ep,
                                    batches_seen_in_epoch=next_batches,
                                    scheduler=scheduler,
                                    best_val_loss=best_val_loss,
                                )
                                resume_backup_path = str(bkp)
                            _ddp_barrier(ctx)

                        if cfg.save_every > 0 and global_step % cfg.save_every == 0:
                            if ctx.is_main_process:
                                ckpt_path = save_checkpoint(
                                    raw_model,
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
                            _ddp_barrier(ctx)

                        if step_cap is not None and global_step >= step_cap:
                            if not is_last_batch_of_epoch:
                                completed_full_epoch = False
                            hit_step_cap = True
                            break

                if not progressed:
                    break

                if epoch_mode and completed_full_epoch:
                    epoch_num = current_epoch + 1
                    ep_val_loss = history[-1].get("val_loss") if history else None
                    if ctx.is_main_process:
                        ep_ckpt = save_epoch_checkpoint(
                            model=raw_model,
                            optimizer=optimizer,
                            epoch=epoch_num,
                            step=global_step,
                            output_dir=out_dir,
                            scheduler=scheduler,
                            best_val_loss=best_val_loss,
                            val_loss=ep_val_loss,
                        )
                        saved_checkpoints.append(str(ep_ckpt))

                        if cfg.backup_every > 0:
                            bkp = save_resume_backup(
                                model=raw_model,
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
                    last_saved_step = global_step
                    _ddp_barrier(ctx)

                current_epoch += 1
                resume_batches_seen = 0

                if hit_step_cap:
                    break
        finally:
            if pbar is not None:
                pbar.close()

        if global_step > 0 and last_saved_step != global_step:
            if ctx.is_main_process:
                ckpt_path = save_checkpoint(
                    raw_model,
                    optimizer,
                    global_step,
                    out_dir,
                    scheduler=scheduler,
                    epoch=current_epoch,
                    batches_seen_in_epoch=0,
                    best_val_loss=best_val_loss,
                )
                saved_checkpoints.append(str(ckpt_path))
            _ddp_barrier(ctx)

        return {
            "steps": global_step,
            "epochs": current_epoch,
            "world_size": ctx.world_size,
            "history": history,
            "checkpoints": saved_checkpoints,
            "resume_backup": resume_backup_path,
            "best_val_loss": best_val_loss if best_checkpoint is not None else None,
            "best_checkpoint": best_checkpoint,
        }
    finally:
        cleanup_ddp_context(ctx)


def parse_args_ddp(argv: Optional[list[str]] = None) -> DDPTrainConfig:
    parser = argparse.ArgumentParser(
        description="Multi-GPU DDP Trainer for HEMFMedLLM (launch with torchrun)."
    )
    parser.add_argument(
        "--backbone-mode",
        default="pure_llm",
        choices=["pure_llm", "vlm_decoder_only", "native_vlm"],
    )
    parser.add_argument("--llm-model-name", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--vlm-model-name", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--vit-model-name", default="google/siglip2-so400m-patch14-384")
    parser.add_argument(
        "--cnn-model-name",
        default="convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384",
    )
    parser.add_argument(
        "--vision-mode", default="vit_cnn", choices=["vit_cnn", "vit_only", "cnn_only"]
    )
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
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Per-GPU micro-batch size (global_batch = batch_size * world_size * grad_accum_steps).",
    )
    parser.add_argument("--grad-accum-steps", type=int, default=2)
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
    parser.add_argument("--output-dir", type=str, default="outputs/hemf_ddp_run")
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--ddp-backend",
        type=str,
        default=None,
        choices=["nccl", "gloo"],
        help="Distributed backend override (defaults to nccl on CUDA, gloo on CPU).",
    )
    parser.add_argument("--ddp-timeout-minutes", type=int, default=30)
    parser.add_argument("--find-unused-parameters", action="store_true")
    args = parser.parse_args(argv)
    return DDPTrainConfig(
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
        ddp_backend=args.ddp_backend,
        ddp_timeout_minutes=args.ddp_timeout_minutes,
        find_unused_parameters=args.find_unused_parameters,
    )


def main(argv: Optional[list[str]] = None) -> None:
    cfg = parse_args_ddp(argv)
    run_training_ddp(cfg)


if __name__ == "__main__":
    main()
