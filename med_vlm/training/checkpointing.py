"""Checkpoint saving, discovery, and loading utilities for HEMFMedLLM."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from med_vlm.models.hemf_llm import HEMFMedLLM

logger = logging.getLogger(__name__)

_CHECKPOINT_EPOCH_RE = re.compile(r"^checkpoint_epoch_(\d+)\.pt$")
_CHECKPOINT_STEP_RE = re.compile(r"^checkpoint_step_(\d+)\.pt$")
RESUME_BACKUP_FILENAME = "checkpoint_resume.pt"
BEST_CHECKPOINT_FILENAME = "checkpoint_best.pt"


def _collect_trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    trainable_state = {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    # Always preserve TargetMatchedRMSNorm frozen buffers
    for name, buf in model.named_buffers():
        if "target_norm" in name:
            trainable_state[name] = buf.detach().cpu()
    return trainable_state


def _atomic_torch_save(payload: dict[str, Any], dst_path: Path) -> Path:
    """Write checkpoint atomically via a temporary sibling file and os.replace."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.name}.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, dst_path)
    return dst_path


def _build_payload(
    model: HEMFMedLLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    scheduler: Optional[Any] = None,
    epoch: Optional[int] = None,
    batches_seen_in_epoch: int = 0,
    best_val_loss: Optional[float] = None,
    val_loss: Optional[float] = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "step": int(step),
        "epoch": int(epoch) if epoch is not None else 0,
        "batches_seen_in_epoch": int(batches_seen_in_epoch),
        "backbone_mode": getattr(model, "backbone_mode", None),
        "trainable_state_dict": _collect_trainable_state(model),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": torch.get_rng_state(),
    }
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if best_val_loss is not None and best_val_loss < float("inf"):
        payload["best_val_loss"] = float(best_val_loss)
    if val_loss is not None:
        payload["val_loss"] = float(val_loss)
    return payload


def save_checkpoint(
    model: HEMFMedLLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    output_dir: str | Path,
    scheduler: Optional[Any] = None,
    epoch: Optional[int] = None,
    batches_seen_in_epoch: int = 0,
    best_val_loss: Optional[float] = None,
) -> Path:
    """Save step checkpoint ``checkpoint_step_<step>.pt`` atomically to disk."""
    out_path = Path(output_dir)
    ckpt_file = out_path / f"checkpoint_step_{step}.pt"
    payload = _build_payload(
        model=model,
        optimizer=optimizer,
        step=step,
        scheduler=scheduler,
        epoch=epoch,
        batches_seen_in_epoch=batches_seen_in_epoch,
        best_val_loss=best_val_loss,
    )
    return _atomic_torch_save(payload, ckpt_file)


def save_epoch_checkpoint(
    model: HEMFMedLLM,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    output_dir: str | Path,
    scheduler: Optional[Any] = None,
    best_val_loss: Optional[float] = None,
    val_loss: Optional[float] = None,
) -> Path:
    """Save permanent end-of-epoch milestone ``checkpoint_epoch_<epoch>.pt``."""
    out_path = Path(output_dir)
    ckpt_file = out_path / f"checkpoint_epoch_{epoch}.pt"
    payload = _build_payload(
        model=model,
        optimizer=optimizer,
        step=step,
        scheduler=scheduler,
        epoch=epoch,
        batches_seen_in_epoch=0,
        best_val_loss=best_val_loss,
        val_loss=val_loss,
    )
    return _atomic_torch_save(payload, ckpt_file)


def save_resume_backup(
    model: HEMFMedLLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    output_dir: str | Path,
    epoch: int = 0,
    batches_seen_in_epoch: int = 0,
    scheduler: Optional[Any] = None,
    best_val_loss: Optional[float] = None,
) -> Path:
    """Atomically overwrite ``checkpoint_resume.pt`` for crash-safe mid-epoch recovery."""
    out_path = Path(output_dir)
    ckpt_file = out_path / RESUME_BACKUP_FILENAME
    payload = _build_payload(
        model=model,
        optimizer=optimizer,
        step=step,
        scheduler=scheduler,
        epoch=epoch,
        batches_seen_in_epoch=batches_seen_in_epoch,
        best_val_loss=best_val_loss,
    )
    return _atomic_torch_save(payload, ckpt_file)


def find_latest_checkpoint(
    stage_dir: str | Path,
    prefer_best: bool = False,
) -> Optional[Path]:
    """Locate the target checkpoint in ``stage_dir``.

    Priority order:
    1. ``checkpoint_best.pt`` when ``prefer_best=True`` and the file exists.
    2. Highest numeric ``checkpoint_epoch_<E>.pt``.
    3. Highest numeric ``checkpoint_step_<N>.pt``.
    4. ``checkpoint_best.pt`` or ``checkpoint_resume.pt`` if present.
    """
    stage_path = Path(stage_dir)
    if not stage_path.is_dir():
        return None

    best_file = stage_path / BEST_CHECKPOINT_FILENAME
    if prefer_best and best_file.is_file():
        return best_file

    epoch_candidates: list[tuple[int, Path]] = []
    step_candidates: list[tuple[int, Path]] = []
    for entry in stage_path.iterdir():
        if not entry.is_file():
            continue
        m_ep = _CHECKPOINT_EPOCH_RE.match(entry.name)
        if m_ep is not None:
            epoch_candidates.append((int(m_ep.group(1)), entry))
            continue
        m_st = _CHECKPOINT_STEP_RE.match(entry.name)
        if m_st is not None:
            step_candidates.append((int(m_st.group(1)), entry))

    if epoch_candidates:
        epoch_candidates.sort(key=lambda item: item[0])
        return epoch_candidates[-1][1]

    if step_candidates:
        step_candidates.sort(key=lambda item: item[0])
        return step_candidates[-1][1]

    if best_file.is_file():
        return best_file

    resume_file = stage_path / RESUME_BACKUP_FILENAME
    if resume_file.is_file():
        return resume_file

    return None


def load_trainable_checkpoint(
    model: nn.Module,
    ckpt_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[list[str], list[str]]:
    """Load a trainable-parameter checkpoint into ``model`` with ``strict=False``.

    Supports both full checkpoint dictionaries containing ``"trainable_state_dict"``
    and raw state dicts. Returns ``(missing_keys, unexpected_keys)``.
    """
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    state_dict = (
        ckpt["trainable_state_dict"]
        if isinstance(ckpt, dict) and "trainable_state_dict" in ckpt
        else ckpt
    )
    incompatible = model.load_state_dict(state_dict, strict=False)
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys)


def load_resume_state(
    model: nn.Module,
    ckpt_path: str | Path,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Restore full training state (model, optimizer, scheduler, RNG) and return resume metadata."""
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    if isinstance(ckpt, dict) and "trainable_state_dict" in ckpt:
        state_dict = ckpt["trainable_state_dict"]
    else:
        state_dict = ckpt
    model.load_state_dict(state_dict, strict=False)

    if not isinstance(ckpt, dict):
        return {
            "step": 0,
            "epoch": 0,
            "batches_seen_in_epoch": 0,
            "best_val_loss": None,
        }

    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        try:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        except (ValueError, KeyError, RuntimeError) as exc:
            logger.warning("Skipping optimizer state restore from %s: %s", ckpt_path, exc)

    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        try:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        except (ValueError, KeyError, RuntimeError) as exc:
            logger.warning("Skipping scheduler state restore from %s: %s", ckpt_path, exc)

    if ckpt.get("rng_state") is not None:
        rng_state = ckpt["rng_state"]
        if isinstance(rng_state, torch.Tensor):
            torch.set_rng_state(rng_state.to(device="cpu", dtype=torch.uint8))

    raw_best = ckpt.get("best_val_loss", ckpt.get("val_loss"))
    return {
        "step": int(ckpt.get("step", 0)),
        "epoch": int(ckpt.get("epoch", 0)),
        "batches_seen_in_epoch": int(ckpt.get("batches_seen_in_epoch", 0)),
        "best_val_loss": float(raw_best) if raw_best is not None else None,
    }


def load_checkpoint_for_resume(
    model: nn.Module,
    ckpt_path: str | Path,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    map_location: str | torch.device = "cpu",
) -> int:
    """Restore full training state and return saved global optimizer step."""
    state = load_resume_state(
        model=model,
        ckpt_path=ckpt_path,
        optimizer=optimizer,
        scheduler=scheduler,
        map_location=map_location,
    )
    return int(state["step"])
