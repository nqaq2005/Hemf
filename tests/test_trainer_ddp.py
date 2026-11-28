"""Tests for multi-GPU DDP trainer (trainer_ddp.py), Kaggle L4x4 config, and offline model loading."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from med_vlm.models.hemf_llm import HEMFConfig, HEMFMedLLM
from med_vlm.models.vision_sva import HeterogeneousVisionSVA
from med_vlm.training.checkpointing import load_trainable_checkpoint
from med_vlm.training.trainer_ddp import (
    DDPTrainConfig,
    _DistributedResumableEpochSampler,
    freeze_inactive_task_heads,
    parse_args_ddp,
    run_training_ddp,
)
from scripts.launch_from_config import build_train_argv, load_hardware_config, main as launch_main

REPO_ROOT = Path(__file__).resolve().parent.parent


class _TinyTokenizer:
    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        tokens = [min(self.vocab_size - 1, 10 + (ord(c) % 50)) for c in text[:8]] or [10]
        if add_special_tokens:
            tokens = [self.bos_token_id, *tokens]
        return {"input_ids": tokens}


def _make_tiny_hemf_model(stage: int = 1, seed: int = 42) -> HEMFMedLLM:
    torch.manual_seed(seed)
    qwen_cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    cfg = HEMFConfig(
        backbone_mode="pure_llm",
        vision_dim=64,
        grid_size=4,
        num_classes=6,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(cfg, llm=Qwen2ForCausalLM(qwen_cfg), tokenizer=_TinyTokenizer(128))
    model.configure_training_stage(stage, use_lora=True, lora_r=4)
    return model


def _make_sft_batch(scale: float = 1.0, batch_size: int = 2) -> dict[str, Any]:
    g = torch.Generator().manual_seed(int(scale * 100))
    input_ids = torch.randint(4, 100, (batch_size, 8), generator=g, dtype=torch.long)
    labels = input_ids.clone()
    # Mask first 4 tokens as prompt (-100) so question_emb / question_proj is exercised
    labels[:, :4] = -100
    aux = torch.zeros((batch_size, 6), dtype=torch.float32)
    aux[:, 0] = 1.0
    return {
        "vit_pixels": torch.randn((batch_size, 2, 3, 32, 32), generator=g) * scale,
        "cnn_pixels": torch.randn((batch_size, 2, 3, 32, 32), generator=g) * scale,
        "modality_ids": torch.tensor([[0, 1]] * batch_size, dtype=torch.long),
        "image_mask": torch.ones((batch_size, 2), dtype=torch.bool),
        "input_ids": input_ids,
        "attention_mask": torch.ones((batch_size, 8), dtype=torch.long),
        "labels": labels,
        "aux_labels": aux,
    }


def test_l4_x4_kaggle_config_parses_with_global_effective_batch_32() -> None:
    cfg = load_hardware_config(
        REPO_ROOT / "configs/hardware/l4_x4_kaggle.yaml",
        experiment_path=REPO_ROOT / "configs/experiments/dental_hemf.yaml",
    )
    assert cfg["hardware"]["ddp"] is True
    assert cfg["hardware"]["num_gpus"] == 4

    for stage, expected_per_gpu_bs in ((1, 4), (2, 2)):
        for mode in ("pure_llm", "vlm_decoder_only", "native_vlm"):
            argv = build_train_argv(cfg, stage=stage, backbone_mode=mode)
            parsed = parse_args_ddp(argv)
            assert parsed.stage == stage
            assert parsed.backbone_mode == mode
            assert parsed.batch_size == expected_per_gpu_bs
            global_bs = parsed.batch_size * cfg["hardware"]["num_gpus"] * parsed.grad_accum_steps
            assert global_bs == 32


def test_launch_from_config_ddp_and_offline_model_overrides(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rc = launch_main(
        [
            "--config",
            str(REPO_ROOT / "configs/hardware/l4_x4_kaggle.yaml"),
            "--experiment",
            str(REPO_ROOT / "configs/experiments/dental_hemf.yaml"),
            "--stage",
            "all",
            "--backbone-mode",
            "pure_llm",
            "--llm-model-name",
            "/kaggle/input/med-vlm-offline/models/Qwen2.5-3B-Instruct",
            "--vit-model-name",
            "/kaggle/input/med-vlm-offline/models/siglip2-so400m-patch14-384",
            "--cnn-model-name",
            "/kaggle/input/med-vlm-offline/models/convnext_large_mlp",
            "--output-root",
            str(tmp_path),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "--nproc_per_node=4" in out
    assert "med_vlm.training.trainer_ddp" in out
    assert "/kaggle/input/med-vlm-offline/models/Qwen2.5-3B-Instruct" in out
    assert "/kaggle/input/med-vlm-offline/models/siglip2-so400m-patch14-384" in out
    assert "/kaggle/input/med-vlm-offline/models/convnext_large_mlp" in out
    assert "checkpoint_best.pt" in out


def test_distributed_resumable_epoch_sampler_even_sharding_and_skip() -> None:
    # 10 samples across 4 GPUs -> ceil(10/4) = 3 samples per rank (total_size = 12)
    samplers = [
        _DistributedResumableEpochSampler(num_samples=10, num_replicas=4, rank=r, seed=99)
        for r in range(4)
    ]
    for s in samplers:
        s.set_epoch(0)
        assert len(s) == 3

    shards_ep0 = [list(s) for s in samplers]
    assert all(len(sh) == 3 for sh in shards_ep0)
    # Union of all 4 shards must cover every dataset index 0..9
    union_ep0 = {idx for sh in shards_ep0 for idx in sh}
    assert union_ep0 == set(range(10))

    # Epoch 1 changes deterministic order
    for s in samplers:
        s.set_epoch(1)
    shards_ep1 = [list(s) for s in samplers]
    assert shards_ep1 != shards_ep0

    # Mid-epoch skip_samples=2 leaves exact remaining tail per rank
    for r, s in enumerate(samplers):
        s.set_epoch(1, skip_samples=2)
        assert len(s) == 1
        assert list(s) == shards_ep1[r][2:]


def test_freeze_inactive_task_heads_prevents_unused_ddp_params() -> None:
    model_ml = _make_tiny_hemf_model(stage=1)
    freeze_inactive_task_heads(model_ml, "multilabel")
    assert model_ml.hemf_bridge is not None
    assert all(p.requires_grad for p in model_ml.hemf_bridge.global_beta_head.parameters())
    assert all(not p.requires_grad for p in model_ml.hemf_bridge.global_dir_head.parameters())
    assert all(not p.requires_grad for p in model_ml.hemf_bridge.local_dir_head.parameters())
    assert all(not p.requires_grad for p in model_ml.hemf_bridge.belief_token_mlp_dir.parameters())

    model_dir = _make_tiny_hemf_model(stage=1)
    freeze_inactive_task_heads(model_dir, "dirichlet")
    assert model_dir.hemf_bridge is not None
    assert all(p.requires_grad for p in model_dir.hemf_bridge.global_dir_head.parameters())
    assert all(not p.requires_grad for p in model_dir.hemf_bridge.global_beta_head.parameters())
    assert all(not p.requires_grad for p in model_dir.hemf_bridge.local_beta_head.parameters())
    assert all(
        not p.requires_grad for p in model_dir.hemf_bridge.belief_token_mlp_beta.parameters()
    )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_worker_entry(rank: int, world_size: int, port: int, out_dir_str: str) -> None:
    import os

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        model = _make_tiny_hemf_model(stage=2, seed=42)
        # Rank 0 and Rank 1 receive different data scales so we verify true DDP gradient & metric reduction!
        rank_scale = 1.0 if rank == 0 else 2.0
        train_batches = [
            _make_sft_batch(scale=rank_scale, batch_size=2),
            _make_sft_batch(scale=rank_scale + 0.5, batch_size=2),
        ]
        val_batches = [_make_sft_batch(scale=rank_scale, batch_size=2)]

        cfg = DDPTrainConfig(
            stage=2,
            use_lora=True,
            lora_r=4,
            num_epochs=1,
            batch_size=2,
            grad_accum_steps=2,  # Exercises no_sync() on micro-step 1 and all_reduce on micro-step 2
            lr=1e-3,
            warmup_steps=1,
            bf16=False,
            gradient_checkpointing=True,
            backup_every=1,
            log_every=1,
            output_dir=out_dir_str,
            ddp_backend="gloo",
        )
        res = run_training_ddp(
            cfg,
            model=model,
            dataloader=train_batches,
            val_dataloader=val_batches,
        )
        assert res["steps"] == 1
        assert res["epochs"] == 1
        assert res["world_size"] == 2

        # Save each rank's post-step projector weight to verify exact parameter parity across GPUs
        assert model.hemf_bridge is not None
        proj_w = model.hemf_bridge.projector[0].weight.detach().cpu()
        torch.save(proj_w, Path(out_dir_str) / f"rank_{rank}_proj_w.pt")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_two_process_ddp_training_syncs_grads_and_saves_unwrapped_checkpoints(
    tmp_path: Path,
) -> None:
    port = _find_free_port()
    out_dir = tmp_path / "ddp_2proc"
    out_dir.mkdir(parents=True, exist_ok=True)

    mp.spawn(
        _ddp_worker_entry,
        args=(2, port, str(out_dir)),
        nprocs=2,
        join=True,
    )

    # 1. Rank 0 and Rank 1 weights must be bit-for-bit identical after DDP training
    w0 = torch.load(out_dir / "rank_0_proj_w.pt", map_location="cpu", weights_only=True)
    w1 = torch.load(out_dir / "rank_1_proj_w.pt", map_location="cpu", weights_only=True)
    assert torch.allclose(w0, w1, atol=1e-6)

    # 2. Checkpoints exist and contain ZERO 'module.' prefixes (100% compatible with single-GPU eval)
    best_ckpt = out_dir / "checkpoint_best.pt"
    ep1_ckpt = out_dir / "checkpoint_epoch_1.pt"
    resume_ckpt = out_dir / "checkpoint_resume.pt"
    assert best_ckpt.is_file()
    assert ep1_ckpt.is_file()
    assert resume_ckpt.is_file()

    payload = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    state_keys = list(payload["trainable_state_dict"].keys())
    assert len(state_keys) > 0
    assert all(not k.startswith("module.") for k in state_keys)

    # Load into fresh unwrapped single-process model cleanly
    fresh_model = _make_tiny_hemf_model(stage=2, seed=7)
    _missing, unexpected = load_trainable_checkpoint(fresh_model, best_ckpt)
    assert unexpected == []
    assert fresh_model.hemf_bridge is not None
    assert torch.allclose(fresh_model.hemf_bridge.projector[0].weight.detach().cpu(), w0, atol=1e-6)

    # 3. Only Rank 0 wrote train_history.jsonl (1 step = 1 JSON line, with val_loss)
    history_lines = (out_dir / "train_history.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(history_lines) == 1
    entry = json.loads(history_lines[0])
    assert entry["step"] == 1.0
    assert "val_loss" in entry


def test_offline_timm_local_dir_loading_and_fallback(tmp_path: Path) -> None:
    local_cnn_dir = tmp_path / "convnext_local"
    local_cnn_dir.mkdir()
    (local_cnn_dir / "config.json").write_text(
        json.dumps({"architecture": "convnext_large_mlp"}), encoding="utf-8"
    )
    weight_file = local_cnn_dir / "model.safetensors"
    weight_file.write_bytes(b"dummy")

    # Case 1: Native timm >= 1.0.20 'local-dir:' resolution
    with patch("timm.create_model", return_value=nn.Identity()) as mock_create:
        HeterogeneousVisionSVA._load_timm_cnn(str(local_cnn_dir))
        mock_create.assert_called_once_with(
            f"local-dir:{local_cnn_dir}",
            pretrained=True,
            features_only=True,
        )

    # Case 2: Older timm fallback using config.json + pretrained_cfg_overlay={'file': ...}
    calls: list[tuple[Any, dict[str, Any]]] = []

    def _side_effect(name: str, **kwargs: Any) -> nn.Module:
        calls.append((name, kwargs))
        if name.startswith("local-dir:"):
            raise ValueError("Older timm without local-dir prefix support")
        return nn.Identity()

    with patch("timm.create_model", side_effect=_side_effect):
        HeterogeneousVisionSVA._load_timm_cnn(str(local_cnn_dir))
    assert len(calls) == 2
    assert calls[1][0] == "convnext_large_mlp"
    assert calls[1][1]["pretrained_cfg_overlay"] == {"file": str(weight_file)}
    assert calls[1][1]["features_only"] is True


def test_kaggle_notebooks_are_valid_nbformat_v4_json() -> None:
    for nb_rel in (
        "notebooks/kaggle_prepare_offline_bundle.ipynb",
        "notebooks/kaggle_run_ddp_l4x4.ipynb",
    ):
        nb_path = REPO_ROOT / nb_rel
        assert nb_path.is_file(), f"Missing notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 2
