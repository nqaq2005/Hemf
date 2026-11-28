"""Tests for A100 80GB (Colab) and RTX PRO 6000 (96GB) hardware configs & launch scripts."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from med_vlm.training.checkpointing import find_latest_checkpoint
from med_vlm.training.trainer import (
    TrainConfig,
    build_optimizer_param_groups,
    parse_args as parse_train_args,
    run_training,
)
from scripts.launch_from_config import build_train_argv, load_hardware_config, main as launch_main

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "cfg_rel,expected_s1_bs,expected_s2_bs",
    [
        ("configs/hardware/a100_40gb_colab.yaml", 16, 8),
        ("configs/hardware/a100_80gb_colab.yaml", 16, 16),
        ("configs/hardware/rtx_pro_6000.yaml", 32, 16),
    ],
)
def test_gpu_configs_parse_cleanly_and_keep_effective_batch_32(
    cfg_rel: str, expected_s1_bs: int, expected_s2_bs: int
) -> None:
    cfg = load_hardware_config(REPO_ROOT / cfg_rel)
    for stage, expected_bs in ((1, expected_s1_bs), (2, expected_s2_bs)):
        for mode in ("pure_llm", "vlm_decoder_only", "native_vlm"):
            argv = build_train_argv(cfg, stage=stage, backbone_mode=mode)
            parsed = parse_train_args(argv)
            assert parsed.stage == stage
            assert parsed.backbone_mode == mode
            assert parsed.batch_size == expected_bs
            assert parsed.batch_size * parsed.grad_accum_steps == 32
            assert parsed.bf16 is True
            assert parsed.gradient_checkpointing is True
            assert parsed.vit_model_name == "google/siglip2-so400m-patch14-384"
            assert parsed.cnn_model_name == "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384"


def test_experiment_override_of_vit_and_cnn_model_names(tmp_path: Path) -> None:
    exp_yaml = tmp_path / "custom_vision.yaml"
    exp_yaml.write_text(
        "common:\n"
        "  vit_model_name: google/siglip-base-patch16-384\n"
        "  cnn_model_name: convnext_base.fb_in22k_ft_in1k_384\n",
        encoding="utf-8",
    )
    cfg = load_hardware_config(
        REPO_ROOT / "configs/hardware/rtx_pro_6000.yaml",
        experiment_path=exp_yaml,
    )
    argv = build_train_argv(cfg, stage=1, backbone_mode="pure_llm")
    parsed = parse_train_args(argv)
    assert parsed.vit_model_name == "google/siglip-base-patch16-384"
    assert parsed.cnn_model_name == "convnext_base.fb_in22k_ft_in1k_384"


@pytest.mark.parametrize(
    "script_rel,extra_args",
    [
        ("scripts/setup_and_run_a100_colab.sh", ["--dry-run", "--stage", "all", "--backbone", "pure_llm"]),
        ("scripts/setup_and_run_pro6000.sh", ["--dry-run", "--stage", "all", "--sweep-3way"]),
    ],
)
def test_shell_launchers_dry_run_succeed(script_rel: str, extra_args: list[str]) -> None:
    res = subprocess.run(
        ["bash", str(REPO_ROOT / script_rel), *extra_args],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHON_BIN": sys.executable},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    assert "-m med_vlm.training.trainer" in res.stdout
    if "--sweep-3way" in extra_args:
        for mode in ("pure_llm", "vlm_decoder_only", "native_vlm"):
            assert f"--backbone-mode {mode}" in res.stdout


def test_shell_launcher_max_steps_override_for_quick_trial() -> None:
    res = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts/setup_and_run_a100_colab.sh"),
            "--dry-run",
            "--stage",
            "all",
            "--backbone",
            "pure_llm",
            "--max-steps",
            "100",
            "--save-every",
            "50",
            "--log-every",
            "5",
        ],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHON_BIN": sys.executable},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "--max-steps 100" in res.stdout
    assert "--save-every 50" in res.stdout
    assert "--log-every 5" in res.stdout
    assert "--init-from" in res.stdout
    assert "checkpoint_step_100.pt" in res.stdout
    assert "--resume-from" not in res.stdout


def test_find_latest_checkpoint_uses_numeric_step_order(tmp_path: Path) -> None:
    for step in (800, 900, 1200):
        (tmp_path / f"checkpoint_step_{step}.pt").write_bytes(b"ckpt")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")

    latest = find_latest_checkpoint(tmp_path)
    assert latest == tmp_path / "checkpoint_step_1200.pt"
    assert find_latest_checkpoint(tmp_path / "missing_dir") is None


class _DummyHEMFModel(nn.Module):
    """Lightweight stub implementing the interface required by ``run_training``."""

    def __init__(self, init_val: float = 1.0) -> None:
        super().__init__()
        self.backbone_mode = "pure_llm"
        self.weight = nn.Parameter(torch.tensor([init_val, -init_val], dtype=torch.float32))
        self.llm = nn.Identity()

    def configure_training_stage(self, stage: int, use_lora: bool = True, lora_r: int = 16) -> None:
        return None

    def forward(self, **kwargs: Any) -> SimpleNamespace:
        input_ids = kwargs.get("input_ids")
        scale = float(input_ids.float().mean().item()) if input_ids is not None else 1.0
        base_loss = (self.weight ** 2).mean()
        loss = base_loss * scale
        return SimpleNamespace(
            loss=loss,
            lm_loss=loss * 0.5,
            edl_loss=loss * 0.5,
            norm_ratio=torch.tensor(scale),
            u_patient=torch.tensor(0.25 * scale),
            u_patient_scalar=torch.tensor(0.25 * scale),
            conflict=torch.tensor(0.1 * scale),
        )


def _dummy_batches(scales: list[int]) -> list[dict[str, torch.Tensor]]:
    return [
        {
            "input_ids": torch.full((1, 2), s, dtype=torch.long),
            "attention_mask": torch.ones((1, 2), dtype=torch.long),
            "labels": torch.ones((1, 2), dtype=torch.long),
        }
        for s in scales
    ]


def test_run_training_saves_final_checkpoint_when_max_steps_not_divisible_by_save_every(
    tmp_path: Path,
) -> None:
    model = _DummyHEMFModel()
    cfg = TrainConfig(
        stage=1,
        max_steps=3,
        save_every=2,
        log_every=1,
        grad_accum_steps=1,
        warmup_steps=1,
        lr=1e-2,
        bf16=False,
        gradient_checkpointing=False,
        output_dir=str(tmp_path),
    )
    res = run_training(cfg, model=model, dataloader=_dummy_batches([1, 1, 1]))

    assert res["steps"] == 3
    ckpt2 = tmp_path / "checkpoint_step_2.pt"
    ckpt3 = tmp_path / "checkpoint_step_3.pt"
    assert ckpt2.is_file()
    assert ckpt3.is_file()
    assert str(ckpt2) in res["checkpoints"]
    assert str(ckpt3) in res["checkpoints"]

    saved = torch.load(ckpt3, map_location="cpu", weights_only=True)
    assert saved["step"] == 3
    assert "optimizer_state_dict" in saved
    assert "scheduler_state_dict" in saved
    assert "rng_state" in saved


def test_run_training_resume_from_vs_init_from(tmp_path: Path) -> None:
    # Initial 2-step run
    model_s1 = _DummyHEMFModel(init_val=2.0)
    s1_dir = tmp_path / "stage1"
    cfg_s1 = TrainConfig(
        stage=1,
        max_steps=2,
        save_every=2,
        grad_accum_steps=1,
        warmup_steps=1,
        lr=1e-1,
        bf16=False,
        gradient_checkpointing=False,
        output_dir=str(s1_dir),
    )
    run_training(cfg_s1, model=model_s1, dataloader=_dummy_batches([1, 1]))
    ckpt2 = s1_dir / "checkpoint_step_2.pt"
    assert ckpt2.is_file()
    saved_weight = model_s1.weight.detach().clone()

    # Resume from step 2 up to max_steps=4 -> executes steps 3 and 4 only
    model_resume = _DummyHEMFModel(init_val=0.0)
    resume_dir = tmp_path / "resume"
    cfg_resume = TrainConfig(
        stage=1,
        max_steps=4,
        save_every=2,
        grad_accum_steps=1,
        warmup_steps=1,
        lr=1e-1,
        bf16=False,
        gradient_checkpointing=False,
        output_dir=str(resume_dir),
        resume_from=str(ckpt2),
    )
    res_resume = run_training(cfg_resume, model=model_resume, dataloader=_dummy_batches([1, 1]))
    assert res_resume["steps"] == 4
    assert [entry["step"] for entry in res_resume["history"]] == [3.0, 4.0]
    assert (resume_dir / "checkpoint_step_4.pt").is_file()

    # Init from Stage 1 checkpoint -> loads weights, starts from step 0 and runs steps 1 and 2
    model_init = _DummyHEMFModel(init_val=0.0)
    init_dir = tmp_path / "stage2_init"
    cfg_init = TrainConfig(
        stage=2,
        max_steps=2,
        save_every=2,
        grad_accum_steps=1,
        warmup_steps=1,
        lr=0.0,
        bf16=False,
        gradient_checkpointing=False,
        output_dir=str(init_dir),
        init_from=str(ckpt2),
    )
    res_init = run_training(cfg_init, model=model_init, dataloader=_dummy_batches([1, 1]))
    assert res_init["steps"] == 2
    assert [entry["step"] for entry in res_init["history"]] == [1.0, 2.0]
    assert torch.allclose(model_init.weight.detach(), saved_weight)
    assert (init_dir / "checkpoint_step_2.pt").is_file()


def test_run_training_averages_micro_batch_metrics(tmp_path: Path) -> None:
    model = _DummyHEMFModel(init_val=1.0)
    cfg = TrainConfig(
        stage=1,
        max_steps=1,
        save_every=10,
        grad_accum_steps=2,
        warmup_steps=1,
        lr=0.0,
        bf16=False,
        gradient_checkpointing=False,
        output_dir=str(tmp_path),
    )
    # Micro-batch 1 has scale=1 -> loss=1.0; micro-batch 2 has scale=3 -> loss=3.0; avg=2.0
    res = run_training(cfg, model=model, dataloader=_dummy_batches([1, 3]))
    assert len(res["history"]) == 1
    assert res["history"][0]["loss"] == pytest.approx(2.0)
    assert res["history"][0]["norm_ratio"] == pytest.approx(2.0)


def test_launch_from_config_stage_all_passes_init_from_not_resume_from(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rc = launch_main(
        [
            "--config",
            str(REPO_ROOT / "configs/hardware/a100_80gb_colab.yaml"),
            "--stage",
            "all",
            "--output-root",
            str(tmp_path),
            "--max-steps",
            "10",
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "--init-from" in out
    assert "checkpoint_step_10.pt" in out
    assert "--resume-from" not in out

    parsed = parse_train_args(["--init-from", "ckpt.pt", "--kl-anneal-steps", "250"])
    assert parsed.init_from == "ckpt.pt"
    assert parsed.kl_anneal_steps == 250


def test_build_optimizer_param_groups_decouples_weight_decay() -> None:
    from med_vlm.models.hemf_bridge import TargetMatchedRMSNorm

    class _MixedModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(8, 4)
            self.edl_head = nn.Linear(4, 2)
            nn.init.constant_(self.edl_head.bias, -3.0)
            self.conv = nn.Conv2d(3, 4, kernel_size=3)
            self.layer_norm = nn.LayerNorm(4)
            self.target_norm = TargetMatchedRMSNorm(torch.randn(16, 4))
            self.modality_embed = nn.Embedding(3, 4)
            self.latent_queries = nn.Parameter(torch.randn(1, 4, 8))
            self.frozen = nn.Linear(4, 4)
            for p in self.frozen.parameters():
                p.requires_grad = False

    mod = _MixedModule()
    groups = build_optimizer_param_groups(mod, weight_decay=0.01)
    assert len(groups) == 2

    by_wd = {g["weight_decay"]: {id(p) for p in g["params"]} for g in groups}
    assert 0.01 in by_wd and 0.0 in by_wd

    decay_ids = by_wd[0.01]
    no_decay_ids = by_wd[0.0]

    # 2D+ Linear and Conv2d weights receive weight decay
    assert id(mod.linear.weight) in decay_ids
    assert id(mod.edl_head.weight) in decay_ids
    assert id(mod.conv.weight) in decay_ids

    # Biases (including -3.0 evidential head bias), norms, TargetMatchedRMSNorm, embeddings, queries -> 0.0
    for param in (
        mod.linear.bias,
        mod.edl_head.bias,
        mod.conv.bias,
        mod.layer_norm.weight,
        mod.layer_norm.bias,
        mod.target_norm.beta,
        mod.target_norm.delta,
        mod.modality_embed.weight,
        mod.latent_queries,
    ):
        assert id(param) in no_decay_ids
        assert id(param) not in decay_ids

    # Frozen parameters are excluded from both groups
    for param in mod.frozen.parameters():
        assert id(param) not in decay_ids
        assert id(param) not in no_decay_ids


def test_build_optimizer_param_groups_differential_bridge_lr() -> None:
    from torch.optim import AdamW

    from med_vlm.training.trainer import _build_cosine_schedule_with_warmup, parse_args
    from med_vlm.training.trainer_ddp import parse_args_ddp

    class _Stage2MockModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.llm = nn.Linear(8, 4)
            self.hemf_bridge = nn.Sequential(nn.Linear(8, 4), nn.LayerNorm(4))
            self.vision_encoder = nn.Linear(8, 4)

    mod = _Stage2MockModel()
    groups = build_optimizer_param_groups(
        mod,
        weight_decay=0.01,
        lr=1.5e-4,
        bridge_lr=4e-5,
    )
    assert len(groups) == 4

    by_key = {
        (g["lr"], g["weight_decay"]): {id(p) for p in g["params"]}
        for g in groups
    }
    assert id(mod.llm.weight) in by_key[(1.5e-4, 0.01)]
    assert id(mod.llm.bias) in by_key[(1.5e-4, 0.0)]
    assert id(mod.hemf_bridge[0].weight) in by_key[(4e-5, 0.01)]
    assert id(mod.vision_encoder.weight) in by_key[(4e-5, 0.01)]
    assert id(mod.hemf_bridge[0].bias) in by_key[(4e-5, 0.0)]
    assert id(mod.hemf_bridge[1].weight) in by_key[(4e-5, 0.0)]
    assert id(mod.vision_encoder.bias) in by_key[(4e-5, 0.0)]

    # Verify cosine scheduler scales both base LRs proportionally
    opt = AdamW(groups, lr=1.5e-4)
    sched = _build_cosine_schedule_with_warmup(opt, num_warmup_steps=10, num_training_steps=100)
    for _ in range(10):
        opt.step()
        sched.step()
    lrs = [g["lr"] for g in opt.param_groups]
    assert any(abs(x - 1.5e-4) < 1e-9 for x in lrs)
    assert any(abs(x - 4e-5) < 1e-9 for x in lrs)

    # Verify CLI parsing in both single-GPU and DDP trainers
    assert parse_args(["--lr", "1.5e-4", "--bridge-lr", "4e-5"]).bridge_lr == 4e-5
    assert parse_args_ddp(["--lr", "1.5e-4", "--bridge-lr", "4e-5"]).bridge_lr == 4e-5


def test_run_training_validation_loop_logs_val_loss_and_saves_best_checkpoint(
    tmp_path: Path,
) -> None:
    model = _DummyHEMFModel(init_val=2.0)
    cfg = TrainConfig(
        stage=1,
        max_steps=3,
        save_every=10,
        eval_every=1,
        log_every=1,
        grad_accum_steps=1,
        warmup_steps=1,
        lr=1e-1,
        bf16=False,
        gradient_checkpointing=False,
        output_dir=str(tmp_path),
    )
    res = run_training(
        cfg,
        model=model,
        dataloader=_dummy_batches([1, 1, 1]),
        val_dataloader=_dummy_batches([1, 3]),
    )

    assert len(res["history"]) == 3
    for entry in res["history"]:
        assert "val_loss" in entry
        assert "val_lm_loss" in entry
        assert "val_edl_loss" in entry
        assert entry["val_loss"] > 0.0

    best_ckpt = tmp_path / "checkpoint_best.pt"
    assert best_ckpt.is_file()
    assert res["best_checkpoint"] == str(best_ckpt)
    min_val_loss = min(entry["val_loss"] for entry in res["history"])
    assert res["best_val_loss"] == pytest.approx(min_val_loss)
    assert model.training is True

    saved_best = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    assert saved_best["val_loss"] == pytest.approx(min_val_loss)
    assert "trainable_state_dict" in saved_best

    parsed = parse_train_args(
        [
            "--val-data",
            "val.json",
            "--eval-every",
            "50",
            "--rgb-drop-prob",
            "0.3",
            "--text-dropout-prob",
            "0.2",
        ]
    )
    assert parsed.val_data == "val.json"
    assert parsed.eval_every == 50
    assert parsed.rgb_drop_prob == pytest.approx(0.3)
    assert parsed.text_dropout_prob == pytest.approx(0.2)


def test_unified_dataset_deterministic_per_index_invariant_to_access_order(
    tmp_path: Path,
) -> None:
    from PIL import Image

    from med_vlm.constants import MODALITY_RGB, MODALITY_XRAY
    from med_vlm.data.unified_dataset import UnifiedMedicalDataset

    rgb_path = tmp_path / "rgb.png"
    xray_path = tmp_path / "xray.png"
    Image.new("RGB", (32, 32), color=(120, 60, 30)).save(rgb_path)
    Image.new("RGB", (32, 32), color=(200, 200, 200)).save(xray_path)

    records = [
        {
            "id": f"rec-{i}",
            "images": ["rgb.png", "xray.png"],
            "modalities": [MODALITY_RGB, MODALITY_XRAY],
            "question": f"Sample {i}\nImages:\nimage-1: <image>\n\nX-Rays:\nxray-1: <image>",
            "patient_info": f"Age: {30 + i}",
            "answer": "Normal",
            "target_labels": ["normal"],
        }
        for i in range(6)
    ]

    ds_seq = UnifiedMedicalDataset(
        records_or_path=records,
        data_root=tmp_path,
        label_vocab=["normal"],
        rgb_drop_prob=0.5,
        text_dropout_prob=0.5,
        seed=123,
        deterministic_per_index=True,
    )
    ds_perm = UnifiedMedicalDataset(
        records_or_path=records,
        data_root=tmp_path,
        label_vocab=["normal"],
        rgb_drop_prob=0.5,
        text_dropout_prob=0.5,
        seed=123,
        deterministic_per_index=True,
    )

    seq_results = {i: ds_seq[i] for i in [0, 1, 2, 3]}
    perm_results = {i: ds_perm[i] for i in [3, 1, 0, 2]}

    for i in (0, 1, 2, 3):
        assert torch.equal(seq_results[i]["modality_ids"], perm_results[i]["modality_ids"])
        assert seq_results[i]["vit_pixels"].shape == perm_results[i]["vit_pixels"].shape
        assert seq_results[i]["question"] == perm_results[i]["question"]


def test_experiment_overrides_and_optional_yaml_fields_forward_to_trainer_argv() -> None:
    cfg_vit = load_hardware_config(
        REPO_ROOT / "configs/hardware/a100_80gb_colab.yaml",
        experiment_path=REPO_ROOT / "configs/experiments/ablations/vit_only.yaml",
    )
    for stage in (1, 2):
        argv = build_train_argv(cfg_vit, stage=stage, backbone_mode="pure_llm")
        assert "--vision-mode" in argv
        assert argv[argv.index("--vision-mode") + 1] == "vit_only"
        parsed = parse_train_args(argv)
        assert parsed.vision_mode == "vit_only"

    cfg_slake = load_hardware_config(
        REPO_ROOT / "configs/hardware/rtx_pro_6000.yaml",
        experiment_path=REPO_ROOT / "configs/experiments/slake_hemf.yaml",
    )
    cfg_slake["common"]["eval_every"] = 100
    cfg_slake["stage2"]["rgb_drop_prob"] = 0.25
    cfg_slake["stage2"]["text_dropout_prob"] = 0.15
    cfg_slake["stage2"]["kl_anneal_steps"] = 300

    argv_s1 = build_train_argv(cfg_slake, stage=1, backbone_mode="pure_llm")
    parsed_s1 = parse_train_args(argv_s1)
    assert parsed_s1.label_vocab == "data/splits/slake/slake_concept_vocab.json"
    assert parsed_s1.val_data is None
    assert parsed_s1.eval_every == 100

    argv_s2 = build_train_argv(cfg_slake, stage=2, backbone_mode="pure_llm")
    parsed_s2 = parse_train_args(argv_s2)
    assert parsed_s2.label_vocab == "data/splits/slake/slake_concept_vocab.json"
    assert parsed_s2.val_data == "data/splits/slake/slake_valid.json"
    assert parsed_s2.eval_every == 100
    assert parsed_s2.rgb_drop_prob == pytest.approx(0.25)
    assert parsed_s2.text_dropout_prob == pytest.approx(0.15)
    assert parsed_s2.kl_anneal_steps == 300


@pytest.mark.parametrize(
    "script_rel",
    [
        "scripts/setup_and_run_a100_colab.sh",
        "scripts/setup_and_run_pro6000.sh",
    ],
)
def test_shell_launchers_forward_experiment_ablation_flag(script_rel: str) -> None:
    res = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / script_rel),
            "--dry-run",
            "--stage",
            "all",
            "--backbone",
            "pure_llm",
            "--experiment",
            "configs/experiments/ablations/cnn_only.yaml",
        ],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHON_BIN": sys.executable},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    assert "--vision-mode cnn_only" in res.stdout


@pytest.mark.parametrize(
    "exp_rel",
    [
        "configs/experiments/dental_hemf.yaml",
        "configs/experiments/ablations/vit_only.yaml",
        "configs/experiments/ablations/cnn_only.yaml",
    ],
)
def test_dental_experiment_configs_emit_epochs_backup_val_data_and_rgb_drop_prob(
    exp_rel: str,
) -> None:
    cfg = load_hardware_config(
        REPO_ROOT / "configs/hardware/a100_80gb_colab.yaml",
        experiment_path=REPO_ROOT / exp_rel,
    )
    argv_s1 = build_train_argv(cfg, stage=1, backbone_mode="pure_llm")
    parsed_s1 = parse_train_args(argv_s1)
    assert parsed_s1.train_data == "data/splits/train.json"
    assert parsed_s1.val_data == "data/splits/valid.json"
    assert parsed_s1.num_epochs == 3
    assert parsed_s1.max_steps is None
    assert parsed_s1.backup_every == 200
    assert parsed_s1.eval_every == 0
    assert parsed_s1.text_dropout_prob == pytest.approx(0.5)

    argv_s2 = build_train_argv(cfg, stage=2, backbone_mode="pure_llm")
    assert argv_s2[argv_s2.index("--train-data") + 1] == "data/splits/train.json"
    assert argv_s2[argv_s2.index("--val-data") + 1] == "data/splits/valid.json"
    assert argv_s2[argv_s2.index("--num-epochs") + 1] == "4"
    assert argv_s2[argv_s2.index("--backup-every") + 1] == "200"
    assert argv_s2[argv_s2.index("--rgb-drop-prob") + 1] == "0.25"

    parsed_s2 = parse_train_args(argv_s2)
    assert parsed_s2.train_data == "data/splits/train.json"
    assert parsed_s2.val_data == "data/splits/valid.json"
    assert parsed_s2.num_epochs == 4
    assert parsed_s2.max_steps is None
    assert parsed_s2.backup_every == 200
    assert parsed_s2.eval_every == 0
    assert parsed_s2.rgb_drop_prob == pytest.approx(0.25)


def test_find_latest_checkpoint_priority_best_epoch_step_resume(tmp_path: Path) -> None:
    (tmp_path / "checkpoint_resume.pt").write_bytes(b"resume")
    assert find_latest_checkpoint(tmp_path) == tmp_path / "checkpoint_resume.pt"

    (tmp_path / "checkpoint_step_400.pt").write_bytes(b"s400")
    assert find_latest_checkpoint(tmp_path) == tmp_path / "checkpoint_step_400.pt"

    for ep in (2, 10, 3):
        (tmp_path / f"checkpoint_epoch_{ep}.pt").write_bytes(b"ep")
    assert find_latest_checkpoint(tmp_path) == tmp_path / "checkpoint_epoch_10.pt"
    assert find_latest_checkpoint(tmp_path, prefer_best=True) == tmp_path / "checkpoint_epoch_10.pt"

    (tmp_path / "checkpoint_best.pt").write_bytes(b"best")
    # Default prefers highest epoch milestone; prefer_best=True selects checkpoint_best.pt
    assert find_latest_checkpoint(tmp_path, prefer_best=False) == tmp_path / "checkpoint_epoch_10.pt"
    assert find_latest_checkpoint(tmp_path, prefer_best=True) == tmp_path / "checkpoint_best.pt"


def test_epoch_training_saves_epoch_milestones_flushes_tail_batch_and_runs_epoch_val(
    tmp_path: Path,
) -> None:
    model = _DummyHEMFModel(init_val=2.0)
    # 5 micro-batches per epoch with grad_accum_steps=2 -> ceil(5/2) = 3 optimizer steps/epoch -> 6 steps total
    cfg = TrainConfig(
        stage=1,
        num_epochs=2,
        grad_accum_steps=2,
        backup_every=2,
        warmup_steps=1,
        lr=5e-2,
        bf16=False,
        gradient_checkpointing=False,
        output_dir=str(tmp_path),
    )
    res = run_training(
        cfg,
        model=model,
        dataloader=_dummy_batches([1, 1, 1, 1, 2]),
        val_dataloader=_dummy_batches([1, 2]),
    )

    assert res["epochs"] == 2
    assert res["steps"] == 6
    assert (tmp_path / "checkpoint_epoch_1.pt").is_file()
    assert (tmp_path / "checkpoint_epoch_2.pt").is_file()
    assert (tmp_path / "checkpoint_best.pt").is_file()
    assert (tmp_path / "checkpoint_resume.pt").is_file()
    # Atomic save leaves zero temporary files behind
    assert not list(tmp_path.glob("*.tmp"))

    # Validation runs strictly at the end of each epoch (step 3 and step 6)
    val_steps = [int(h["step"]) for h in res["history"] if "val_loss" in h]
    assert val_steps == [3, 6]


def test_rolling_resume_backup_resumes_mid_epoch_without_replaying_seen_batches(
    tmp_path: Path,
) -> None:
    # 4 batches per epoch with distinct scales [1, 2, 10, 20]; interrupt right after step 2 (mid-Epoch 1)
    batches = _dummy_batches([1, 2, 10, 20])
    model_part1 = _DummyHEMFModel(init_val=1.0)
    out_dir = tmp_path / "run"
    cfg_part1 = TrainConfig(
        stage=1,
        num_epochs=2,
        max_steps=2,
        grad_accum_steps=1,
        backup_every=2,
        warmup_steps=1,
        lr=0.0,
        bf16=False,
        gradient_checkpointing=False,
        output_dir=str(out_dir),
    )
    res1 = run_training(cfg_part1, model=model_part1, dataloader=batches)
    assert res1["steps"] == 2
    resume_ckpt = out_dir / "checkpoint_resume.pt"
    assert resume_ckpt.is_file()

    saved_resume = torch.load(resume_ckpt, map_location="cpu", weights_only=True)
    assert saved_resume["step"] == 2
    assert saved_resume["epoch"] == 0
    assert saved_resume["batches_seen_in_epoch"] == 2

    # Resume to finish all 2 epochs (total 8 steps -> should execute steps 3..8, seeing [10, 20] first in Epoch 1!)
    model_part2 = _DummyHEMFModel(init_val=1.0)
    cfg_part2 = TrainConfig(
        stage=1,
        num_epochs=2,
        grad_accum_steps=1,
        backup_every=2,
        warmup_steps=1,
        lr=0.0,
        bf16=False,
        gradient_checkpointing=False,
        output_dir=str(out_dir),
        resume_from=str(resume_ckpt),
    )
    res2 = run_training(cfg_part2, model=model_part2, dataloader=batches)
    assert res2["steps"] == 8
    assert res2["epochs"] == 2
    assert [int(h["step"]) for h in res2["history"]] == [3, 4, 5, 6, 7, 8]
    # Steps 3 & 4 must correspond to the remaining batches [10, 20] of Epoch 1 (not [1, 2]!)
    assert [h["norm_ratio"] for h in res2["history"][:2]] == [pytest.approx(10.0), pytest.approx(20.0)]
    assert (out_dir / "checkpoint_epoch_1.pt").is_file()
    assert (out_dir / "checkpoint_epoch_2.pt").is_file()


def test_launch_from_config_dry_run_epoch_handoff_prefers_best_when_val_present(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    # Dental experiment has Stage 1 val_data -> Stage 2 --init-from points to checkpoint_best.pt
    rc_dental = launch_main(
        [
            "--config",
            str(REPO_ROOT / "configs/hardware/rtx_pro_6000.yaml"),
            "--experiment",
            str(REPO_ROOT / "configs/experiments/dental_hemf.yaml"),
            "--stage",
            "all",
            "--output-root",
            str(tmp_path),
            "--dry-run",
        ]
    )
    assert rc_dental == 0
    out_dental = capsys.readouterr().out
    assert "--num-epochs 3" in out_dental
    assert "--num-epochs 4" in out_dental
    assert "--backup-every 200" in out_dental
    assert "checkpoint_best.pt" in out_dental

    # SLAKE experiment has no Stage 1 val_data -> Stage 2 --init-from falls back to checkpoint_epoch_3.pt
    rc_slake = launch_main(
        [
            "--config",
            str(REPO_ROOT / "configs/hardware/rtx_pro_6000.yaml"),
            "--experiment",
            str(REPO_ROOT / "configs/experiments/slake_hemf.yaml"),
            "--stage",
            "all",
            "--output-root",
            str(tmp_path),
            "--dry-run",
        ]
    )
    assert rc_slake == 0
    out_slake = capsys.readouterr().out
    assert "checkpoint_epoch_3.pt" in out_slake




