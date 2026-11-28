"""Config-driven launcher for HEMFMedLLM on A100 (Colab) and RTX PRO 6000 (96GB).

Reads a hardware YAML profile (e.g. configs/hardware/a100_80gb_colab.yaml or
configs/hardware/rtx_pro_6000.yaml) with optional experiment overrides, validates all
arguments directly against ``med_vlm.training.trainer.parse_args``, and either prints
the exact commands (``--dry-run``) or runs Stage 1 / Stage 2 training sequentially.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if importlib.util.find_spec("med_vlm") is None and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from med_vlm.constants import VALID_BACKBONES
from med_vlm.training.checkpointing import BEST_CHECKPOINT_FILENAME, find_latest_checkpoint
from med_vlm.training.trainer import TrainConfig, parse_args as parse_train_args


def load_hardware_config(
    config_path: str | Path,
    experiment_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Load hardware YAML profile and optionally merge experiment section overrides."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Hardware config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)
    for required in ("hardware", "common", "stage1", "stage2"):
        if required not in cfg:
            raise ValueError(f"Missing required section {required!r} in {path}")

    if experiment_path is not None:
        exp_path = Path(experiment_path)
        if not exp_path.is_file():
            raise FileNotFoundError(f"Experiment config not found: {exp_path}")
        with exp_path.open("r", encoding="utf-8") as f:
            exp_cfg = yaml.safe_load(f) or {}
        for section in ("common", "stage1", "stage2"):
            override = exp_cfg.get(section)
            if isinstance(override, dict):
                cfg[section] = {**cfg[section], **override}

    return cfg


def build_train_argv(
    cfg: dict[str, Any],
    stage: int,
    backbone_mode: str = "pure_llm",
    output_root: str = "outputs",
    resume_from: Optional[str] = None,
    num_epochs: Optional[int] = None,
    max_steps: Optional[int] = None,
    backup_every: Optional[int] = None,
    save_every: Optional[int] = None,
    log_every: Optional[int] = None,
    num_workers: Optional[int] = None,
    init_from: Optional[str] = None,
) -> list[str]:
    if stage not in (1, 2):
        raise ValueError(f"stage must be 1 or 2, got {stage}")
    if backbone_mode not in VALID_BACKBONES:
        raise ValueError(f"backbone_mode must be one of {VALID_BACKBONES}, got {backbone_mode!r}")

    common = cfg["common"]
    st = cfg[f"stage{stage}"]
    hw_name = cfg["hardware"]["name"]
    out_dir = str(Path(output_root) / hw_name / backbone_mode / st["output_subdir"])

    eff_epochs = num_epochs if num_epochs is not None else st.get("num_epochs", common.get("num_epochs"))
    eff_max_steps = max_steps if max_steps is not None else st.get("max_steps", common.get("max_steps"))
    eff_backup_every = (
        int(backup_every)
        if backup_every is not None
        else int(st.get("backup_every", common.get("backup_every", 200)))
    )
    eff_save_every = (
        int(save_every)
        if save_every is not None
        else int(st.get("save_every", common.get("save_every", 0)))
    )
    eff_log_every = int(log_every) if log_every is not None else int(common["log_every"])
    eff_num_workers = int(num_workers) if num_workers is not None else int(common.get("num_workers", 4))

    raw_warmup = int(st["warmup_steps"])
    if eff_max_steps is not None:
        eff_warmup = min(raw_warmup, max(1, int(eff_max_steps) // 5))
    else:
        eff_warmup = raw_warmup

    argv = [
        "--backbone-mode", backbone_mode,
        "--llm-model-name", str(common["llm_model_name"]),
        "--vlm-model-name", str(common["vlm_model_name"]),
        "--stage", str(stage),
        "--lora-r", str(st["lora_r"]),
        "--train-data", str(st["train_data"]),
        "--data-root", str(common["data_root"]),
        "--label-vocab", str(st.get("label_vocab", common["label_vocab"])),
        "--task-type", str(st["task_type"]),
        "--batch-size", str(st["batch_size"]),
        "--grad-accum-steps", str(st["grad_accum_steps"]),
        "--lr", str(st["lr"]),
        "--weight-decay", str(common["weight_decay"]),
        "--warmup-steps", str(eff_warmup),
        "--kl-weight", str(st["kl_weight"]),
        "--edl-weight", str(st["edl_weight"]),
        "--log-every", str(eff_log_every),
        "--backup-every", str(eff_backup_every),
        "--output-dir", out_dir,
        "--num-workers", str(eff_num_workers),
        "--seed", str(common["seed"]),
    ]

    if eff_epochs is not None:
        argv.extend(["--num-epochs", str(int(eff_epochs))])
    if eff_max_steps is not None:
        argv.extend(["--max-steps", str(int(eff_max_steps))])
    if eff_save_every > 0:
        argv.extend(["--save-every", str(eff_save_every)])

    vision_mode = st.get("vision_mode", common.get("vision_mode"))
    if vision_mode is not None:
        argv.extend(["--vision-mode", str(vision_mode)])

    grid_size = st.get("grid_size", common.get("grid_size"))
    if grid_size is not None:
        argv.extend(["--grid-size", str(int(grid_size))])

    token_budget = st.get("token_budget", common.get("token_budget"))
    if token_budget is not None:
        argv.extend(["--token-budget", str(int(token_budget))])

    vit_model_name = st.get("vit_model_name", common.get("vit_model_name"))
    if vit_model_name is not None:
        argv.extend(["--vit-model-name", str(vit_model_name)])

    cnn_model_name = st.get("cnn_model_name", common.get("cnn_model_name"))
    if cnn_model_name is not None:
        argv.extend(["--cnn-model-name", str(cnn_model_name)])

    val_data = st.get("val_data", common.get("val_data"))
    if val_data is not None:
        argv.extend(["--val-data", str(val_data)])

    eval_every = st.get("eval_every", common.get("eval_every"))
    if eval_every is not None:
        argv.extend(["--eval-every", str(eval_every)])

    rgb_drop_prob = st.get("rgb_drop_prob", common.get("rgb_drop_prob"))
    if rgb_drop_prob is not None:
        argv.extend(["--rgb-drop-prob", str(rgb_drop_prob)])

    bridge_lr = st.get("bridge_lr", common.get("bridge_lr"))
    if bridge_lr is not None:
        argv.extend(["--bridge-lr", str(bridge_lr)])

    text_dropout_prob = st.get("text_dropout_prob", common.get("text_dropout_prob"))
    if text_dropout_prob is not None:
        argv.extend(["--text-dropout-prob", str(text_dropout_prob)])

    kl_anneal_steps = st.get("kl_anneal_steps", common.get("kl_anneal_steps"))
    if kl_anneal_steps is not None:
        argv.extend(["--kl-anneal-steps", str(kl_anneal_steps)])

    if not common.get("bf16", True):
        argv.append("--no-bf16")
    if not common.get("gradient_checkpointing", True):
        argv.append("--no-grad-ckpt")
    if init_from:
        argv.extend(["--init-from", str(init_from)])
    if resume_from:
        argv.extend(["--resume-from", str(resume_from)])

    # Validate against med_vlm.training.trainer.parse_args to guarantee zero flag drift
    validated: TrainConfig = parse_train_args(argv)
    assert validated.stage == stage
    return argv


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Launch HEMFMedLLM training from a GPU YAML profile.")
    parser.add_argument("--config", type=str, required=True, help="Path to hardware YAML config.")
    parser.add_argument("--experiment", type=str, default=None, help="Optional experiment override YAML config.")
    parser.add_argument("--stage", type=str, default="all", choices=["1", "2", "all"])
    parser.add_argument("--backbone-mode", type=str, default="pure_llm", choices=list(VALID_BACKBONES))
    parser.add_argument("--output-root", type=str, default="outputs")
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--num-epochs", type=int, default=None, help="Override num_epochs per stage.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap/override on max optimizer steps.")
    parser.add_argument("--backup-every", type=int, default=None, help="Override rolling resume backup interval in steps.")
    parser.add_argument("--save-every", type=int, default=None, help="Optional periodic step checkpoint interval.")
    parser.add_argument("--log-every", type=int, default=None, help="Override logging interval.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader num_workers.")
    parser.add_argument("--llm-model-name", type=str, default=None, help="Override LLM model ID or local offline folder.")
    parser.add_argument("--vlm-model-name", type=str, default=None, help="Override VLM model ID or local offline folder.")
    parser.add_argument("--vit-model-name", type=str, default=None, help="Override ViT model ID or local offline folder.")
    parser.add_argument("--cnn-model-name", type=str, default=None, help="Override CNN model ID or local offline folder.")
    parser.add_argument("--data-root", type=str, default=None, help="Override dataset root directory.")
    parser.add_argument("--text-dropout-prob", type=float, default=None, help="Override text_dropout_prob.")
    parser.add_argument("--rgb-drop-prob", type=float, default=None, help="Override rgb_drop_prob.")
    parser.add_argument("--grid-size", type=int, default=None, help="Override SVA spatial grid_size.")
    parser.add_argument("--token-budget", type=int, default=None, help="Override HEMF spatial token_budget.")
    parser.add_argument("--ddp", action="store_true", help="Launch multi-GPU DDP training via torchrun + trainer_ddp.")
    parser.add_argument("--nproc-per-node", type=int, default=None, help="Number of GPUs per node for DDP torchrun.")
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    parser.add_argument("--dry-run", action="store_true", help="Print validated commands without executing.")
    args = parser.parse_args(argv)

    cfg = load_hardware_config(args.config, experiment_path=args.experiment)
    for cli_val, key in (
        (args.llm_model_name, "llm_model_name"),
        (args.vlm_model_name, "vlm_model_name"),
        (args.vit_model_name, "vit_model_name"),
        (args.cnn_model_name, "cnn_model_name"),
        (args.data_root, "data_root"),
        (args.text_dropout_prob, "text_dropout_prob"),
        (args.rgb_drop_prob, "rgb_drop_prob"),
        (args.grid_size, "grid_size"),
        (args.token_budget, "token_budget"),
    ):
        if cli_val is not None:
            cfg["common"][key] = cli_val
            for sec in ("stage1", "stage2"):
                if key in cfg[sec]:
                    cfg[sec][key] = cli_val
    env = os.environ.copy()
    root_str = str(REPO_ROOT)
    existing_pythonpath = env.get("PYTHONPATH", "")
    if existing_pythonpath:
        if root_str not in existing_pythonpath.split(os.pathsep):
            env["PYTHONPATH"] = f"{root_str}{os.pathsep}{existing_pythonpath}"
    else:
        env["PYTHONPATH"] = root_str

    for k, v in cfg["hardware"].get("env", {}).items():
        env.setdefault(k, str(v))

    stages = [1, 2] if args.stage == "all" else [int(args.stage)]
    stage1_out_dir = (
        Path(args.output_root)
        / cfg["hardware"]["name"]
        / args.backbone_mode
        / cfg["stage1"]["output_subdir"]
    )
    s1_cfg = cfg["stage1"]
    s1_epochs = (
        args.num_epochs
        if args.num_epochs is not None
        else s1_cfg.get("num_epochs", cfg["common"].get("num_epochs", 3))
    )
    s1_max_steps = (
        args.max_steps
        if args.max_steps is not None
        else s1_cfg.get("max_steps", cfg["common"].get("max_steps"))
    )
    has_s1_val = bool(s1_cfg.get("val_data") or cfg["common"].get("val_data"))

    for st in stages:
        init_from = args.init_from
        resume = args.resume_from
        if st == 2 and init_from is None and resume is None and args.stage == "all":
            latest = find_latest_checkpoint(stage1_out_dir, prefer_best=True)
            if latest is not None:
                init_from = str(latest)
            elif args.dry_run:
                if s1_max_steps is not None:
                    init_from = str(stage1_out_dir / f"checkpoint_step_{s1_max_steps}.pt")
                elif has_s1_val:
                    init_from = str(stage1_out_dir / BEST_CHECKPOINT_FILENAME)
                else:
                    init_from = str(stage1_out_dir / f"checkpoint_epoch_{s1_epochs}.pt")

        train_argv = build_train_argv(
            cfg=cfg,
            stage=st,
            backbone_mode=args.backbone_mode,
            output_root=args.output_root,
            resume_from=resume,
            num_epochs=args.num_epochs,
            max_steps=args.max_steps,
            backup_every=args.backup_every,
            save_every=args.save_every,
            log_every=args.log_every,
            num_workers=args.num_workers,
            init_from=init_from,
        )
        use_ddp = bool(args.ddp or cfg["hardware"].get("ddp", False))
        if use_ddp:
            nproc = (
                int(args.nproc_per_node)
                if args.nproc_per_node is not None
                else int(cfg["hardware"].get("num_gpus", 4))
            )
            sibling_torchrun = Path(args.python_bin).resolve().parent / "torchrun"
            if sibling_torchrun.is_file() and os.access(sibling_torchrun, os.X_OK):
                launcher_prefix = [
                    str(sibling_torchrun),
                    "--standalone",
                    f"--nproc_per_node={nproc}",
                ]
            else:
                launcher_prefix = [
                    args.python_bin,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc_per_node={nproc}",
                ]
            cmd = [*launcher_prefix, "-m", "med_vlm.training.trainer_ddp", *train_argv]
        else:
            cmd = [args.python_bin, "-m", "med_vlm.training.trainer", *train_argv]
        print(f"[{cfg['hardware']['name']} | {args.backbone_mode} | stage={st}{' | DDP' if use_ddp else ''}]")
        print("  " + " ".join(shlex.quote(c) for c in cmd))

        if not args.dry_run:
            subprocess.run(cmd, env=env, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
