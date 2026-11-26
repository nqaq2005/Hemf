#!/usr/bin/env bash
# ==============================================================================
# Setup & Launch Script for 1x NVIDIA A100 40GB / 80GB (Google Colab)
# Usage:
#   bash scripts/setup_and_run_a100_colab.sh --dry-run
#   bash scripts/setup_and_run_a100_colab.sh --stage 1 --backbone pure_llm
#   bash scripts/setup_and_run_a100_colab.sh --stage all --backbone vlm_decoder_only \
#       --output-root /content/drive/MyDrive/Med-VLM-outputs
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STAGE="all"
BACKBONE="pure_llm"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
CONFIG_PATH=""
EXPERIMENT_PATH="configs/experiments/dental_hemf.yaml"
RESUME_FROM=""
NUM_EPOCHS=""
MAX_STEPS=""
BACKUP_EVERY=""
SAVE_EVERY=""
LOG_EVERY=""
NUM_WORKERS=""
DRY_RUN=""
SKIP_INSTALL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --backbone|--backbone-mode) BACKBONE="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --config) CONFIG_PATH="$2"; shift 2 ;;
    --experiment) EXPERIMENT_PATH="$2"; shift 2 ;;
    --resume-from) RESUME_FROM="$2"; shift 2 ;;
    --num-epochs) NUM_EPOCHS="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --backup-every) BACKUP_EVERY="$2"; shift 2 ;;
    --save-every) SAVE_EVERY="$2"; shift 2 ;;
    --log-every) LOG_EVERY="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --dry-run) DRY_RUN="--dry-run"; shift ;;
    --skip-install) SKIP_INSTALL=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="$PYTHON_BIN"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
  PYTHON_BIN="$VIRTUAL_ENV/bin/python"
elif [[ -x "/home/nqaq2005/Projects/seminar/MBVLF-Multi-Branch-VL/.venv/bin/python" ]]; then
  PYTHON_BIN="/home/nqaq2005/Projects/seminar/MBVLF-Multi-Branch-VL/.venv/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Auto-detect A100 40GB vs 80GB from nvidia-smi when --config is not specified
GPU_VRAM_MIB=0
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
fi

if [[ -z "$CONFIG_PATH" ]]; then
  if [[ "$GPU_VRAM_MIB" =~ ^[0-9]+$ ]] && [[ "$GPU_VRAM_MIB" -gt 0 ]] && [[ "$GPU_VRAM_MIB" -lt 60000 ]]; then
    CONFIG_PATH="configs/hardware/a100_40gb_colab.yaml"
  else
    CONFIG_PATH="configs/hardware/a100_80gb_colab.yaml"
  fi
fi

echo "=== [A100 Colab] Preflight Check ==="
echo "Repo root:   $REPO_ROOT"
echo "Python:      $PYTHON_BIN"
echo "Config:      $CONFIG_PATH (detected VRAM: ${GPU_VRAM_MIB} MiB)"
echo "Output root: $OUTPUT_ROOT"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "[WARN] nvidia-smi not found (OK for --dry-run)."
fi

# Colab-friendly env vars
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"
export HF_HOME="${HF_HOME:-/content/hf_cache}"

if [[ "$SKIP_INSTALL" -eq 0 && -z "$DRY_RUN" ]]; then
  if ! "$PYTHON_BIN" -c "import torch, transformers, timm, peft, accelerate, yaml" >/dev/null 2>&1; then
    echo "Installing required packages into $PYTHON_BIN ..."
    "$PYTHON_BIN" -m pip install -q -U torch torchvision transformers timm peft accelerate pyyaml pillow numpy pytest
  fi
fi

# Ensure formatted GPT splits & label vocab exist
if [[ ! -f "data/splits/train.json" || ! -f "data/splits/valid.json" || ! -f "data/splits/test.json" || ! -f "data/splits/label_vocab.json" ]]; then
  echo "Formatting data/gpt splits & building label vocabulary..."
  "$PYTHON_BIN" scripts/prepare_dental_splits.py
fi

EXTRA_ARGS=()
[[ -n "$EXPERIMENT_PATH" ]] && EXTRA_ARGS+=(--experiment "$EXPERIMENT_PATH")
[[ -n "$RESUME_FROM" ]] && EXTRA_ARGS+=(--resume-from "$RESUME_FROM")
[[ -n "$NUM_EPOCHS" ]] && EXTRA_ARGS+=(--num-epochs "$NUM_EPOCHS")
[[ -n "$MAX_STEPS" ]] && EXTRA_ARGS+=(--max-steps "$MAX_STEPS")
[[ -n "$BACKUP_EVERY" ]] && EXTRA_ARGS+=(--backup-every "$BACKUP_EVERY")
[[ -n "$SAVE_EVERY" ]] && EXTRA_ARGS+=(--save-every "$SAVE_EVERY")
[[ -n "$LOG_EVERY" ]] && EXTRA_ARGS+=(--log-every "$LOG_EVERY")
[[ -n "$NUM_WORKERS" ]] && EXTRA_ARGS+=(--num-workers "$NUM_WORKERS")
[[ -n "$DRY_RUN" ]] && EXTRA_ARGS+=("$DRY_RUN")

"$PYTHON_BIN" scripts/launch_from_config.py \
  --config "$CONFIG_PATH" \
  --stage "$STAGE" \
  --backbone-mode "$BACKBONE" \
  --output-root "$OUTPUT_ROOT" \
  --python-bin "$PYTHON_BIN" \
  "${EXTRA_ARGS[@]}"
