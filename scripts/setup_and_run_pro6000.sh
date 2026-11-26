#!/usr/bin/env bash
# ==============================================================================
# Setup & Launch Script for 1x NVIDIA RTX PRO 6000 (96GB GDDR7 ECC Workstation)
# Usage:
#   bash scripts/setup_and_run_pro6000.sh --dry-run
#   bash scripts/setup_and_run_pro6000.sh --stage all --backbone pure_llm
#   bash scripts/setup_and_run_pro6000.sh --sweep-3way --stage all
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STAGE="all"
BACKBONE="pure_llm"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
EXPERIMENT_PATH="configs/experiments/dental_hemf.yaml"
RESUME_FROM=""
NUM_EPOCHS=""
MAX_STEPS=""
BACKUP_EVERY=""
SAVE_EVERY=""
LOG_EVERY=""
NUM_WORKERS=""
DRY_RUN=""
SWEEP_3WAY=0
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --backbone|--backbone-mode) BACKBONE="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --experiment) EXPERIMENT_PATH="$2"; shift 2 ;;
    --resume-from) RESUME_FROM="$2"; shift 2 ;;
    --num-epochs) NUM_EPOCHS="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --backup-every) BACKUP_EVERY="$2"; shift 2 ;;
    --save-every) SAVE_EVERY="$2"; shift 2 ;;
    --log-every) LOG_EVERY="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --gpu) GPU_ID="$2"; shift 2 ;;
    --sweep-3way) SWEEP_3WAY=1; shift ;;
    --dry-run) DRY_RUN="--dry-run"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

VENV_DIR="$REPO_ROOT/.venv"
if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="$PYTHON_BIN"
elif [[ -x "$VENV_DIR/bin/python" ]]; then
  PYTHON_BIN="$VENV_DIR/bin/python"
elif [[ -z "$DRY_RUN" ]]; then
  echo "Project .venv not found; creating isolated .venv with pinned dependencies..."
  bash "$REPO_ROOT/scripts/setup_env.sh"
  PYTHON_BIN="$VENV_DIR/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

echo "=== [RTX PRO 6000 96GB] Preflight Check ==="
echo "Repo root:   $REPO_ROOT"
echo "Python:      $PYTHON_BIN"
echo "GPU ID:      $GPU_ID"
echo "Output root: $OUTPUT_ROOT"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"
export NVIDIA_TF32_OVERRIDE="1"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
else
  echo "[WARN] nvidia-smi not found (OK for --dry-run)."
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

if [[ "$SWEEP_3WAY" -eq 1 ]]; then
  echo "=== Running 3-Way Controlled Comparison Sweep (pure_llm, vlm_decoder_only, native_vlm) ==="
  for MODE in pure_llm vlm_decoder_only native_vlm; do
    "$PYTHON_BIN" scripts/launch_from_config.py \
      --config configs/hardware/rtx_pro_6000.yaml \
      --stage "$STAGE" \
      --backbone-mode "$MODE" \
      --output-root "$OUTPUT_ROOT" \
      --python-bin "$PYTHON_BIN" \
      "${EXTRA_ARGS[@]}"
  done
else
  "$PYTHON_BIN" scripts/launch_from_config.py \
    --config configs/hardware/rtx_pro_6000.yaml \
    --stage "$STAGE" \
    --backbone-mode "$BACKBONE" \
    --output-root "$OUTPUT_ROOT" \
    --python-bin "$PYTHON_BIN" \
    "${EXTRA_ARGS[@]}"
fi
