# Med-VLM (HEMF)

**Hierarchical Evidential Multi-Branch Fusion (HEMF)** for multi-view and missing-modality dental diagnosis with Vision-Language Models.

## Architecture Summary

- **Heterogeneous Vision SVA** (`med_vlm/models/vision_sva.py`): Fuses global semantics (SigLIP2 ViT) and multi-scale local features (ConvNeXt-L) via sub-grid cross-attention (`vit_cnn`, plus `vit_only` / `cnn_only` ablations).
- **Hierarchical Evidential Fusion** (`med_vlm/models/evidential_ops.py`, `med_vlm/models/hemf_bridge.py`): Beta Subjective Logic fusion (Jøsang Averaging within views/branches, Dempster's Rule across modalities) so missing modalities naturally map to vacuous opinions ($u = 1$) without synthetic imputation.
- **3-Way Backbone Comparison** (`med_vlm/models/hemf_llm.py`): Supports `pure_llm`, `vlm_decoder_only`, and `native_vlm`.

## Repository Layout

```text
Med-VLM/
├── pyproject.toml                       # Pinned dependencies (Python 3.12) & pytest config
├── requirements.txt                     # Pinned pip requirements (mirrors uv.lock)
├── uv.lock                              # Deterministic lockfile
├── configs/
│   ├── hardware/                        # GPU profiles (effective batch size = 32)
│   │   ├── a100_40gb_colab.yaml
│   │   ├── a100_80gb_colab.yaml
│   │   └── rtx_pro_6000.yaml
│   └── experiments/
│       ├── dental_hemf.yaml             # Default 2-stage dental experiment
│       └── ablations/{vit_only,cnn_only}.yaml
├── med_vlm/                             # Core package (constants, data, models, training, evaluation)
├── scripts/
│   ├── setup_env.sh                     # Create & sync isolated .venv
│   ├── prepare_dental_splits.py         # Format data/gpt/{train,valid,test}_gpt.json -> data/splits/
│   ├── launch_from_config.py            # Config-driven 2-stage launcher
│   ├── train.py                         # Direct training CLI
│   ├── run_eval_checkpoint.py           # Checkpoint inference & evaluation
│   ├── setup_and_run_a100_colab.sh      # One-command Colab A100 (40GB/80GB) runner
│   └── setup_and_run_pro6000.sh         # One-command RTX PRO 6000 (96GB) runner
└── tests/                               # 117 unit & integration tests
```

## 1. Setup & Data Preparation

Requires **Python 3.12** (`>=3.12,<3.13`).

```bash
# Create isolated .venv with pinned packages
bash scripts/setup_env.sh
source .venv/bin/activate

# Format official GPT splits -> data/splits/{train,valid,test}.json + label_vocab.json
python scripts/prepare_dental_splits.py --data-dir data --output-dir data/splits
```

## 2. Run Full 2-Stage Training (One Command)

Both scripts automatically format `data/splits/` if missing, run **Stage 1** (`stage1_align`, 3 epochs) followed immediately by **Stage 2** (`stage2_dental`, 4 epochs, initialized from Stage 1's best/final checkpoint), validate after every epoch (`checkpoint_best.pt`, `checkpoint_epoch_<E>.pt`), and write a rolling atomic backup (`checkpoint_resume.pt`) every 200 steps.

### Google Colab (A100 40GB / 80GB — auto-detected)

```bash
bash scripts/setup_and_run_a100_colab.sh \
  --stage all \
  --backbone pure_llm \
  --output-root /content/drive/MyDrive/Med-VLM-outputs
```

### Workstation (RTX PRO 6000 96GB)

```bash
# Single backbone (pure_llm | vlm_decoder_only | native_vlm)
bash scripts/setup_and_run_pro6000.sh \
  --stage all \
  --backbone pure_llm \
  --output-root outputs

# Full 3-way controlled sweep (runs Stage 1 -> Stage 2 for all 3 backbones)
bash scripts/setup_and_run_pro6000.sh \
  --sweep-3way \
  --stage all \
  --output-root outputs
```

### Vision Ablations (`vit_only` / `cnn_only`)

```bash
bash scripts/setup_and_run_pro6000.sh \
  --stage all \
  --backbone pure_llm \
  --experiment configs/experiments/ablations/vit_only.yaml \
  --output-root outputs/ablation_vit_only
```

*(Add `--dry-run` to any command above to preview the exact Stage 1 & Stage 2 commands without training. Pass `PYTHON_BIN=/path/to/python` to use an existing environment.)*

### Resume Interrupted Training

```bash
bash scripts/setup_and_run_pro6000.sh \
  --stage 2 \
  --backbone pure_llm \
  --resume-from outputs/rtx_pro_6000_96gb/pure_llm/stage2_dental/checkpoint_resume.pt \
  --output-root outputs
```

## 3. Evaluation

Evaluate a trained checkpoint (`checkpoint_best.pt` or `checkpoint_epoch_<E>.pt`) on `data/splits/test.json`:

```bash
python scripts/run_eval_checkpoint.py \
  --checkpoint outputs/rtx_pro_6000_96gb/pure_llm/stage2_dental/checkpoint_best.pt \
  --backbone-mode pure_llm \
  --test-data data/splits/test.json \
  --data-root data \
  --label-vocab data/splits/label_vocab.json \
  --task dental_6class \
  --output-dir outputs/eval_pure_llm_test
```

Add `--xray-drop-prob 1.0` (or `0.25`, `0.5`, `0.75`) for missing-modality stress testing, or `--task dental_121class --test-data data/splits/valid.json` for 121-class multi-label validation analysis.

**Output files in `--output-dir`:**
- `predictions.csv`: Raw 2-column `prediction,ground_truth` output.
- `predictions.json`: Per-sample raw & normalized predictions (`"Other"` fallback for out-of-6-class outputs on `dental_6class`) plus evidential uncertainty/conflict signals.
- `metrics.json`: Sample-level & checkup-level Accuracy/Macro-F1 (strictly over the 6 classes), per-class F1, ECE, Error-Detection AUROC, AURC, and ViT/CNN interpretability weights.

## 4. Tests

```bash
pytest -q
```
