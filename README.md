# Med-VLM (HEMF)

**Hierarchical Evidential Multi-Branch Fusion (HEMF)** for missing-modality and multi-view medical Vision-Language Models.

## Repository Layout

```text
Med-VLM/
├── pyproject.toml                  # Pinned package metadata, dependencies, pytest config
├── requirements.txt                # Exact pinned pip requirements (mirrors uv.lock)
├── uv.lock                         # Deterministic cross-dependency lockfile
├── configs/
│   ├── hardware/                   # GPU hardware profiles (effective batch size = 32)
│   │   ├── a100_40gb_colab.yaml
│   │   ├── a100_80gb_colab.yaml
│   │   └── rtx_pro_6000.yaml
│   └── experiments/                # Task/experiment overrides
│       ├── dental_hemf.yaml
│       └── slake_hemf.yaml
├── med_vlm/
│   ├── constants.py                # Shared modality, backbone, and task constants
│   ├── data/                       # Unified multi-image medical dataset, prompting & splits
│   ├── models/                     # Vision SVA, evidential ops, HEMF bridge & LLM wrapper
│   ├── training/                   # 2-stage training loop, CLI config, checkpointing
│   └── evaluation/                 # Trustworthy metrics (F1, ECE, AUROC, AURC) & inference
├── scripts/
│   ├── setup_env.sh                # Create & sync isolated .venv with pinned versions
│   ├── prepare_dental_splits.py    # Format data/gpt train/valid/test JSONs into unified schema
│   ├── prepare_slake.py            # Convert SLAKE VQA JSON into unified schema
│   ├── launch_from_config.py       # Config-driven Stage 1 / Stage 2 launcher
│   ├── train.py                    # Direct training CLI entrypoint
│   ├── run_eval_checkpoint.py      # Batched checkpoint inference & evaluation
│   ├── setup_and_run_a100_colab.sh # Colab A100 bootstrap & run helper
│   └── setup_and_run_pro6000.sh    # RTX PRO 6000 workstation run helper
└── tests/                          # Unit and integration tests
```

## Environment Setup

Create and sync the project's isolated `.venv` with exact pinned library versions (`uv.lock` / `requirements.txt`):

```bash
bash scripts/setup_env.sh
VENV=.venv
source "$VENV/bin/activate"
```

## Data Preparation

Format pre-split `data/gpt/{train_gpt,valid_gpt,test_gpt}.json` into the unified schema and build the label vocabulary:

```bash
"$VENV/bin/python" scripts/prepare_dental_splits.py --data-dir data --output-dir data/splits
```

Convert SLAKE VQA records into the unified schema:

```bash
"$VENV/bin/python" scripts/prepare_slake.py --input-dir data/SLAKE --output-dir data/splits/slake
```

## Training

### Config-Driven Launcher (Recommended)

Preview validated Stage 1 and Stage 2 commands with `--dry-run`:

```bash
"$VENV/bin/python" scripts/launch_from_config.py \
  --config configs/hardware/rtx_pro_6000.yaml \
  --stage all \
  --backbone-mode pure_llm \
  --dry-run
```

Run training on a selected hardware profile (`a100_40gb_colab.yaml`, `a100_80gb_colab.yaml`, or `rtx_pro_6000.yaml`):

```bash
"$VENV/bin/python" scripts/launch_from_config.py \
  --config configs/hardware/a100_80gb_colab.yaml \
  --stage all \
  --backbone-mode pure_llm \
  --output-root outputs
```

Supported `--backbone-mode` values for 3-way controlled ablations: `pure_llm`, `vlm_decoder_only`, and `native_vlm`.

### Direct Training CLI

```bash
"$VENV/bin/python" scripts/train.py \
  --backbone-mode pure_llm \
  --stage 1 \
  --train-data data/splits/train.json \
  --val-data data/splits/valid.json \
  --data-root data \
  --label-vocab data/splits/label_vocab.json \
  --num-epochs 3 \
  --backup-every 200 \
  --output-dir outputs/stage1_align
```

To resume an interrupted stage from the rolling 200-step backup:

```bash
"$VENV/bin/python" scripts/train.py \
  --backbone-mode pure_llm \
  --stage 2 \
  --train-data data/splits/train.json \
  --val-data data/splits/valid.json \
  --data-root data \
  --label-vocab data/splits/label_vocab.json \
  --num-epochs 4 \
  --backup-every 200 \
  --resume-from outputs/rtx_pro_6000_96gb/pure_llm/stage2_dental/checkpoint_resume.pt \
  --output-dir outputs/rtx_pro_6000_96gb/pure_llm/stage2_dental
```

## Evaluation

Run batched inference and trustworthy evaluation (Accuracy, Macro-F1, Checkup-level F1, ECE, AUROC, AURC) on a saved checkpoint (`checkpoint_best.pt` or `checkpoint_epoch_<E>.pt`):

```bash
"$VENV/bin/python" scripts/run_eval_checkpoint.py \
  --checkpoint outputs/rtx_pro_6000_96gb/pure_llm/stage2_dental/checkpoint_best.pt \
  --test-data data/splits/test.json \
  --data-root data \
  --label-vocab data/splits/label_vocab.json \
  --task dental_6class \
  --output-dir outputs/eval_pure_llm_best
```

This writes `predictions.csv`, `predictions.json`, and `metrics.json` to `--output-dir`.

## Running Tests

```bash
.venv/bin/pytest
```
