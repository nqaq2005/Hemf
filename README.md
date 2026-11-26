Med-VLM/
├── README.md
├── pyproject.toml
├── configs/
│   ├── hardware/
│   │   ├── a100_40gb_colab.yaml
│   │   ├── a100_80gb_colab.yaml
│   │   └── rtx_pro_6000.yaml
│   └── experiments/
│       ├── dental_hemf.yaml
│       ├── slake_hemf.yaml
│       └── ablations/
├── med_vlm/
│   ├── __init__.py
│   ├── constants.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── unified_dataset.py
│   │   ├── prompting.py
│   │   └── splits.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── evidential_ops.py
│   │   ├── vision_sva.py
│   │   ├── hemf_bridge.py
│   │   └── hemf_llm.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py
│   │   └── checkpointing.py
│   └── evaluation/
│       ├── __init__.py
│       ├── inference.py
│       ├── evaluator.py
│       └── metrics.py
├── scripts/
│   ├── prepare_data.py
│   ├── train.py
│   ├── eval_checkpoint.py
│   ├── launch_from_config.py
│   ├── setup_and_run_a100_colab.sh
│   └── setup_and_run_pro6000.sh
└── tests/
    ├── __init__.py
    ├── data/
    ├── models/
    ├── training/
    └── evaluation/