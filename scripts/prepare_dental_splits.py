"""CLI wrapper to format pre-split data/gpt/{train_gpt,valid_gpt,test_gpt}.json into unified schema."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if importlib.util.find_spec("med_vlm") is None and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from med_vlm.data.splits import generate_all_splits


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Format pre-split data/gpt JSON files into unified Med-VLM schema and label vocab."
    )
    parser.add_argument(
        "--data-dir",
        "--data_dir",
        "--data-root",
        dest="data_dir",
        type=str,
        default="data",
        help="Root data directory containing the gpt/ subfolder (default: data).",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        type=str,
        default="data/splits",
        help="Output directory for formatted train/valid/test.json and label_vocab.json.",
    )
    args = parser.parse_args()

    stats = generate_all_splits(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
