"""CLI wrapper to convert SLAKE VQA JSON files (EN + ZH) into the unified Med-VLM schema."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if importlib.util.find_spec("med_vlm") is None and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from med_vlm.data.splits import convert_slake_directory


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SLAKE VQA splits to unified schema.")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory with train/validate/test.json")
    parser.add_argument("--output_dir", type=str, default="data/splits/slake")
    parser.add_argument("--img_root", type=str, default="imgs")
    args = parser.parse_args()

    stats = convert_slake_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        img_root=args.img_root,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
