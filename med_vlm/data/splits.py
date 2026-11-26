"""Dataset schema formatting and vocabulary utilities (Dental GPT splits + SLAKE VQA).

Dental pipeline strictly formats the pre-split files inside ``<data_dir>/gpt/``
(``train_gpt.json``, ``valid_gpt.json``, ``test_gpt.json``) into the unified schema
without re-splitting records or reading external files (such as CSV clinical notes).
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from med_vlm.constants import MODALITY_OTHER, MODALITY_RGB, MODALITY_XRAY

__all__ = [
    "MODALITY_RGB",
    "MODALITY_XRAY",
    "MODALITY_OTHER",
    "SLAKE_OTHER_CONCEPT",
    "infer_modality_from_path",
    "extract_patient_and_checkup_id",
    "split_question_and_patient_info",
    "normalize_record",
    "format_gpt_split",
    "build_label_vocab",
    "generate_all_splits",
    "map_slake_modality",
    "build_slake_concept_vocab",
    "convert_slake_records",
    "convert_slake_directory",
]

SLAKE_OTHER_CONCEPT = "__other__"

_PATIENT_INFO_PATTERN = re.compile(r"\n*(Patient Information:|患者信息:)")
_IMAGE_ID_PATTERN = re.compile(r"^(\d+)-(\d+)-")

_LEGACY_SPLIT_FILENAMES: tuple[str, ...] = (
    "official_train.json",
    "official_valid.json",
    "official_test_6cls.json",
    "patient_disjoint_train.json",
    "patient_disjoint_valid.json",
    "patient_disjoint_test_121cls.json",
    "patient_disjoint_test_6cls.json",
    "stage1_clinical_align.json",
)


def infer_modality_from_path(image_path: str) -> int:
    """Infer modality integer ID from an image relative path."""
    lower = image_path.replace("\\", "/").lower()
    if "radiograph" in lower or "xray" in lower or "x-ray" in lower:
        return MODALITY_XRAY
    if "photograph" in lower or "rgb" in lower:
        return MODALITY_RGB
    return MODALITY_OTHER


def extract_patient_and_checkup_id(images: list[str]) -> tuple[str, str]:
    """Extract canonical (patient_id, checkup_id) from image filenames like 0127-001-07.jpg."""
    for img in images:
        base = os.path.basename(img)
        match = _IMAGE_ID_PATTERN.match(base)
        if match:
            patient_num = str(int(match.group(1)))
            checkup_id = f"{match.group(1)}-{match.group(2)}"
            return patient_num, checkup_id
    return "", ""


def split_question_and_patient_info(prompt: str) -> tuple[str, str]:
    """Separate visual prompt text from Patient Information / 患者信息 metadata."""
    match = _PATIENT_INFO_PATTERN.search(prompt)
    if not match:
        return prompt.strip(), ""
    question = prompt[: match.start()].strip()
    patient_info = prompt[match.start() :].strip()
    return question, patient_info


def normalize_record(
    raw_record: dict[str, Any],
    record_id: str,
    task_type: str = "dental_cls",
) -> dict[str, Any]:
    """Convert a raw GPT-format dental record into the unified JSON schema."""
    messages = raw_record.get("messages", [])
    user_content = ""
    assistant_content = raw_record.get("target_text", "")
    for msg in messages:
        if msg.get("role") == "user" and not user_content:
            user_content = msg.get("content", "")
        elif msg.get("role") == "assistant" and not assistant_content:
            assistant_content = msg.get("content", "")

    images = [p.replace("\\", "/") for p in raw_record.get("images", []) if p]
    patient_id, checkup_id = extract_patient_and_checkup_id(images)
    modalities = [infer_modality_from_path(p) for p in images]
    question, patient_info = split_question_and_patient_info(user_content)
    target_labels = list(raw_record.get("target_labels", []))

    return {
        "id": record_id,
        "patient_id": patient_id,
        "checkup_id": checkup_id,
        "images": images,
        "modalities": modalities,
        "question": question,
        "patient_info": patient_info,
        "answer": assistant_content.strip(),
        "target_labels": target_labels,
        "task_type": task_type,
    }


def format_gpt_split(
    raw_records: Iterable[dict[str, Any]],
    id_prefix: str,
    task_type: str = "dental_cls",
) -> tuple[list[dict[str, Any]], int]:
    """Format raw GPT records in-place order without re-splitting; skip empty-image rows."""
    formatted: list[dict[str, Any]] = []
    skipped_empty_images = 0
    for idx, raw in enumerate(raw_records):
        imgs = [p for p in raw.get("images", []) if p]
        if not imgs:
            skipped_empty_images += 1
            continue
        formatted.append(normalize_record(raw, record_id=f"{id_prefix}_{idx}", task_type=task_type))
    return formatted, skipped_empty_images


def build_label_vocab(
    records: Iterable[dict[str, Any]],
    six_class_labels: Iterable[str] | None = None,
    head_threshold: int = 200,
    medium_threshold: int = 20,
    frequency_records: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build sorted label vocabulary, 6-class subset, frequencies, and Head/Medium/Tail buckets.

    When ``frequency_records`` is provided, label frequencies and Head/Medium/Tail buckets are
    computed strictly from ``frequency_records`` (e.g., training split only) to avoid test-set
    frequency leakage, while still retaining all labels from ``records`` in ``labels`` /
    ``label_to_id`` (with frequency ``0`` if unseen in ``frequency_records``).
    """
    records_list = list(records)
    all_labels: set[str] = set()
    for rec in records_list:
        for lbl in rec.get("target_labels", []):
            if lbl:
                all_labels.add(lbl)

    freq_source = records_list if frequency_records is None else frequency_records
    freq: Counter[str] = Counter()
    for rec in freq_source:
        for lbl in rec.get("target_labels", []):
            if lbl:
                all_labels.add(lbl)
                freq[lbl] += 1

    labels = sorted(all_labels)
    label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}
    six_sorted = sorted(set(six_class_labels)) if six_class_labels is not None else []

    head: list[str] = []
    medium: list[str] = []
    tail: list[str] = []
    for lbl in labels:
        count = freq.get(lbl, 0)
        if count >= head_threshold:
            head.append(lbl)
        elif count >= medium_threshold:
            medium.append(lbl)
        else:
            tail.append(lbl)

    return {
        "labels": labels,
        "label_to_id": label_to_id,
        "six_class_labels": six_sorted,
        "frequencies": {lbl: freq.get(lbl, 0) for lbl in labels},
        "buckets": {
            "head": head,
            "medium": medium,
            "tail": tail,
        },
    }


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _resolve_gpt_test_file(gpt_dir: Path) -> Path:
    """Resolve test JSON inside ``data/gpt/`` (prefers ``test_gpt.json``, falls back to ``test_chatgpt.json``)."""
    primary = gpt_dir / "test_gpt.json"
    if primary.is_file():
        return primary
    fallback = gpt_dir / "test_chatgpt.json"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        f"Could not find test_gpt.json (or test_chatgpt.json) inside {gpt_dir}"
    )


def generate_all_splits(
    data_dir: str | Path = "data",
    output_dir: str | Path = "data/splits",
) -> dict[str, Any]:
    """Format pre-split ``data/gpt/{train_gpt,valid_gpt,test_gpt}.json`` into ``output_dir``.

    Preserves exact train/valid/test membership without re-splitting and without reading
    any external dataset files.
    """
    data_path = Path(data_dir)
    out_path = Path(output_dir)
    gpt_dir = data_path / "gpt"

    train_src = gpt_dir / "train_gpt.json"
    valid_src = gpt_dir / "valid_gpt.json"
    test_src = _resolve_gpt_test_file(gpt_dir)

    with train_src.open("r", encoding="utf-8") as f:
        raw_train = json.load(f)
    with valid_src.open("r", encoding="utf-8") as f:
        raw_valid = json.load(f)
    with test_src.open("r", encoding="utf-8") as f:
        raw_test = json.load(f)

    train_records, skipped_train = format_gpt_split(raw_train, id_prefix="train")
    valid_records, skipped_valid = format_gpt_split(raw_valid, id_prefix="valid")
    test_records, skipped_test = format_gpt_split(raw_test, id_prefix="test")

    six_class_labels = sorted(
        {lbl for r in test_records for lbl in r.get("target_labels", []) if lbl}
    )

    all_records = train_records + valid_records + test_records
    label_vocab = build_label_vocab(
        all_records,
        six_class_labels=six_class_labels,
        frequency_records=train_records,
    )

    out_path.mkdir(parents=True, exist_ok=True)
    for legacy_name in _LEGACY_SPLIT_FILENAMES:
        legacy_file = out_path / legacy_name
        if legacy_file.is_file():
            legacy_file.unlink()

    _save_json(out_path / "train.json", train_records)
    _save_json(out_path / "valid.json", valid_records)
    _save_json(out_path / "test.json", test_records)
    _save_json(out_path / "label_vocab.json", label_vocab)

    return {
        "train": len(train_records),
        "valid": len(valid_records),
        "test": len(test_records),
        "skipped_empty_images": {
            "train": skipped_train,
            "valid": skipped_valid,
            "test": skipped_test,
        },
        "num_labels": len(label_vocab["labels"]),
        "num_six_class": len(label_vocab["six_class_labels"]),
        "test_source": test_src.name,
    }


def map_slake_modality(modality: str | None) -> int:
    """Map SLAKE modality string (X-Ray, CT, MRI, etc.) to unified modality ID."""
    if not modality:
        return MODALITY_OTHER
    norm = modality.strip().lower().replace("_", "-")
    if "x-ray" in norm or "xray" in norm or "radiograph" in norm:
        return MODALITY_XRAY
    return MODALITY_OTHER


def build_slake_concept_vocab(
    train_records: Iterable[dict[str, Any]],
    num_concepts: int = 64,
) -> dict[str, Any]:
    """Build SLAKE concept vocabulary from training answers with an ``__other__`` catch-all bucket.

    Counts normalized non-empty answers (``strip().lower()``) strictly from ``train_records``,
    selects up to ``max(1, num_concepts - 1)`` most frequent canonical answers (tie-broken
    alphabetically for determinism), and appends ``SLAKE_OTHER_CONCEPT`` at the end.
    """
    freq: Counter[str] = Counter()
    explicit_other = 0
    for rec in train_records:
        raw_ans = rec.get("answer", "")
        norm_ans = ("" if raw_ans is None else str(raw_ans)).strip().lower()
        if not norm_ans:
            continue
        if norm_ans == SLAKE_OTHER_CONCEPT:
            explicit_other += 1
        else:
            freq[norm_ans] += 1

    top_k = max(1, int(num_concepts) - 1)
    ranked = sorted(freq.keys(), key=lambda ans: (-freq[ans], ans))
    selected = ranked[:top_k]
    selected_set = set(selected)

    labels = [*selected, SLAKE_OTHER_CONCEPT]
    label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}
    other_count = explicit_other + sum(
        count for ans, count in freq.items() if ans not in selected_set
    )
    frequencies = {lbl: freq[lbl] for lbl in selected}
    frequencies[SLAKE_OTHER_CONCEPT] = other_count

    return {
        "labels": labels,
        "label_to_id": label_to_id,
        "frequencies": frequencies,
    }


def convert_slake_records(
    raw_records: list[dict[str, Any]],
    img_root: str = "imgs",
    concept_vocab: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Convert raw SLAKE VQA records into the unified JSON schema."""
    root = img_root.replace("\\", "/").rstrip("/")
    converted: list[dict[str, Any]] = []

    label_to_id: dict[str, int] | None = None
    if concept_vocab is not None:
        if "label_to_id" in concept_vocab:
            label_to_id = {str(k): int(v) for k, v in concept_vocab["label_to_id"].items()}
        elif "labels" in concept_vocab:
            label_to_id = {str(lbl): idx for idx, lbl in enumerate(concept_vocab["labels"])}
        else:
            label_to_id = {str(k): int(v) for k, v in concept_vocab.items()}

    for idx, rec in enumerate(raw_records):
        img_name = str(rec.get("img_name", "")).replace("\\", "/").lstrip("/")
        if not img_name:
            continue

        qid = rec.get("qid", idx)
        img_id = rec.get("img_id", img_name.split("/")[0])
        img_path = f"{root}/{img_name}" if root else img_name
        modality_id = map_slake_modality(rec.get("modality"))

        raw_ans = rec.get("answer", "")
        ans_str = ("" if raw_ans is None else str(raw_ans)).strip()
        if label_to_id is None:
            target_labels: list[str] = []
        else:
            norm_ans = ans_str.lower()
            if norm_ans in label_to_id:
                target_labels = [norm_ans]
            elif norm_ans and SLAKE_OTHER_CONCEPT in label_to_id:
                target_labels = [SLAKE_OTHER_CONCEPT]
            else:
                target_labels = []

        entry: dict[str, Any] = {
            "id": f"slake_{qid}",
            "patient_id": f"slake_{img_id}",
            "checkup_id": img_name,
            "images": [img_path],
            "modalities": [modality_id],
            "question": str(rec.get("question", "")).strip(),
            "patient_info": "",
            "answer": ans_str,
            "target_labels": target_labels,
            "task_type": "slake_vqa",
            "answer_type": str(rec.get("answer_type", "OPEN")).upper(),
        }
        if "q_lang" in rec:
            entry["q_lang"] = str(rec["q_lang"])
        converted.append(entry)

    return converted


def convert_slake_directory(
    input_dir: str | Path,
    output_dir: str | Path = "data/splits/slake",
    img_root: str = "imgs",
    num_concepts: int = 64,
) -> dict[str, int]:
    """Convert SLAKE train/validate/test JSON files in input_dir into unified schema splits."""
    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_by_split: dict[str, list[dict[str, Any]]] = {}
    concept_vocab: dict[str, Any] | None = None
    train_path = in_dir / "train.json"
    if train_path.exists():
        with train_path.open("r", encoding="utf-8") as f:
            raw_train = json.load(f)
        raw_by_split["train.json"] = raw_train
        concept_vocab = build_slake_concept_vocab(raw_train, num_concepts=num_concepts)
        _save_json(out_dir / "slake_concept_vocab.json", concept_vocab)

    split_map = {
        "train.json": "slake_train.json",
        "validate.json": "slake_valid.json",
        "test.json": "slake_test.json",
    }
    stats: dict[str, int] = {}
    for src_name, dst_name in split_map.items():
        if src_name in raw_by_split:
            raw = raw_by_split[src_name]
        else:
            src_path = in_dir / src_name
            if not src_path.exists():
                continue
            with src_path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
        converted = convert_slake_records(raw, img_root=img_root, concept_vocab=concept_vocab)
        _save_json(out_dir / dst_name, converted)
        stats[dst_name] = len(converted)

    if concept_vocab is not None:
        stats["num_concepts"] = len(concept_vocab["labels"])

    return stats
