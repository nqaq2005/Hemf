from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from torchvision import transforms

from med_vlm.constants import MODALITY_OTHER, MODALITY_RGB, MODALITY_XRAY
from med_vlm.data.prompting import (
    format_chat_prompt,
    prepare_native_vlm_inputs,
    prepare_text_tensors,
)
from med_vlm.data.splits import (
    SLAKE_OTHER_CONCEPT,
    build_label_vocab,
    build_slake_concept_vocab,
    convert_slake_directory,
    convert_slake_records,
    format_gpt_split,
    generate_all_splits,
    normalize_record,
)
from med_vlm.data.unified_dataset import (
    MultiImageCollator,
    UnifiedMedicalDataset,
    strip_rgb_prompt_block,
)


def test_normalize_record_separates_patient_info_and_infers_modalities():
    raw_en = {
        "messages": [
            {
                "role": "user",
                "content": (
                    "What is the condition?\n\n"
                    "Images:\nimage-1: <image>\n\n"
                    "X-Rays:\nxray-1: <image>\n\n"
                    "Patient Information:\nAge: 15\nGender: Female\nChief Complaint: Checkup."
                ),
            },
            {"role": "assistant", "content": "Diagnosis: Dental Caries"},
        ],
        "images": [
            "Images/Photographs/4781-001-01.jpg",
            "Images/Radiographs/4781-001-02.jpg",
        ],
        "target_labels": ["Dental Caries"],
    }

    rec = normalize_record(raw_en, record_id="dental_0")
    assert rec["id"] == "dental_0"
    assert rec["patient_id"] == "4781"
    assert rec["checkup_id"] == "4781-001"
    assert rec["images"] == raw_en["images"]
    assert rec["modalities"] == [MODALITY_RGB, MODALITY_XRAY]
    assert "Patient Information:" not in rec["question"]
    assert "What is the condition?" in rec["question"]
    assert "Age: 15" in rec["patient_info"]
    assert rec["answer"] == "Diagnosis: Dental Caries"
    assert rec["target_labels"] == ["Dental Caries"]
    assert rec["task_type"] == "dental_cls"

    raw_zh = {
        "messages": [
            {
                "role": "user",
                "content": (
                    "给出疾病名称。\n\n图片:\n图片-1: <image>\n\n"
                    "患者信息:\n年龄: 35\n性别: 男\n主诉: 右上后牙疼痛"
                ),
            },
            {"role": "assistant", "content": "Diagnosis: Pulpitis"},
        ],
        "images": ["Images/Photographs/0127-003-02.jpg"],
        "target_labels": ["Pulpitis"],
    }

    rec_zh = normalize_record(raw_zh, record_id="dental_1")
    assert rec_zh["patient_id"] == "127"
    assert rec_zh["checkup_id"] == "0127-003"
    assert rec_zh["modalities"] == [MODALITY_RGB]
    assert "患者信息:" not in rec_zh["question"]
    assert "给出疾病名称。" in rec_zh["question"]
    assert "年龄: 35" in rec_zh["patient_info"]


def test_generate_all_splits_formats_gpt_only_without_resplitting_or_external_csv(
    tmp_path: Path,
) -> None:
    gpt_dir = tmp_path / "data" / "gpt"
    gpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "data" / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-populate legacy files to ensure generate_all_splits removes stale files cleanly
    for stale in (
        "patient_disjoint_train.json",
        "stage1_clinical_align.json",
        "official_train.json",
    ):
        (out_dir / stale).write_text("[]", encoding="utf-8")

    # Intentionally keep the same patient_id ("1") across train/valid/test to verify NO re-splitting occurs,
    # and omit complete_dataset.csv completely to prove zero external file dependency.
    raw_train = [
        {
            "messages": [
                {"role": "user", "content": "Diagnose.\n\nPatient Information:\nAge: 20"},
                {"role": "assistant", "content": "Diagnosis: Dental Caries; RareDisease"},
            ],
            "images": ["Images/Photographs/0001-001-01.jpg"],
            "target_labels": ["Dental Caries", "RareDisease"],
        },
        {
            "messages": [
                {"role": "user", "content": "Empty image row should be skipped."},
                {"role": "assistant", "content": "Diagnosis: Gingivitis"},
            ],
            "images": [],
            "target_labels": ["Gingivitis"],
        },
    ]
    raw_valid = [
        {
            "messages": [
                {"role": "user", "content": "Valid prompt."},
                {"role": "assistant", "content": "Diagnosis: Gingivitis"},
            ],
            "images": ["Images/Photographs/0001-002-01.jpg"],
            "target_labels": ["Gingivitis"],
        }
    ]
    raw_test = [
        {
            "messages": [
                {"role": "user", "content": "Test prompt."},
                {"role": "assistant", "content": "Diagnosis: Dental Caries"},
            ],
            "images": ["Images/Radiographs/0001-003-01.jpg"],
            "target_labels": ["Dental Caries"],
        }
    ]

    (gpt_dir / "train_gpt.json").write_text(json.dumps(raw_train), encoding="utf-8")
    (gpt_dir / "valid_gpt.json").write_text(json.dumps(raw_valid), encoding="utf-8")
    (gpt_dir / "test_gpt.json").write_text(json.dumps(raw_test), encoding="utf-8")

    formatted_tr, skipped_tr = format_gpt_split(raw_train, id_prefix="train")
    assert len(formatted_tr) == 1
    assert skipped_tr == 1
    assert formatted_tr[0]["id"] == "train_0"

    stats = generate_all_splits(data_dir=tmp_path / "data", output_dir=out_dir)
    assert stats["train"] == 1
    assert stats["valid"] == 1
    assert stats["test"] == 1
    assert stats["skipped_empty_images"] == {"train": 1, "valid": 0, "test": 0}
    assert stats["num_labels"] == 3
    assert stats["num_six_class"] == 1
    assert stats["test_source"] == "test_gpt.json"

    for stale in (
        "patient_disjoint_train.json",
        "stage1_clinical_align.json",
        "official_train.json",
    ):
        assert not (out_dir / stale).exists()

    train_out = json.loads((out_dir / "train.json").read_text(encoding="utf-8"))
    valid_out = json.loads((out_dir / "valid.json").read_text(encoding="utf-8"))
    test_out = json.loads((out_dir / "test.json").read_text(encoding="utf-8"))
    vocab_out = json.loads((out_dir / "label_vocab.json").read_text(encoding="utf-8"))

    # Exact checkup membership preserved from original files (no re-splitting across patient_id="1")
    assert [r["checkup_id"] for r in train_out] == ["0001-001"]
    assert [r["checkup_id"] for r in valid_out] == ["0001-002"]
    assert [r["checkup_id"] for r in test_out] == ["0001-003"]
    assert test_out[0]["modalities"] == [MODALITY_XRAY]

    # Vocab retains all 3 labels across splits, with frequencies counted strictly from train.json
    assert vocab_out["labels"] == ["Dental Caries", "Gingivitis", "RareDisease"]
    assert vocab_out["six_class_labels"] == ["Dental Caries"]
    assert vocab_out["frequencies"] == {"Dental Caries": 1, "Gingivitis": 0, "RareDisease": 1}


def test_generate_all_splits_falls_back_to_test_chatgpt_when_test_gpt_absent(
    tmp_path: Path,
) -> None:
    gpt_dir = tmp_path / "data" / "gpt"
    gpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "data" / "splits"

    sample = [
        {
            "messages": [
                {"role": "user", "content": "Check."},
                {"role": "assistant", "content": "Diagnosis: Pulpitis"},
            ],
            "images": ["Images/Photographs/0002-001-01.jpg"],
            "target_labels": ["Pulpitis"],
        }
    ]
    (gpt_dir / "train_gpt.json").write_text(json.dumps(sample), encoding="utf-8")
    (gpt_dir / "valid_gpt.json").write_text(json.dumps(sample), encoding="utf-8")
    (gpt_dir / "test_chatgpt.json").write_text(json.dumps(sample), encoding="utf-8")

    stats = generate_all_splits(data_dir=tmp_path / "data", output_dir=out_dir)
    assert stats["test"] == 1
    assert stats["test_source"] == "test_chatgpt.json"


def test_build_label_vocab_buckets_and_six_class_subset():
    records = (
        [{"target_labels": ["Dental Caries"]} for _ in range(600)]
        + [{"target_labels": ["Gingivitis"]} for _ in range(100)]
        + [{"target_labels": ["Rare Lesion"]} for _ in range(5)]
    )
    vocab = build_label_vocab(
        records,
        six_class_labels=["Gingivitis", "Dental Caries"],
        head_threshold=500,
        medium_threshold=50,
    )

    assert vocab["labels"] == ["Dental Caries", "Gingivitis", "Rare Lesion"]
    assert vocab["label_to_id"] == {"Dental Caries": 0, "Gingivitis": 1, "Rare Lesion": 2}
    assert vocab["six_class_labels"] == ["Dental Caries", "Gingivitis"]
    assert vocab["frequencies"] == {"Dental Caries": 600, "Gingivitis": 100, "Rare Lesion": 5}
    assert vocab["buckets"]["head"] == ["Dental Caries"]
    assert vocab["buckets"]["medium"] == ["Gingivitis"]
    assert vocab["buckets"]["tail"] == ["Rare Lesion"]


def test_build_label_vocab_train_only_frequencies_and_default_thresholds():
    train_records = (
        [{"target_labels": ["Dental Caries"]} for _ in range(210)]
        + [{"target_labels": ["Gingivitis"]} for _ in range(25)]
    )
    test_only_records = [{"target_labels": ["TestOnlyRare"]} for _ in range(3)]
    all_records = train_records + test_only_records

    vocab = build_label_vocab(
        all_records,
        six_class_labels=["Dental Caries", "Gingivitis"],
        frequency_records=train_records,
    )

    # Test-only label is preserved in labels/label_to_id with 0 training frequency (no test leakage)
    assert vocab["labels"] == ["Dental Caries", "Gingivitis", "TestOnlyRare"]
    assert vocab["label_to_id"] == {"Dental Caries": 0, "Gingivitis": 1, "TestOnlyRare": 2}
    assert vocab["frequencies"] == {"Dental Caries": 210, "Gingivitis": 25, "TestOnlyRare": 0}
    # Default thresholds match metrics.py (head >= 200, medium >= 20, tail < 20)
    assert vocab["buckets"]["head"] == ["Dental Caries"]
    assert vocab["buckets"]["medium"] == ["Gingivitis"]
    assert vocab["buckets"]["tail"] == ["TestOnlyRare"]


def test_convert_slake_records_maps_modalities_and_preserves_answer_type():
    raw_slake = [
        {
            "qid": 101,
            "img_id": 12,
            "img_name": "xmlab12/source.jpg",
            "question": "Is there pneumonia in this chest X-ray?",
            "answer": "Yes",
            "modality": "X-Ray",
            "answer_type": "CLOSED",
            "q_lang": "en",
        },
        {
            "qid": 102,
            "img_id": 34,
            "img_name": "xmlab34/source.jpg",
            "question": "图中显示的器官是什么？",
            "answer": "肝脏",
            "modality": "CT",
            "answer_type": "OPEN",
            "q_lang": "zh",
        },
        {
            "qid": 103,
            "img_id": 56,
            "img_name": "xmlab56/source.jpg",
            "question": "What modality is this brain scan?",
            "answer": "MRI",
            "modality": "MRI",
            "answer_type": "OPEN",
            "q_lang": "en",
        },
    ]

    converted = convert_slake_records(raw_slake, img_root="slake/imgs")
    assert len(converted) == 3

    r0, r1, r2 = converted
    assert r0["id"] == "slake_101"
    assert r0["images"] == ["slake/imgs/xmlab12/source.jpg"]
    assert r0["modalities"] == [MODALITY_XRAY]
    assert r0["task_type"] == "slake_vqa"
    assert r0["answer_type"] == "CLOSED"
    assert r0["patient_info"] == ""
    assert r0["target_labels"] == []
    assert r0["answer"] == "Yes"

    assert r1["modalities"] == [MODALITY_OTHER]
    assert r1["answer_type"] == "OPEN"
    assert r1["question"] == "图中显示的器官是什么？"
    assert r1["answer"] == "肝脏"

    assert r2["modalities"] == [MODALITY_OTHER]
    assert r2["answer_type"] == "OPEN"


def test_build_slake_concept_vocab_and_convert_slake_directory_zero_test_leakage(
    tmp_path: Path,
) -> None:
    raw_in = tmp_path / "raw_slake"
    raw_in.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "splits_slake"

    # Train has 4 distinct answers: "yes" (3), "lung" (2), "ct" (2), "spleen" (1)
    # With num_concepts=4 -> top 3 canonical answers ("yes", "ct", "lung" via alphabetical tie-break) + "__other__"
    train_raw = [
        {"qid": 1, "img_id": 1, "img_name": "xmlab1/source.jpg", "question": "Q1", "answer": "Yes", "modality": "X-Ray", "answer_type": "CLOSED"},
        {"qid": 2, "img_id": 1, "img_name": "xmlab1/source.jpg", "question": "Q2", "answer": " yes ", "modality": "X-Ray", "answer_type": "CLOSED"},
        {"qid": 3, "img_id": 2, "img_name": "xmlab2/source.jpg", "question": "Q3", "answer": "YES", "modality": "X-Ray", "answer_type": "CLOSED"},
        {"qid": 4, "img_id": 2, "img_name": "xmlab2/source.jpg", "question": "Q4", "answer": "Lung", "modality": "CT", "answer_type": "OPEN"},
        {"qid": 5, "img_id": 3, "img_name": "xmlab3/source.jpg", "question": "Q5", "answer": "lung", "modality": "CT", "answer_type": "OPEN"},
        {"qid": 6, "img_id": 3, "img_name": "xmlab3/source.jpg", "question": "Q6", "answer": "CT", "modality": "CT", "answer_type": "OPEN"},
        {"qid": 7, "img_id": 4, "img_name": "xmlab4/source.jpg", "question": "Q7", "answer": "ct", "modality": "CT", "answer_type": "OPEN"},
        {"qid": 8, "img_id": 4, "img_name": "xmlab4/source.jpg", "question": "Q8", "answer": "Spleen", "modality": "MRI", "answer_type": "OPEN"},
    ]
    valid_raw = [
        {"qid": 10, "img_id": 10, "img_name": "xmlab10/source.jpg", "question": "VQ1", "answer": "Lung", "modality": "CT", "answer_type": "OPEN"},
        {"qid": 11, "img_id": 10, "img_name": "xmlab10/source.jpg", "question": "VQ2", "answer": "ValidOnlyOrgan", "modality": "CT", "answer_type": "OPEN"},
    ]
    # Repeat "TestOnlySecret" 100 times in test.json to prove test frequencies NEVER leak into vocab!
    test_raw = [
        {
            "qid": 100 + i,
            "img_id": 20,
            "img_name": "xmlab20/source.jpg",
            "question": f"TQ{i}",
            "answer": "TestOnlySecret",
            "modality": "MRI",
            "answer_type": "OPEN",
        }
        for i in range(10)
    ] + [
        {"qid": 200, "img_id": 21, "img_name": "xmlab21/source.jpg", "question": "TQ_known", "answer": "Yes", "modality": "X-Ray", "answer_type": "CLOSED"},
    ]

    (raw_in / "train.json").write_text(json.dumps(train_raw), encoding="utf-8")
    (raw_in / "validate.json").write_text(json.dumps(valid_raw), encoding="utf-8")
    (raw_in / "test.json").write_text(json.dumps(test_raw), encoding="utf-8")

    direct_vocab = build_slake_concept_vocab(train_raw, num_concepts=4)
    assert direct_vocab["labels"] == ["yes", "ct", "lung", SLAKE_OTHER_CONCEPT]
    assert direct_vocab["label_to_id"] == {"yes": 0, "ct": 1, "lung": 2, SLAKE_OTHER_CONCEPT: 3}
    assert direct_vocab["frequencies"] == {"yes": 3, "ct": 2, "lung": 2, SLAKE_OTHER_CONCEPT: 1}

    stats = convert_slake_directory(
        input_dir=raw_in,
        output_dir=out_dir,
        img_root="slake/imgs",
        num_concepts=4,
    )
    assert stats["slake_train.json"] == 8
    assert stats["slake_valid.json"] == 2
    assert stats["slake_test.json"] == 11
    assert stats["num_concepts"] == 4

    vocab_path = out_dir / "slake_concept_vocab.json"
    assert vocab_path.is_file()
    saved_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    assert saved_vocab == direct_vocab
    assert "testonlysecret" not in saved_vocab["label_to_id"]
    assert "validonlyorgan" not in saved_vocab["label_to_id"]

    train_conv = json.loads((out_dir / "slake_train.json").read_text(encoding="utf-8"))
    valid_conv = json.loads((out_dir / "slake_valid.json").read_text(encoding="utf-8"))
    test_conv = json.loads((out_dir / "slake_test.json").read_text(encoding="utf-8"))

    # Train: top-3 answers get canonical label, tail answer ("Spleen") maps to "__other__"
    assert train_conv[0]["answer"] == "Yes"
    assert train_conv[0]["target_labels"] == ["yes"]
    assert train_conv[7]["answer"] == "Spleen"
    assert train_conv[7]["target_labels"] == [SLAKE_OTHER_CONCEPT]

    # Validation & Test: unseen answers map cleanly to "__other__", seen answers map to canonical label
    assert valid_conv[0]["target_labels"] == ["lung"]
    assert valid_conv[1]["target_labels"] == [SLAKE_OTHER_CONCEPT]
    assert all(rec["target_labels"] == [SLAKE_OTHER_CONCEPT] for rec in test_conv[:10])
    assert test_conv[10]["target_labels"] == ["yes"]

    # Verify UnifiedMedicalDataset produces exact one-hot aux_labels (sum == 1.0) with slake_concept_vocab.json
    _create_dummy_images(
        tmp_path,
        ["slake/imgs/xmlab20/source.jpg", "slake/imgs/xmlab21/source.jpg"],
    )
    ds = UnifiedMedicalDataset(
        records_or_path=out_dir / "slake_test.json",
        data_root=tmp_path,
        label_vocab=vocab_path,
    )
    item_unseen = ds[0]
    item_seen = ds[10]
    assert item_unseen["aux_labels"].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert item_seen["aux_labels"].tolist() == [1.0, 0.0, 0.0, 0.0]



def _create_dummy_images(root: Path, rel_paths: list[str]) -> None:
    for idx, rel in enumerate(rel_paths):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (40, 40), color=(idx * 30 % 255, 100, 150))
        img.save(p)


def test_unified_dataset_and_collator_handle_variable_images_and_dual_transforms(tmp_path):
    imgs_a = [
        "Images/Photographs/0001-001-01.jpg",
        "Images/Photographs/0001-001-02.jpg",
        "Images/Radiographs/0001-001-01.jpg",
    ]
    imgs_b = ["Images/Photographs/0002-001-01.jpg"]
    _create_dummy_images(tmp_path, imgs_a + imgs_b)

    records = [
        {
            "id": "rec_a",
            "patient_id": "1",
            "checkup_id": "0001-001",
            "images": imgs_a,
            "modalities": [MODALITY_RGB, MODALITY_RGB, MODALITY_XRAY],
            "question": "Diagnose.",
            "patient_info": "Patient Information:\nAge: 30",
            "answer": "Diagnosis: Dental Caries; Pulpitis",
            "target_labels": ["Dental Caries", "Pulpitis"],
            "task_type": "dental_cls",
        },
        {
            "id": "rec_b",
            "patient_id": "2",
            "checkup_id": "0002-001",
            "images": imgs_b,
            "modalities": [MODALITY_RGB],
            "question": "What disease?",
            "patient_info": "",
            "answer": "Diagnosis: Gingivitis",
            "target_labels": ["Gingivitis"],
            "task_type": "dental_cls",
        },
    ]
    vocab = ["Dental Caries", "Gingivitis", "Pulpitis"]
    vit_tf = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])
    cnn_tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])

    ds = UnifiedMedicalDataset(
        records_or_path=records,
        data_root=tmp_path,
        label_vocab=vocab,
        vit_transform=vit_tf,
        cnn_transform=cnn_tf,
        text_dropout_prob=0.0,
        rgb_drop_prob=0.0,
    )
    assert len(ds) == 2

    collator = MultiImageCollator(max_images=14)
    batch = collator([ds[0], ds[1]])

    assert batch["vit_pixels"].shape == (2, 3, 3, 64, 64)
    assert batch["cnn_pixels"].shape == (2, 3, 3, 32, 32)
    assert batch["modality_ids"].shape == (2, 3)
    assert batch["modality_ids"].dtype == torch.long
    assert batch["modality_ids"][0].tolist() == [0, 0, 1]
    assert batch["modality_ids"][1].tolist() == [0, -1, -1]

    assert batch["image_mask"].shape == (2, 3)
    assert batch["image_mask"].dtype == torch.bool
    assert batch["image_mask"][0].tolist() == [True, True, True]
    assert batch["image_mask"][1].tolist() == [True, False, False]

    assert batch["aux_labels"].shape == (2, 3)
    assert batch["aux_labels"].dtype == torch.float32
    assert batch["aux_labels"][0].tolist() == [1.0, 0.0, 1.0]
    assert batch["aux_labels"][1].tolist() == [0.0, 1.0, 0.0]

    assert batch["ids"] == ["rec_a", "rec_b"]
    assert batch["checkup_ids"] == ["0001-001", "0002-001"]
    assert batch["task_types"] == ["dental_cls", "dental_cls"]
    assert batch["answer_types"] == ["", ""]
    assert batch["target_labels"] == [["Dental Caries", "Pulpitis"], ["Gingivitis"]]
    assert "Age: 30" in batch["questions"][0]
    assert batch["answers"] == ["Diagnosis: Dental Caries; Pulpitis", "Diagnosis: Gingivitis"]


def test_unified_dataset_and_collator_preserve_slake_answer_types_and_target_labels(tmp_path):
    imgs = ["slake/imgs/xmlab1/source.jpg", "slake/imgs/xmlab2/source.jpg"]
    _create_dummy_images(tmp_path, imgs)

    records = [
        {
            "id": "slake_1",
            "patient_id": "slake_1",
            "checkup_id": "xmlab1/source.jpg",
            "images": [imgs[0]],
            "modalities": [MODALITY_XRAY],
            "question": "Is there pneumonia?",
            "patient_info": "",
            "answer": "Yes",
            "target_labels": [],
            "task_type": "slake_vqa",
            "answer_type": "CLOSED",
        },
        {
            "id": "slake_2",
            "patient_id": "slake_2",
            "checkup_id": "xmlab2/source.jpg",
            "images": [imgs[1]],
            "modalities": [MODALITY_OTHER],
            "question": "Where is the lesion?",
            "patient_info": "",
            "answer": "Left lung, upper lobe",
            "target_labels": ["Lung"],
            "task_type": "slake_vqa",
            "answer_type": "OPEN",
        },
    ]

    ds = UnifiedMedicalDataset(
        records_or_path=records,
        data_root=tmp_path,
        label_vocab=["Lung"],
    )
    assert ds[0]["answer_type"] == "CLOSED"
    assert ds[0]["target_labels"] == []
    assert ds[1]["answer_type"] == "OPEN"
    assert ds[1]["target_labels"] == ["Lung"]

    batch = MultiImageCollator(max_images=4)([ds[0], ds[1]])
    assert batch["answer_types"] == ["CLOSED", "OPEN"]
    assert batch["target_labels"] == [[], ["Lung"]]


def test_text_dropout_and_rgb_drop_with_rgb_only_guard_and_max_images(tmp_path):
    imgs_mixed = [
        "Images/Photographs/0001-001-01.jpg",
        "Images/Photographs/0001-001-02.jpg",
        "Images/Radiographs/0001-001-01.jpg",
        "Images/Radiographs/0001-001-02.jpg",
    ]
    imgs_rgb_only = [
        "Images/Photographs/0002-001-01.jpg",
        "Images/Photographs/0002-001-02.jpg",
    ]
    _create_dummy_images(tmp_path, imgs_mixed + imgs_rgb_only)

    records = [
        {
            "id": "mixed",
            "patient_id": "1",
            "checkup_id": "0001-001",
            "images": imgs_mixed,
            "modalities": [MODALITY_RGB, MODALITY_RGB, MODALITY_XRAY, MODALITY_XRAY],
            "question": "Diagnose the oral condition.",
            "patient_info": "Patient Information:\nAge: 45\nChief Complaint: Pain.",
            "answer": "Diagnosis: Pulpitis",
            "target_labels": ["Pulpitis"],
            "task_type": "dental_cls",
        },
        {
            "id": "rgb_only",
            "patient_id": "2",
            "checkup_id": "0002-001",
            "images": imgs_rgb_only,
            "modalities": [MODALITY_RGB, MODALITY_RGB],
            "question": "Inspect photographs.",
            "patient_info": "Patient Information:\nAge: 60",
            "answer": "Diagnosis: Dental Caries",
            "target_labels": ["Dental Caries"],
            "task_type": "dental_cls",
        },
    ]

    ds = UnifiedMedicalDataset(
        records_or_path=records,
        data_root=tmp_path,
        label_vocab={"labels": ["Dental Caries", "Pulpitis"]},
        text_dropout_prob=1.0,
        rgb_drop_prob=1.0,
        seed=123,
    )

    mixed_item = ds[0]
    # Text-Info Dropout: patient_info removed, question preserved
    assert mixed_item["question"] == "Diagnose the oral condition."
    assert "Age: 45" not in mixed_item["question"]
    # RGB dropped from mixed sample -> only 2 X-ray images remain
    assert mixed_item["vit_pixels"].shape[0] == 2
    assert mixed_item["modality_ids"].tolist() == [MODALITY_XRAY, MODALITY_XRAY]

    rgb_item = ds[1]
    # RGB-only sample MUST NOT be left with 0 images
    assert rgb_item["vit_pixels"].shape[0] == 2
    assert rgb_item["modality_ids"].tolist() == [MODALITY_RGB, MODALITY_RGB]

    # Collator enforces max_images cap
    collator = MultiImageCollator(max_images=1)
    batch = collator([mixed_item, rgb_item])
    assert batch["vit_pixels"].shape[:2] == (2, 1)
    assert batch["image_mask"].tolist() == [[True], [True]]


def test_generated_gpt_splits_integrity_and_real_dataset_loading():
    splits_dir = Path("data/splits")
    if not (splits_dir / "train.json").exists():
        pytest.skip("Formatted GPT splits not present")

    for legacy_name in (
        "patient_disjoint_train.json",
        "patient_disjoint_valid.json",
        "patient_disjoint_test_121cls.json",
        "patient_disjoint_test_6cls.json",
        "stage1_clinical_align.json",
        "official_train.json",
        "official_valid.json",
        "official_test_6cls.json",
    ):
        assert not (splits_dir / legacy_name).exists()

    with (splits_dir / "train.json").open(encoding="utf-8") as f:
        train_recs = json.load(f)
    with (splits_dir / "valid.json").open(encoding="utf-8") as f:
        valid_recs = json.load(f)
    with (splits_dir / "test.json").open(encoding="utf-8") as f:
        test_recs = json.load(f)
    with (splits_dir / "label_vocab.json").open(encoding="utf-8") as f:
        vocab = json.load(f)

    assert len(train_recs) == 13224
    assert len(valid_recs) == 1469
    assert len(test_recs) == 1793

    train_cids = {r["checkup_id"] for r in train_recs}
    valid_cids = {r["checkup_id"] for r in valid_recs}
    test_cids = {r["checkup_id"] for r in test_recs}
    assert train_cids.isdisjoint(valid_cids)
    assert train_cids.isdisjoint(test_cids)
    assert valid_cids.isdisjoint(test_cids)

    assert len(vocab["labels"]) == 121
    assert len(vocab["six_class_labels"]) == 6
    buckets = vocab["buckets"]
    assert len(buckets["head"]) + len(buckets["medium"]) + len(buckets["tail"]) == 121

    # Smoke-test loading real images from disk through UnifiedMedicalDataset + MultiImageCollator
    ds = UnifiedMedicalDataset(
        records_or_path=test_recs[:4],
        data_root="data",
        label_vocab=splits_dir / "label_vocab.json",
    )
    batch = MultiImageCollator(max_images=14)([ds[i] for i in range(4)])
    assert batch["vit_pixels"].shape[0] == 4
    assert batch["aux_labels"].shape == (4, 121)
    assert batch["image_mask"].any(dim=1).all()


def test_strip_rgb_prompt_block_and_dataset_rgb_dropout_sync(tmp_path):
    q_en = (
        "What is the condition?\n\n"
        "Images:\nimage-1: <image>\nimage-2: <image>\n\n"
        "X-Rays:\nxray-1: <image>\nxray-2: <image>"
    )
    cleaned_en = strip_rgb_prompt_block(q_en)
    assert "Images:" not in cleaned_en
    assert "image-1" not in cleaned_en
    assert "image-2" not in cleaned_en
    assert "X-Rays:\nxray-1: <image>\nxray-2: <image>" in cleaned_en
    assert "\n\n\n" not in cleaned_en

    q_zh = "给出疾病名称。\n\n图片:\n图片-1: <image>\n\nX光:\nX片-1: <image>"
    cleaned_zh = strip_rgb_prompt_block(q_zh)
    assert "图片" not in cleaned_zh
    assert "X光:\nX片-1: <image>" in cleaned_zh

    imgs_mixed = [
        "Images/Photographs/0001-001-01.jpg",
        "Images/Radiographs/0001-001-01.jpg",
    ]
    imgs_rgb_only = ["Images/Photographs/0002-001-01.jpg"]
    _create_dummy_images(tmp_path, imgs_mixed + imgs_rgb_only)

    records = [
        {
            "id": "mixed_prompt",
            "patient_id": "1",
            "checkup_id": "0001-001",
            "images": imgs_mixed,
            "modalities": [MODALITY_RGB, MODALITY_XRAY],
            "question": (
                "What is the condition?\n\n"
                "Images:\nimage-1: <image>\n\n"
                "X-Rays:\nxray-1: <image>"
            ),
            "patient_info": "Patient Information:\nAge: 28",
            "answer": "Diagnosis: Dental Caries",
            "target_labels": ["Dental Caries"],
            "task_type": "dental_cls",
        },
        {
            "id": "rgb_only_prompt",
            "patient_id": "2",
            "checkup_id": "0002-001",
            "images": imgs_rgb_only,
            "modalities": [MODALITY_RGB],
            "question": "Inspect.\n\nImages:\nimage-1: <image>",
            "patient_info": "",
            "answer": "Diagnosis: Pulpitis",
            "target_labels": ["Pulpitis"],
            "task_type": "dental_cls",
        },
    ]

    ds = UnifiedMedicalDataset(
        records_or_path=records,
        data_root=tmp_path,
        label_vocab=["Dental Caries", "Pulpitis"],
        rgb_drop_prob=1.0,
        seed=7,
    )

    mixed_item = ds[0]
    assert mixed_item["modality_ids"].tolist() == [MODALITY_XRAY]
    assert "X-Rays:\nxray-1: <image>" in mixed_item["question"]
    assert "Images:" not in mixed_item["question"]
    assert "image-1: <image>" not in mixed_item["question"]
    assert "Age: 28" in mixed_item["question"]

    rgb_only_item = ds[1]
    assert rgb_only_item["modality_ids"].tolist() == [MODALITY_RGB]
    assert "Images:\nimage-1: <image>" in rgb_only_item["question"]


def test_return_pil_images_and_collator_respect_max_images_and_rgb_drop(tmp_path):
    imgs_a = [
        "Images/Photographs/0001-001-01.jpg",
        "Images/Radiographs/0001-001-01.jpg",
        "Images/Radiographs/0001-001-02.jpg",
        "Images/Radiographs/0001-001-03.jpg",
    ]
    imgs_b = ["Images/Photographs/0002-001-01.jpg"]
    _create_dummy_images(tmp_path, imgs_a + imgs_b)

    records = [
        {
            "id": "pil_a",
            "patient_id": "1",
            "checkup_id": "0001-001",
            "images": imgs_a,
            "modalities": [MODALITY_RGB, MODALITY_XRAY, MODALITY_XRAY, MODALITY_XRAY],
            "question": "Diagnose.\n\nImages:\nimage-1: <image>\n\nX-Rays:\nxray-1: <image>",
            "patient_info": "",
            "answer": "Diagnosis: Dental Caries",
            "target_labels": ["Dental Caries"],
            "task_type": "dental_cls",
        },
        {
            "id": "pil_b",
            "patient_id": "2",
            "checkup_id": "0002-001",
            "images": imgs_b,
            "modalities": [MODALITY_RGB],
            "question": "Diagnose.",
            "patient_info": "",
            "answer": "Diagnosis: Gingivitis",
            "target_labels": ["Gingivitis"],
            "task_type": "dental_cls",
        },
    ]

    ds = UnifiedMedicalDataset(
        records_or_path=records,
        data_root=tmp_path,
        label_vocab=["Dental Caries", "Gingivitis"],
        rgb_drop_prob=1.0,
        return_pil_images=True,
        seed=42,
    )

    item_a = ds[0]
    item_b = ds[1]
    # 1 RGB dropped -> 3 X-ray PIL images left
    assert len(item_a["pil_images"]) == 3
    assert all(isinstance(im, Image.Image) and im.mode == "RGB" for im in item_a["pil_images"])
    assert len(item_b["pil_images"]) == 1

    # Collator caps at max_images=2
    batch = MultiImageCollator(max_images=2)([item_a, item_b])
    assert "pil_images" in batch
    assert [len(imgs) for imgs in batch["pil_images"]] == [2, 1]
    assert all(isinstance(im, Image.Image) for imgs in batch["pil_images"] for im in imgs)


class _MockChatTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    chat_template = "mock-qwen2.5-template"

    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        assert tokenize is False
        parts = [f"<|{m['role']}|>{m['content']}<|end|>" for m in messages]
        if add_generation_prompt:
            parts.append("<|assistant|>")
        return "".join(parts)

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        self.calls.append((text, add_special_tokens))
        tokens = text.split()
        ids = [10 + (i % 50) for i, _ in enumerate(tokens)] or [10]
        if add_special_tokens:
            ids = [1] + ids
        return {"input_ids": ids}


class _MockRawTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        self.calls.append((text, add_special_tokens))
        ids = [20 + i for i in range(max(1, len(text.split())))]
        if add_special_tokens:
            ids = [1] + ids
        return {"input_ids": ids}


class _MockNativeTokenizer:
    eos_token = "<|im_end|>"
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        tokens = text.split()
        ids = [200 + (idx % 50) for idx, _ in enumerate(tokens)]
        if add_special_tokens and ids:
            ids = [1] + ids
        return {"input_ids": ids}


class _MockNativeVLMProcessor:
    def __init__(self, padding_side: str = "right") -> None:
        self.tokenizer = _MockNativeTokenizer()
        self.padding_side = padding_side
        self.call_count = 0
        self.last_kwargs: dict[str, object] = {}

    def apply_chat_template(
        self,
        messages: list[dict[str, object]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        assert tokenize is False
        parts: list[str] = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, list):
                rendered = " ".join(
                    "<|image_pad|>" if item["type"] == "image" else str(item["text"])
                    for item in content
                )
            else:
                rendered = str(content)
            parts.append(f"<|{role}|> {rendered} <|end|>")
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
        return " ".join(parts)

    def __call__(
        self,
        text: list[str],
        images: list[Image.Image] | None = None,
        padding: bool = True,
        truncation: bool = True,
        max_length: int | None = None,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        self.call_count += 1
        self.last_kwargs = {
            "text": text,
            "images": images,
            "padding": padding,
            "truncation": truncation,
            "max_length": max_length,
            "return_tensors": return_tensors,
        }
        tokenized: list[list[int]] = []
        for t in text:
            words = t.split()
            if truncation and max_length is not None:
                words = words[:max_length]
            tokenized.append([100 + (idx % 80) for idx, _ in enumerate(words)])
        max_len = max(len(seq) for seq in tokenized)
        bsz = len(tokenized)
        input_ids = torch.zeros((bsz, max_len), dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for i, seq in enumerate(tokenized):
            n = len(seq)
            if self.padding_side == "left":
                input_ids[i, max_len - n :] = torch.tensor(seq, dtype=torch.long)
                attention_mask[i, max_len - n :] = 1
            else:
                input_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
                attention_mask[i, :n] = 1

        out: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if images:
            out["pixel_values"] = torch.randn((len(images), 3, 14, 14))
            out["image_grid_thw"] = torch.tensor([[1, 2, 2] for _ in images], dtype=torch.long)
        return out


def test_format_chat_prompt_and_prepare_text_tensors():
    chat_tok = _MockChatTokenizer()
    raw_tok = _MockRawTokenizer()

    # Fallback without chat_template
    assert format_chat_prompt("Hello?", tokenizer=None) == "Hello?\n"
    assert format_chat_prompt("Hello?", tokenizer=raw_tok) == "Hello?\n"

    # Chat template with and without system prompt
    formatted = format_chat_prompt("Diagnose tooth.", tokenizer=chat_tok)
    assert formatted == "<|user|>Diagnose tooth.<|end|><|assistant|>"
    formatted_sys = format_chat_prompt(
        "Diagnose tooth.", tokenizer=chat_tok, system_prompt="You are a dentist."
    )
    assert formatted_sys == "<|system|>You are a dentist.<|end|><|user|>Diagnose tooth.<|end|><|assistant|>"

    batch = {
        "questions": ["What is the diagnosis?", "Short q"],
        "answers": ["Dental Caries", "Gingivitis"],
    }
    prepared_chat = prepare_text_tensors(batch, chat_tok, max_length=64, system_prompt="Medical VLM")
    # Prompt tokenization uses add_special_tokens=False when chat_template is applied
    assert chat_tok.calls[0][1] is False
    assert "<|system|>Medical VLM<|end|>" in chat_tok.calls[0][0]
    assert prepared_chat["input_ids"].shape == prepared_chat["labels"].shape
    # Prompt and pad tokens are masked with -100, answer ends with EOS
    for i in range(2):
        valid_len = int(prepared_chat["attention_mask"][i].sum().item())
        assert prepared_chat["labels"][i, 0].item() == -100
        assert prepared_chat["labels"][i, valid_len - 1].item() == chat_tok.eos_token_id
        if valid_len < prepared_chat["labels"].shape[1]:
            assert (prepared_chat["labels"][i, valid_len:] == -100).all()

    prepared_raw = prepare_text_tensors(batch, raw_tok, max_length=64)
    # Fallback raw tokenizer keeps add_special_tokens=True for prompt
    assert raw_tok.calls[0][1] is True
    assert prepared_raw["input_ids"][0, 0].item() == 1


def test_prepare_native_vlm_inputs_training_and_inference():
    processor = _MockNativeVLMProcessor()
    pil_a = [Image.new("RGB", (24, 24), color=(10, 20, 30)), Image.new("RGB", (24, 24), color=(40, 50, 60))]
    pil_b = [Image.new("RGB", (24, 24), color=(70, 80, 90))]

    batch = {
        "questions": ["Diagnose oral lesion.", "Check radiograph."],
        "answers": ["Dental Caries", "Pulpitis"],
        "pil_images": [pil_a, pil_b],
        "ids": ["s1", "s2"],
    }

    train_out = prepare_native_vlm_inputs(
        batch,
        processor=processor,
        max_length=128,
        training=True,
        system_prompt="Clinical assistant",
    )
    assert train_out["ids"] == ["s1", "s2"]
    assert train_out["input_ids"].shape == train_out["attention_mask"].shape == train_out["labels"].shape
    assert train_out["pixel_values"].shape == (3, 3, 14, 14)
    assert train_out["image_grid_thw"].shape == (3, 3)
    # Prompt tokens and padding are masked with -100; answer tokens remain supervised
    for i in range(2):
        labels = train_out["labels"][i]
        mask = train_out["attention_mask"][i]
        assert labels[0].item() == -100
        assert (labels[mask == 0] == -100).all()
        assert (labels[mask == 1] != -100).any()

    # Inference mode omits labels and preserves pixel_values / image_grid_thw
    infer_out = prepare_native_vlm_inputs(
        batch,
        processor=processor,
        max_length=128,
        training=False,
    )
    assert "labels" not in infer_out
    assert infer_out["pixel_values"].shape == (3, 3, 14, 14)
    assert infer_out["image_grid_thw"].shape == (3, 3)

    # Empty pil_images omits `images` argument when calling processor
    text_only_batch = {
        "questions": ["Text only question."],
        "answers": ["Answer"],
        "pil_images": [[]],
    }
    text_only_out = prepare_native_vlm_inputs(text_only_batch, processor=processor, training=False)
    assert processor.last_kwargs["images"] is None
    assert processor.last_kwargs["truncation"] is True
    assert processor.last_kwargs["max_length"] == 512
    assert "pixel_values" not in text_only_out
    assert "image_grid_thw" not in text_only_out


@pytest.mark.parametrize("padding_side", ["right", "left"])
def test_prepare_native_vlm_inputs_single_pass_no_image_truncation_and_padding_sides(
    padding_side: str,
) -> None:
    """Multimodal training calls processor exactly once, disables truncation, and masks prompts cleanly."""
    processor = _MockNativeVLMProcessor(padding_side=padding_side)
    pil_a = [Image.new("RGB", (16, 16), color=(i * 10, 20, 30)) for i in range(4)]
    pil_b = [Image.new("RGB", (16, 16), color=(70, 80, 90))]

    batch = {
        "questions": ["Diagnose multi view dental condition carefully.", "Short q."],
        "answers": ["Dental Caries Severe", "Pulpitis"],
        "pil_images": [pil_a, pil_b],
    }

    # Intentionally pass a tiny max_length=4 to prove multimodal tokens are NEVER truncated
    out = prepare_native_vlm_inputs(
        batch,
        processor=processor,
        max_length=4,
        training=True,
        system_prompt="Clinical assistant",
    )

    assert processor.call_count == 1
    assert processor.last_kwargs["truncation"] is False
    assert processor.last_kwargs["max_length"] is None
    assert out["input_ids"].shape[1] > 4

    # Sample 0 answer: "Dental Caries Severe<|im_end|>" -> 3 whitespace tokens
    # Sample 1 answer: "Pulpitis<|im_end|>" -> 1 whitespace token
    expected_ans_lens = [3, 1]
    for i, ans_len in enumerate(expected_ans_lens):
        labels = out["labels"][i]
        mask = out["attention_mask"][i]
        input_ids = out["input_ids"][i]

        # All padded positions are -100
        assert (labels[mask == 0] == -100).all()

        valid_pos = torch.nonzero(mask == 1, as_tuple=False).squeeze(-1)
        assert valid_pos.numel() > ans_len
        # All prompt tokens before the answer suffix are -100
        assert (labels[valid_pos[:-ans_len]] == -100).all()
        # Final ans_len valid tokens match input_ids and are unmasked
        assert torch.equal(labels[valid_pos[-ans_len:]], input_ids[valid_pos[-ans_len:]])
        assert (labels[valid_pos[-ans_len:]] != -100).all()








