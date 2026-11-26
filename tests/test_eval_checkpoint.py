"""Tests for scripts/run_eval_checkpoint.py (CSV + JSON inference & metrics export)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from med_vlm.evaluation.inference import (
    _load_label_counts,
    parse_diagnosis_prediction,
    parse_multilabel_diagnosis_prediction,
    run_inference_and_evaluate,
)
from med_vlm.models.hemf_llm import HEMFConfig, HEMFMedLLM


class _StubTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"
    eos_token = "<eos>"
    pad_token = "<pad>"

    def __init__(self, decoded_texts: list[str] | None = None) -> None:
        self._decoded_texts = decoded_texts

    def __call__(self, texts, padding=True, truncation=True, max_length=64, return_tensors="pt"):
        bs = len(texts)
        return {
            "input_ids": torch.full((bs, 4), 2, dtype=torch.long),
            "attention_mask": torch.ones((bs, 4), dtype=torch.long),
        }

    def batch_decode(self, ids, skip_special_tokens=True):
        if self._decoded_texts is not None:
            return list(self._decoded_texts[: ids.shape[0]])
        return ["Diagnosis: Dental Caries" for _ in range(ids.shape[0])]


def _build_tiny_hemf_model(
    decoded_texts: list[str] | None = None,
    num_classes: int = 6,
) -> HEMFMedLLM:
    torch.manual_seed(0)
    tiny_cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    tiny_llm = Qwen2ForCausalLM(tiny_cfg)
    hemf_cfg = HEMFConfig(
        backbone_mode="pure_llm",
        vision_dim=32,
        num_classes=num_classes,
        num_concepts=8,
        token_budget=8,
        grid_size=2,
        use_stub_vision=True,
    )
    return HEMFMedLLM(hemf_cfg, llm=tiny_llm, tokenizer=_StubTokenizer(decoded_texts=decoded_texts))


def test_parse_diagnosis_prediction_handles_prefixes_and_substrings() -> None:
    candidates = ["Dental Caries", "Gingivitis", "Pulpitis"]
    assert parse_diagnosis_prediction("Diagnosis: Dental Caries.", candidates) == "Dental Caries"
    assert parse_diagnosis_prediction("诊断：Gingivitis\nExtra note", candidates) == "Gingivitis"
    assert parse_diagnosis_prediction("The patient likely has pulpitis on tooth 47.", candidates) == "Pulpitis"
    # Multi-label output: must select primary (first) disease rather than longest later disease
    assert (
        parse_diagnosis_prediction(
            "Diagnosis: Gingivitis; Periodontal Disease; Dental Caries; Tooth Mobility;",
            candidates,
        )
        == "Gingivitis"
    )
    # Out-of-vocabulary prediction falls back to "Other" when fallback_label="Other"
    assert (
        parse_diagnosis_prediction("Diagnosis: Calculus", candidates, fallback_label="Other")
        == "Other"
    )
    assert parse_diagnosis_prediction("", candidates, fallback_label="Other") == "Other"


def test_run_inference_dental_6class_other_fallback_preserves_raw_and_macro_f1(
    tmp_path: Path,
) -> None:
    candidates = ["Dental Caries", "Gingivitis"]
    model = _build_tiny_hemf_model(
        decoded_texts=[
            "Diagnosis: Dental Caries",
            "Diagnosis: Calculus; Tooth Wear",
        ],
        num_classes=6,
    )
    fake_batch = {
        "vit_pixels": torch.randn(2, 2, 3, 16, 16),
        "cnn_pixels": torch.randn(2, 2, 3, 16, 16),
        "modality_ids": torch.tensor([[0, 1], [0, -1]], dtype=torch.long),
        "image_mask": torch.tensor([[True, True], [True, False]], dtype=torch.bool),
        "questions": ["What disease?", "What disease?"],
        "answers": ["Diagnosis: Dental Caries", "Diagnosis: Gingivitis"],
        "ids": ["o1", "o2"],
        "checkup_ids": ["0001-001", "0002-001"],
    }

    metrics = run_inference_and_evaluate(
        model=model,
        dataloader=[fake_batch],
        candidate_labels=candidates,
        task="dental_6class",
        max_new_tokens=6,
        output_dir=tmp_path / "eval_other",
        use_bf16=False,
    )

    # CSV and JSON preserve raw model output and raw ground truth
    with Path(metrics["predictions_csv"]).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[1] == {
        "prediction": "Diagnosis: Calculus; Tooth Wear",
        "ground_truth": "Diagnosis: Gingivitis",
    }

    preds_json = json.loads(Path(metrics["predictions_json"]).read_text(encoding="utf-8"))
    assert preds_json[1]["prediction_raw"] == "Diagnosis: Calculus; Tooth Wear"
    assert preds_json[1]["ground_truth_raw"] == "Diagnosis: Gingivitis"
    assert preds_json[1]["prediction"] == "Other"
    assert preds_json[1]["correct"] == 0

    # Both sample-level and checkup-level Macro-F1 average strictly over the declared classes
    assert set(metrics["per_class_f1"].keys()) == set(candidates)
    assert set(metrics["checkup_level"]["per_class_f1"].keys()) == set(candidates)
    assert metrics["accuracy"] == 0.5
    assert metrics["macro_f1"] == 0.5
    assert metrics["checkup_level"]["accuracy"] == 0.5
    assert metrics["checkup_level"]["macro_f1"] == 0.5


def test_run_inference_and_evaluate_writes_csv_json_and_metrics(tmp_path: Path) -> None:
    torch.manual_seed(0)
    tiny_cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    tiny_llm = Qwen2ForCausalLM(tiny_cfg)
    hemf_cfg = HEMFConfig(
        backbone_mode="pure_llm",
        vision_dim=32,
        num_classes=6,
        num_concepts=8,
        token_budget=8,
        grid_size=2,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(hemf_cfg, llm=tiny_llm, tokenizer=_StubTokenizer())

    fake_batch = {
        "vit_pixels": torch.randn(2, 3, 3, 16, 16),
        "cnn_pixels": torch.randn(2, 3, 3, 16, 16),
        "modality_ids": torch.tensor([[0, 0, 1], [0, 0, -1]], dtype=torch.long),
        "image_mask": torch.tensor([[True, True, True], [True, True, False]], dtype=torch.bool),
        "questions": ["What disease?", "What disease?"],
        "answers": ["Diagnosis: Dental Caries", "Diagnosis: Gingivitis"],
        "ids": ["s1", "s2"],
        "checkup_ids": ["0001-001", "0002-001"],
    }

    metrics = run_inference_and_evaluate(
        model=model,
        dataloader=[fake_batch],
        candidate_labels=["Dental Caries", "Gingivitis", "Pulpitis"],
        task="dental_6class",
        max_new_tokens=4,
        output_dir=tmp_path / "eval_out",
        use_bf16=False,
    )

    csv_path = Path(metrics["predictions_csv"])
    json_path = Path(metrics["predictions_json"])
    metrics_path = tmp_path / "eval_out" / "metrics.json"

    assert csv_path.is_file()
    assert json_path.is_file()
    assert metrics_path.is_file()

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["prediction", "ground_truth"]
        rows = list(reader)
    assert len(rows) == 2
    assert rows[0] == {"prediction": "Diagnosis: Dental Caries", "ground_truth": "Diagnosis: Dental Caries"}
    assert rows[1] == {"prediction": "Diagnosis: Dental Caries", "ground_truth": "Diagnosis: Gingivitis"}

    preds_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(preds_json) == 2
    assert preds_json[0]["has_xray"] is True
    assert preds_json[1]["has_xray"] is False
    assert metrics["accuracy"] == 0.5
    assert metrics["checkup_level"]["accuracy"] == 0.5
    assert set(metrics["per_class_f1"].keys()) == {"Dental Caries", "Gingivitis", "Pulpitis"}
    assert "trustworthy" in metrics
    assert "mean_uncertainty" in metrics and 0.0 <= metrics["mean_uncertainty"] <= 1.0
    assert "mean_conflict" in metrics and 0.0 <= metrics["mean_conflict"] <= 1.0


def test_prepare_text_tensors_masks_prompt_and_appends_eos() -> None:
    from med_vlm.data.prompting import prepare_text_tensors

    class _SimpleTok:
        pad_token_id = 0
        eos_token_id = 99

        def __call__(self, text, add_special_tokens=True):
            toks = [10 + (ord(w[0]) % 20) for w in text.split()]
            if add_special_tokens:
                toks = [1] + toks
            return {"input_ids": toks}

    batch = {
        "questions": ["What is the disease?", "Check teeth"],
        "answers": ["Diagnosis: Gingivitis", "Diagnosis: Pulpitis"],
    }
    out = prepare_text_tensors(batch, _SimpleTok(), max_length=64)
    # Prompt tokens must be masked with -100; answer tokens + EOS (99) must remain unmasked
    for i in range(2):
        lbls = out["labels"][i].tolist()
        ids = out["input_ids"][i].tolist()
        assert lbls[0] == -100  # BOS / prompt masked
        unmasked = [t for t in lbls if t != -100]
        assert len(unmasked) == 3  # "Diagnosis:", "<Disease>", EOS(99)
        assert unmasked[-1] == 99
        # Padding positions must be masked with -100
        for tok, lbl, mask in zip(ids, lbls, out["attention_mask"][i].tolist()):
            if mask == 0:
                assert lbl == -100


def test_parse_multilabel_diagnosis_prediction_and_reexport() -> None:
    import scripts.run_eval_checkpoint as cli_mod

    assert cli_mod.parse_multilabel_diagnosis_prediction is parse_multilabel_diagnosis_prediction

    candidates = ["Dental Caries", "Gingivitis", "Pulpitis", "Periapical Lesion"]
    # Standard multi-disease semicolon-delimited output
    assert parse_multilabel_diagnosis_prediction(
        "Diagnosis: Gingivitis; Dental Caries", candidates
    ) == ["Gingivitis", "Dental Caries"]
    # Chinese prefix, mixed delimiters, and deduplication
    assert parse_multilabel_diagnosis_prediction(
        "诊断：pulpitis，Gingivitis; gingivitis, Periapical Lesion.", candidates
    ) == ["Pulpitis", "Gingivitis", "Periapical Lesion"]
    # Substring fallback when no exact segment matches
    assert parse_multilabel_diagnosis_prediction(
        "Findings indicate possible pulpitis accompanied by dental caries.", candidates
    ) == ["Pulpitis", "Dental Caries"]
    # Empty text
    assert parse_multilabel_diagnosis_prediction("", candidates) == []


def test_load_label_counts_aligns_with_candidate_labels(tmp_path: Path) -> None:
    vocab_path = tmp_path / "label_vocab.json"
    vocab_path.write_text(
        json.dumps(
            {
                "labels": ["Dental Caries", "Gingivitis", "Rare Lesion"],
                "frequencies": {"Dental Caries": 350, "Gingivitis": 40},
            }
        ),
        encoding="utf-8",
    )
    counts = _load_label_counts(vocab_path, ["Dental Caries", "Gingivitis", "Rare Lesion"])
    assert counts == [350, 40, 0]


def test_run_inference_and_evaluate_dental_121class_multilabel_metrics(tmp_path: Path) -> None:
    candidates = ["Dental Caries", "Gingivitis", "Rare Lesion"]
    model = _build_tiny_hemf_model(
        decoded_texts=[
            "Diagnosis: Dental Caries; Gingivitis",
            "Diagnosis: Rare Lesion",
        ],
        num_classes=3,
    )

    fake_batch = {
        "vit_pixels": torch.randn(2, 2, 3, 16, 16),
        "cnn_pixels": torch.randn(2, 2, 3, 16, 16),
        "modality_ids": torch.tensor([[0, 1], [0, -1]], dtype=torch.long),
        "image_mask": torch.tensor([[True, True], [True, False]], dtype=torch.bool),
        "aux_labels": torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]], dtype=torch.float32),
        "questions": ["Diagnose all conditions.", "Diagnose all conditions."],
        "answers": ["Diagnosis: Dental Caries; Gingivitis", "Diagnosis: Gingivitis; Rare Lesion"],
        "ids": ["m1", "m2"],
        "checkup_ids": ["0001-001", "0002-001"],
    }

    metrics = run_inference_and_evaluate(
        model=model,
        dataloader=[fake_batch],
        candidate_labels=candidates,
        task="dental_121class",
        max_new_tokens=8,
        output_dir=tmp_path / "eval_121",
        use_bf16=False,
        label_counts=[300, 50, 5],
        head_thresh=200,
        tail_thresh=20,
    )

    assert "micro_f1" in metrics
    assert "macro_f1" in metrics
    assert "head_macro_f1" in metrics
    assert "medium_macro_f1" in metrics
    assert "tail_macro_f1" in metrics
    assert "trustworthy" in metrics
    assert "mean_uncertainty" in metrics and 0.0 <= metrics["mean_uncertainty"] <= 1.0
    assert "mean_conflict" in metrics and 0.0 <= metrics["mean_conflict"] <= 1.0
    # Sample 0: exact match [1, 1, 0] vs [1, 1, 0]; Sample 1: [0, 1, 1] vs [0, 0, 1]
    # Per-class F1: Caries=1.0 (head), Gingivitis=2/3 (medium), Rare Lesion=1.0 (tail)
    assert metrics["head_macro_f1"] == 1.0
    assert abs(metrics["medium_macro_f1"] - (2.0 / 3.0)) < 1e-6
    assert metrics["tail_macro_f1"] == 1.0
    # Total TP=3, FP=0, FN=1 -> micro_f1 = 6/7
    assert abs(metrics["micro_f1"] - (6.0 / 7.0)) < 1e-6


def test_run_inference_and_evaluate_slake_vqa_preserves_answer_types_and_commas(tmp_path: Path) -> None:
    model = _build_tiny_hemf_model(
        decoded_texts=["Yes", "Left lung, upper lobe"],
        num_classes=3,
    )

    fake_batch = {
        "vit_pixels": torch.randn(2, 1, 3, 16, 16),
        "cnn_pixels": torch.randn(2, 1, 3, 16, 16),
        "modality_ids": torch.tensor([[1], [2]], dtype=torch.long),
        "image_mask": torch.tensor([[True], [True]], dtype=torch.bool),
        "questions": ["Is there pneumonia?", "Where is the lesion?"],
        "answers": ["Yes", "Left lung, upper lobe"],
        "ids": ["slake_1", "slake_2"],
        "checkup_ids": ["xmlab1/source.jpg", "xmlab2/source.jpg"],
        "answer_types": ["CLOSED", "OPEN"],
    }

    # Pass unrelated dental candidate labels to verify SLAKE VQA does NOT filter through dental labels
    metrics = run_inference_and_evaluate(
        model=model,
        dataloader=[fake_batch],
        candidate_labels=["Dental Caries", "Gingivitis", "Pulpitis"],
        task="slake_vqa",
        max_new_tokens=8,
        output_dir=tmp_path / "eval_slake",
        use_bf16=False,
    )

    assert metrics["closed_accuracy"] == 1.0
    assert metrics["open_token_f1"] == 1.0
    assert metrics["open_exact_match"] == 1.0
    assert metrics["num_closed"] == 1
    assert metrics["num_open"] == 1
    assert "trustworthy" in metrics
    assert "mean_uncertainty" in metrics and 0.0 <= metrics["mean_uncertainty"] <= 1.0
    assert "mean_conflict" in metrics and 0.0 <= metrics["mean_conflict"] <= 1.0

    preds_json = json.loads(Path(metrics["predictions_json"]).read_text(encoding="utf-8"))
    assert preds_json[0]["prediction"] == "Yes"
    assert preds_json[0]["answer_type"] == "CLOSED"
    assert preds_json[1]["prediction"] == "Left lung, upper lobe"
    assert preds_json[1]["ground_truth"] == "Left lung, upper lobe"
    assert preds_json[1]["answer_type"] == "OPEN"


def test_run_inference_and_evaluate_uses_chat_template_when_present(tmp_path: Path) -> None:
    class _ChatTemplateTokenizer(_StubTokenizer):
        chat_template = "dummy-chat-template"

        def __init__(self) -> None:
            super().__init__(decoded_texts=["Diagnosis: Dental Caries", "Diagnosis: Gingivitis"])
            self.template_calls: list[dict[str, object]] = []
            self.seen_texts: list[str] = []

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            self.template_calls.append(
                {
                    "messages": messages,
                    "tokenize": tokenize,
                    "add_generation_prompt": add_generation_prompt,
                }
            )
            return f"<|im_start|>user\n{messages[-1]['content']}<|im_end|>\n<|im_start|>assistant\n"

        def __call__(self, texts, padding=True, truncation=True, max_length=64, return_tensors="pt"):
            self.seen_texts.extend(list(texts))
            return super().__call__(
                texts,
                padding=padding,
                truncation=truncation,
                max_length=max_length,
                return_tensors=return_tensors,
            )

    torch.manual_seed(0)
    tiny_cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    tok = _ChatTemplateTokenizer()
    hemf_cfg = HEMFConfig(
        backbone_mode="pure_llm",
        vision_dim=32,
        num_classes=6,
        num_concepts=8,
        token_budget=8,
        grid_size=2,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(hemf_cfg, llm=Qwen2ForCausalLM(tiny_cfg), tokenizer=tok)

    fake_batch = {
        "vit_pixels": torch.randn(2, 2, 3, 16, 16),
        "cnn_pixels": torch.randn(2, 2, 3, 16, 16),
        "modality_ids": torch.tensor([[0, 1], [0, -1]], dtype=torch.long),
        "image_mask": torch.tensor([[True, True], [True, False]], dtype=torch.bool),
        "questions": ["What disease?", "Check gums."],
        "answers": ["Diagnosis: Dental Caries", "Diagnosis: Gingivitis"],
        "ids": ["c1", "c2"],
        "checkup_ids": ["0001-001", "0002-001"],
    }

    metrics = run_inference_and_evaluate(
        model=model,
        dataloader=[fake_batch],
        candidate_labels=["Dental Caries", "Gingivitis", "Pulpitis"],
        task="dental_6class",
        max_new_tokens=4,
        output_dir=tmp_path / "eval_chat_tpl",
        use_bf16=False,
    )

    assert metrics["accuracy"] == 1.0
    assert len(tok.template_calls) == 2
    assert all(call["tokenize"] is False for call in tok.template_calls)
    assert all(call["add_generation_prompt"] is True for call in tok.template_calls)
    assert tok.seen_texts == [
        "<|im_start|>user\nWhat disease?<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\nCheck gums.<|im_end|>\n<|im_start|>assistant\n",
    ]


def test_run_inference_and_evaluate_native_vlm_passes_pixel_values_and_grid_thw(tmp_path: Path) -> None:
    from PIL import Image

    expected_pv = torch.randn(4, 16)
    expected_grid = torch.tensor([[1, 2, 2]], dtype=torch.long)

    class _MockVLMProcessor:
        def __init__(self) -> None:
            self.tokenizer = _StubTokenizer(decoded_texts=["Diagnosis: Dental Caries"])
            self.seen_images: list[object] = []

        def apply_chat_template(
            self,
            messages: list[dict[str, object]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            return "<|vision_start|><|image_pad|><|vision_end|>What disease?"

        def __call__(
            self,
            text=None,
            images=None,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
            **kwargs,
        ) -> dict[str, torch.Tensor]:
            if images is not None:
                self.seen_images.extend(list(images))
            bs = len(text) if isinstance(text, list) else 1
            return {
                "input_ids": torch.full((bs, 5), 3, dtype=torch.long),
                "attention_mask": torch.ones((bs, 5), dtype=torch.long),
                "pixel_values": expected_pv,
                "image_grid_thw": expected_grid,
            }

    class _SpyNativeVLMModel(torch.nn.Module):
        def __init__(self, processor: _MockVLMProcessor) -> None:
            super().__init__()
            self._dummy = torch.nn.Parameter(torch.zeros(1))
            self.backbone_mode = "native_vlm"
            self.processor = processor
            self.tokenizer = processor.tokenizer
            self.last_generate_kwargs: dict[str, object] = {}

        def generate(self, **kwargs):
            self.last_generate_kwargs = kwargs
            return {
                "texts": ["Diagnosis: Dental Caries"],
                "u_patient": torch.tensor([0.2]),
                "u_rgb": torch.tensor([0.2]),
                "u_xray": torch.tensor([1.0]),
                "conflict": torch.tensor([0.0]),
            }

    proc = _MockVLMProcessor()
    model = _SpyNativeVLMModel(proc)

    fake_batch = {
        "vit_pixels": torch.randn(1, 1, 3, 16, 16),
        "cnn_pixels": torch.randn(1, 1, 3, 16, 16),
        "modality_ids": torch.tensor([[0]], dtype=torch.long),
        "image_mask": torch.tensor([[True]], dtype=torch.bool),
        "pil_images": [[Image.new("RGB", (16, 16))]],
        "questions": ["What disease?"],
        "answers": ["Diagnosis: Dental Caries"],
        "ids": ["v1"],
        "checkup_ids": ["0001-001"],
    }

    metrics = run_inference_and_evaluate(
        model=model,
        dataloader=[fake_batch],
        candidate_labels=["Dental Caries", "Gingivitis", "Pulpitis"],
        task="dental_6class",
        max_new_tokens=4,
        output_dir=tmp_path / "eval_native_vlm",
        use_bf16=False,
    )

    assert metrics["accuracy"] == 1.0
    assert len(proc.seen_images) == 1
    assert "pixel_values" in model.last_generate_kwargs
    assert "image_grid_thw" in model.last_generate_kwargs
    assert torch.equal(model.last_generate_kwargs["pixel_values"], expected_pv)
    assert torch.equal(model.last_generate_kwargs["image_grid_thw"], expected_grid)


def test_inference_parse_args_parses_vision_mode_and_seed() -> None:
    from med_vlm.evaluation.inference import parse_args

    default_args = parse_args(
        [
            "--checkpoint",
            "dummy.pt",
            "--test-data",
            "test.json",
        ]
    )
    assert default_args.vision_mode == "vit_cnn"
    assert default_args.seed == 42

    custom_args = parse_args(
        [
            "--checkpoint",
            "dummy.pt",
            "--test-data",
            "test.json",
            "--vision-mode",
            "cnn_only",
            "--seed",
            "123",
        ]
    )
    assert custom_args.vision_mode == "cnn_only"
    assert custom_args.seed == 123




