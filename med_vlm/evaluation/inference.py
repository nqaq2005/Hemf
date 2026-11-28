"""Run batched inference & trustworthy evaluation on a trained HEMFMedLLM checkpoint.

Outputs:
  - <output_dir>/predictions.csv   (tabular per-sample predictions + uncertainty)
  - <output_dir>/predictions.json  (structured per-sample records compatible with med_vlm.evaluation)
  - <output_dir>/metrics.json      (Accuracy, Macro-F1, Checkup-level F1, ECE, AUROC, AURC)

Example (Colab A100):
  python -m med_vlm.evaluation.inference \
    --checkpoint /content/drive/MyDrive/Med-VLM-outputs/a100_40gb_colab/pure_llm/stage2_dental/checkpoint_step_100.pt \
    --test-data data/splits/test.json \
    --data-root data \
    --label-vocab data/splits/label_vocab.json \
    --task dental_6class \
    --output-dir /content/drive/MyDrive/Med-VLM-outputs/eval_pure_llm_step100
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from med_vlm.constants import MODALITY_RGB, MODALITY_XRAY
from med_vlm.data.unified_dataset import (
    MultiImageCollator,
    UnifiedMedicalDataset,
    build_vision_transforms,
)
from med_vlm.evaluation.evaluator import evaluate_predictions
from med_vlm.models.hemf_llm import HEMFConfig, HEMFMedLLM
from med_vlm.training.checkpointing import load_trainable_checkpoint


def parse_diagnosis_prediction(
    raw_text: str,
    candidate_labels: Optional[Sequence[str]] = None,
    fallback_label: Optional[str] = None,
) -> str:
    """Extract primary normalized disease name from generated text (e.g., 'Diagnosis: Gingivitis; ...').

    When ``candidate_labels`` is provided and no candidate matches, returns
    ``fallback_label`` if specified (e.g., ``"Other"``), otherwise returns the
    first cleaned text segment.
    """
    text = (raw_text or "").strip()
    if not text:
        return fallback_label if fallback_label is not None else ""
    first_line = text.splitlines()[0].strip()
    cleaned = re.sub(r"^(?:diagnosis|诊断)\s*[:：]\s*", "", first_line, flags=re.IGNORECASE).strip()
    cleaned = cleaned.strip(" .;,。；，")

    # Split multi-label outputs (e.g. "Gingivitis; Dental Caries") preserving prediction order
    segments = [seg.strip(" .;,。；，") for seg in re.split(r"[;,；，]", cleaned) if seg.strip(" .;,。；，")]

    if candidate_labels:
        lower_map = {lbl.lower(): lbl for lbl in candidate_labels}
        # 1. Exact match on full cleaned string or earliest segment in order
        if cleaned.lower() in lower_map:
            return lower_map[cleaned.lower()]
        for seg in segments:
            if seg.lower() in lower_map:
                return lower_map[seg.lower()]

        # 2. Substring fallback: prefer EARLIEST mention in text (tie-break by longest label)
        text_lower = text.lower()
        matches: list[tuple[int, int, str]] = []
        for lbl in candidate_labels:
            pos = text_lower.find(lbl.lower())
            if pos != -1:
                matches.append((pos, -len(lbl), lbl))
        if matches:
            matches.sort()
            return matches[0][2]

        if fallback_label is not None:
            return fallback_label

    return segments[0] if segments else cleaned


def parse_multilabel_diagnosis_prediction(
    raw_text: str,
    candidate_labels: Sequence[str],
) -> list[str]:
    """Extract all normalized disease names from multi-label generated text, preserving order without duplicates."""
    text = (raw_text or "").strip()
    if not text or not candidate_labels:
        return []

    first_line = text.splitlines()[0].strip()
    cleaned = re.sub(r"^(?:diagnosis|诊断)\s*[:：]\s*", "", first_line, flags=re.IGNORECASE).strip()
    cleaned = cleaned.strip(" .;,。；，")

    lower_map = {lbl.lower(): lbl for lbl in candidate_labels}
    if cleaned.lower() in lower_map:
        return [lower_map[cleaned.lower()]]

    segments = [
        seg.strip(" .;,。；，")
        for seg in re.split(r"[;,；，]", cleaned)
        if seg.strip(" .;,。；，")
    ]

    found: list[str] = []
    seen: set[str] = set()
    for seg in segments:
        canon = lower_map.get(seg.lower())
        if canon is not None and canon not in seen:
            found.append(canon)
            seen.add(canon)
    if found:
        return found

    # Substring fallback when no exact segment matched (earliest mention first, tie-break by longest label)
    text_lower = text.lower()
    matches: list[tuple[int, int, str]] = []
    for lbl in candidate_labels:
        pos = text_lower.find(lbl.lower())
        if pos != -1:
            matches.append((pos, -len(lbl), lbl))
    matches.sort()
    for _, _, lbl in matches:
        if lbl not in seen:
            found.append(lbl)
            seen.add(lbl)
    return found


def _load_candidate_labels(label_vocab_path: str | Path, task: str) -> list[str]:
    with Path(label_vocab_path).open("r", encoding="utf-8") as f:
        vocab = json.load(f)
    if task == "dental_6class" and isinstance(vocab, dict) and "six_class_labels" in vocab:
        return list(vocab["six_class_labels"])
    if isinstance(vocab, dict) and "labels" in vocab:
        return list(vocab["labels"])
    if isinstance(vocab, list):
        return [str(x) for x in vocab]
    return list(vocab.keys())


def _load_label_counts(
    label_vocab_path: str | Path,
    candidate_labels: Sequence[str],
) -> Optional[list[int]]:
    """Extract label counts aligned with ``candidate_labels`` from vocab['frequencies'] when present."""
    with Path(label_vocab_path).open("r", encoding="utf-8") as f:
        vocab = json.load(f)
    if isinstance(vocab, dict) and isinstance(vocab.get("frequencies"), dict):
        freqs = vocab["frequencies"]
        return [int(freqs.get(lbl, 0)) for lbl in candidate_labels]
    return None


def _per_sample_scalar(t: Optional[torch.Tensor], batch_size: int, default: float = 0.0) -> list[float]:
    if t is None:
        return [default] * batch_size
    arr = t.detach().float()
    if arr.ndim > 1:
        arr = arr.reshape(batch_size, -1).mean(dim=-1)
    return [float(x) for x in arr.cpu().tolist()]


@torch.no_grad()
def run_inference_and_evaluate(
    model: HEMFMedLLM,
    dataloader: DataLoader,
    candidate_labels: Sequence[str],
    task: str = "dental_6class",
    max_new_tokens: int = 32,
    output_dir: str | Path = "outputs/eval",
    use_bf16: bool = True,
    label_counts: Optional[Sequence[int]] = None,
    head_thresh: int = 200,
    tail_thresh: int = 20,
) -> dict[str, Any]:
    """Run inference over dataloader, save predictions.csv, predictions.json, and metrics.json."""
    from med_vlm.data.prompting import format_chat_prompt, prepare_native_vlm_inputs

    model.eval()
    device = next(model.parameters()).device
    tokenizer = model.tokenizer
    if tokenizer is not None:
        tokenizer.padding_side = "left"
        if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
    processor = getattr(model, "processor", None)
    if processor is not None and getattr(processor, "tokenizer", None) is not None:
        processor.tokenizer.padding_side = "left"

    amp_enabled = use_bf16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32

    try:
        from tqdm.auto import tqdm

        iterator = tqdm(dataloader, desc=f"Infer ({task})", unit="batch", dynamic_ncols=True)
    except Exception:  # pragma: no cover
        iterator = dataloader

    records: list[dict[str, Any]] = []
    eval_records: list[dict[str, Any]] = []
    label_to_idx = {lbl: idx for idx, lbl in enumerate(candidate_labels)}
    rgb_vit_sum, rgb_cnn_sum, rgb_count = 0.0, 0.0, 0
    xray_vit_sum, xray_cnn_sum, xray_count = 0.0, 0.0, 0

    for batch in iterator:
        questions: list[str] = batch["questions"]
        answers: list[str] = batch["answers"]
        ids: list[str] = batch["ids"]
        checkup_ids: list[str] = batch["checkup_ids"]
        aux_labels = batch.get("aux_labels")
        bs = len(questions)
        answer_types = batch.get("answer_types", [""] * bs)
        if answer_types is None:
            answer_types = [""] * bs

        gen_kwargs: dict[str, Any] = {}
        if (
            getattr(model, "backbone_mode", None) == "native_vlm"
            and processor is not None
            and "pil_images" in batch
        ):
            prep = prepare_native_vlm_inputs(batch, processor, training=False)
            input_ids = prep["input_ids"].to(device)
            attention_mask = prep["attention_mask"].to(device)
            if prep.get("pixel_values") is not None:
                gen_kwargs["pixel_values"] = prep["pixel_values"].to(device, non_blocking=True)
            if prep.get("image_grid_thw") is not None:
                gen_kwargs["image_grid_thw"] = prep["image_grid_thw"].to(device, non_blocking=True)
            gen_kwargs["do_sample"] = False
            pad_tok_id = getattr(tokenizer, "pad_token_id", None)
            if pad_tok_id is None and getattr(processor, "tokenizer", None) is not None:
                pad_tok_id = getattr(processor.tokenizer, "pad_token_id", None)
            if pad_tok_id is not None:
                gen_kwargs["pad_token_id"] = pad_tok_id
        elif tokenizer is not None:
            prompts = [format_chat_prompt(q, tokenizer=tokenizer) for q in questions]
            enc = tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            gen_kwargs["do_sample"] = False
            if getattr(tokenizer, "pad_token_id", None) is not None:
                gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
        else:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

        vit_pixels = batch["vit_pixels"].to(device, non_blocking=True)
        cnn_pixels = batch["cnn_pixels"].to(device, non_blocking=True)
        modality_ids = batch["modality_ids"].to(device, non_blocking=True)
        image_mask = batch["image_mask"].to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            gen_out = model.generate(
                vit_pixels=vit_pixels,
                cnn_pixels=cnn_pixels,
                modality_ids=modality_ids,
                image_mask=image_mask,
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                task_type="multilabel" if task.startswith("dental") else "dirichlet",
                **gen_kwargs,
            )

        texts: list[str] = gen_out["texts"]
        u_pat_tensor = gen_out.get("u_patient_scalar")
        if u_pat_tensor is None:
            u_pat_tensor = gen_out["u_patient"]
        u_pat_list = _per_sample_scalar(u_pat_tensor, bs, default=0.5)
        u_rgb_list = _per_sample_scalar(gen_out["u_rgb"], bs, default=1.0)
        u_xray_list = _per_sample_scalar(gen_out["u_xray"], bs, default=1.0)
        conflict_list = _per_sample_scalar(gen_out["conflict"], bs, default=0.0)

        img_counts = image_mask.sum(dim=1).cpu().tolist()
        has_xrays = ((modality_ids == MODALITY_XRAY) & image_mask).any(dim=1).cpu().tolist()

        # Accumulate ViT vs CNN SVA encoder weights per modality (RGB vs X-ray) for interpretability
        enc_w = gen_out.get("encoder_weights")
        if enc_w is not None and enc_w.ndim == 4 and enc_w.shape[-1] == 2:
            ew_mean = enc_w.detach().float().mean(dim=2).cpu()  # [B, N, 2] -> (vit, cnn)
            mod_cpu = modality_ids.detach().cpu()
            mask_cpu = image_mask.detach().cpu()
            rgb_m = mask_cpu & (mod_cpu == MODALITY_RGB)
            xray_m = mask_cpu & (mod_cpu == MODALITY_XRAY)
            if rgb_m.any():
                rgb_vals = ew_mean[rgb_m]
                rgb_vit_sum += float(rgb_vals[:, 0].sum().item())
                rgb_cnn_sum += float(rgb_vals[:, 1].sum().item())
                rgb_count += int(rgb_vals.shape[0])
            if xray_m.any():
                xray_vals = ew_mean[xray_m]
                xray_vit_sum += float(xray_vals[:, 0].sum().item())
                xray_cnn_sum += float(xray_vals[:, 1].sum().item())
                xray_count += int(xray_vals.shape[0])

        for i in range(bs):
            pred_raw = texts[i].strip()
            u_p = u_pat_list[i]
            c_val = max(0.0, min(1.0, conflict_list[i]))
            conf = max(0.0, min(1.0, (1.0 - u_p) * (1.0 - c_val)))
            total_unc = max(0.0, min(1.0, 1.0 - conf))

            if task == "dental_121class":
                if (
                    isinstance(aux_labels, torch.Tensor)
                    and aux_labels.ndim == 2
                    and aux_labels.shape[1] == len(candidate_labels)
                ):
                    y_true_bin = [int(v > 0.5) for v in aux_labels[i].detach().cpu().tolist()]
                    gt_labels = [candidate_labels[j] for j, flag in enumerate(y_true_bin) if flag]
                else:
                    gt_labels = parse_multilabel_diagnosis_prediction(answers[i], candidate_labels)
                    y_true_bin = [0] * len(candidate_labels)
                    for lbl in gt_labels:
                        y_true_bin[label_to_idx[lbl]] = 1

                pred_labels = parse_multilabel_diagnosis_prediction(pred_raw, candidate_labels)
                y_pred_bin = [0] * len(candidate_labels)
                for lbl in pred_labels:
                    y_pred_bin[label_to_idx[lbl]] = 1

                gt_parsed = "; ".join(gt_labels)
                pred_parsed = "; ".join(pred_labels)
                is_correct = int(y_true_bin == y_pred_bin)

                row = {
                    "id": ids[i],
                    "checkup_id": checkup_ids[i],
                    "num_images": int(img_counts[i]),
                    "has_xray": bool(has_xrays[i]),
                    "ground_truth_raw": answers[i],
                    "ground_truth": gt_parsed,
                    "prediction_raw": pred_raw,
                    "prediction": pred_parsed,
                    "correct": is_correct,
                    "uncertainty": round(total_unc, 6),
                    "u_epistemic": round(u_p, 6),
                    "confidence": round(conf, 6),
                    "u_rgb": round(u_rgb_list[i], 6),
                    "u_xray": round(u_xray_list[i], 6),
                    "conflict": round(c_val, 6),
                }
                records.append(row)
                eval_records.append(
                    {
                        "id": ids[i],
                        "y_true_bin": y_true_bin,
                        "y_pred_bin": y_pred_bin,
                        "uncertainty": total_unc,
                        "confidence": conf,
                        "conflict": c_val,
                    }
                )
            elif task == "slake_vqa":
                gt_text = answers[i].strip()
                pred_text = pred_raw
                raw_ans_type = (
                    str(answer_types[i]).strip().upper()
                    if i < len(answer_types) and answer_types[i] is not None
                    else ""
                )
                ans_type = raw_ans_type if raw_ans_type in ("CLOSED", "OPEN") else "OPEN"
                is_correct = int(pred_text.lower() == gt_text.lower()) if gt_text else 0

                row = {
                    "id": ids[i],
                    "checkup_id": checkup_ids[i],
                    "num_images": int(img_counts[i]),
                    "has_xray": bool(has_xrays[i]),
                    "answer_type": ans_type,
                    "ground_truth_raw": answers[i],
                    "ground_truth": gt_text,
                    "prediction_raw": pred_raw,
                    "prediction": pred_text,
                    "correct": is_correct,
                    "uncertainty": round(total_unc, 6),
                    "u_epistemic": round(u_p, 6),
                    "confidence": round(conf, 6),
                    "u_rgb": round(u_rgb_list[i], 6),
                    "u_xray": round(u_xray_list[i], 6),
                    "conflict": round(c_val, 6),
                }
                records.append(row)
                eval_records.append(
                    {
                        "id": ids[i],
                        "pred": pred_text,
                        "ref": gt_text,
                        "answer_type": ans_type,
                        "uncertainty": total_unc,
                        "confidence": conf,
                        "conflict": c_val,
                    }
                )
            else:
                pred_fallback = "Other" if (task == "dental_6class" and candidate_labels) else None
                gt_parsed = parse_diagnosis_prediction(answers[i], candidate_labels)
                pred_parsed = parse_diagnosis_prediction(
                    pred_raw, candidate_labels, fallback_label=pred_fallback
                )
                is_correct = int(pred_parsed.lower() == gt_parsed.lower()) if gt_parsed else 0

                row = {
                    "id": ids[i],
                    "checkup_id": checkup_ids[i],
                    "num_images": int(img_counts[i]),
                    "has_xray": bool(has_xrays[i]),
                    "ground_truth_raw": answers[i],
                    "ground_truth": gt_parsed,
                    "prediction_raw": pred_raw,
                    "prediction": pred_parsed,
                    "correct": is_correct,
                    "uncertainty": round(total_unc, 6),
                    "u_epistemic": round(u_p, 6),
                    "confidence": round(conf, 6),
                    "u_rgb": round(u_rgb_list[i], 6),
                    "u_xray": round(u_xray_list[i], 6),
                    "conflict": round(c_val, 6),
                }
                records.append(row)

                if task == "dental_6class":
                    eval_records.append(
                        {
                            "id": ids[i],
                            "checkup_id": checkup_ids[i],
                            "y_true": gt_parsed,
                            "y_pred": pred_parsed,
                            "uncertainty": total_unc,
                            "confidence": conf,
                            "conflict": c_val,
                        }
                    )
                else:
                    eval_records.append(row)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save predictions.json
    pred_json_path = out_dir / "predictions.json"
    pred_json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2. Save predictions.csv (2 columns keeping raw content, e.g. 'Diagnosis: ...')
    pred_csv_path = out_dir / "predictions.csv"
    with pred_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["prediction", "ground_truth"])
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "prediction": r["prediction_raw"],
                    "ground_truth": r["ground_truth_raw"],
                }
            )

    # 3. Compute & save metrics.json
    metrics: dict[str, Any]
    if task == "dental_6class" and eval_records:
        metrics = evaluate_predictions(eval_records, task=task, class_names=candidate_labels)
    elif task == "dental_121class" and eval_records:
        metrics = evaluate_predictions(
            eval_records,
            task="dental_121class",
            label_counts=label_counts,
            head_thresh=head_thresh,
            tail_thresh=tail_thresh,
        )
    elif task == "slake_vqa" and eval_records:
        metrics = evaluate_predictions(eval_records, task="slake_vqa")
    else:
        acc = sum(r["correct"] for r in records) / max(1, len(records))
        metrics = {"num_samples": len(records), "exact_match_accuracy": acc}

    metrics["num_samples"] = len(records)
    if rgb_count > 0 or xray_count > 0:
        metrics["encoder_interpretability"] = {
            "rgb": {
                "num_views": rgb_count,
                "vit_weight": round(rgb_vit_sum / rgb_count, 4) if rgb_count > 0 else None,
                "cnn_weight": round(rgb_cnn_sum / rgb_count, 4) if rgb_count > 0 else None,
            },
            "xray": {
                "num_views": xray_count,
                "vit_weight": round(xray_vit_sum / xray_count, 4) if xray_count > 0 else None,
                "cnn_weight": round(xray_cnn_sum / xray_count, 4) if xray_count > 0 else None,
            },
        }
    metrics["predictions_csv"] = str(pred_csv_path)
    metrics["predictions_json"] = str(pred_json_path)

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metrics


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference & trustworthy evaluation on a HEMF checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to Stage 2 (or Stage 1) .pt checkpoint.")
    parser.add_argument("--backbone-mode", default="pure_llm", choices=["pure_llm", "vlm_decoder_only", "native_vlm"])
    parser.add_argument("--llm-model-name", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--vlm-model-name", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--vit-model-name", default="google/siglip2-so400m-patch14-384")
    parser.add_argument("--cnn-model-name", default="convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384")
    parser.add_argument("--vision-mode", default="vit_cnn", choices=["vit_cnn", "vit_only", "cnn_only"])
    parser.add_argument("--grid-size", type=int, default=None, help="SVA spatial grid_size (auto-inferred from checkpoint if omitted, else 8).")
    parser.add_argument("--token-budget", type=int, default=128)
    parser.add_argument("--stage", type=int, default=2, choices=[1, 2])
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--no-lora", action="store_true")
    parser.add_argument("--test-data", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--label-vocab", type=str, default="data/splits/label_vocab.json")
    parser.add_argument("--task", type=str, default="dental_6class", choices=["dental_6class", "dental_121class", "slake_vqa"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on test samples for quick check.")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--rgb-drop-prob", type=float, default=0.0, help="Missing-RGB drop rate in [0.0, 1.0].")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--output-dir", type=str, default="outputs/eval_run")
    return parser.parse_args(argv)


def _infer_arch_from_checkpoint(
    ckpt_path: str | Path,
    default_grid_size: int = 8,
    default_num_classes: int = 121,
    default_num_concepts: int = 64,
) -> tuple[int, int, int]:
    """Infer ``(grid_size, num_classes, num_concepts)`` directly from checkpoint weights."""
    grid_size = int(default_grid_size)
    num_classes = int(default_num_classes)
    num_concepts = int(default_num_concepts)
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = raw.get("trainable_state_dict", raw) if isinstance(raw, dict) else {}
        if isinstance(sd, dict):
            for key in ("vision_encoder.sva.latent_queries", "hemf_bridge.spatial_pos_embed"):
                t = sd.get(key)
                if isinstance(t, torch.Tensor) and t.ndim >= 3:
                    num_p = int(t.shape[1] if t.ndim == 3 else t.shape[2])
                    side = int(math.isqrt(num_p))
                    if side * side == num_p and side > 0:
                        grid_size = side
                        break
            beta_w = sd.get("hemf_bridge.global_beta_head.3.weight")
            if isinstance(beta_w, torch.Tensor) and beta_w.ndim == 2 and beta_w.shape[0] % 2 == 0 and beta_w.shape[0] > 0:
                num_classes = int(beta_w.shape[0] // 2)
            dir_w = sd.get("hemf_bridge.global_dir_head.3.weight")
            if isinstance(dir_w, torch.Tensor) and dir_w.ndim == 2 and dir_w.shape[0] > 0:
                num_concepts = int(dir_w.shape[0])
    except Exception:
        pass
    return grid_size, num_classes, num_concepts


def _infer_grid_size_from_checkpoint(ckpt_path: str | Path, default: int = 8) -> int:
    grid_size, _, _ = _infer_arch_from_checkpoint(ckpt_path, default_grid_size=default)
    return grid_size


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = parse_args(argv)
    use_bf16 = not args.no_bf16
    from med_vlm.training.trainer import resolve_vocab_head_dims

    vocab_task_type = "dirichlet" if args.task == "slake_vqa" else "multilabel"
    fallback_num_classes, fallback_num_concepts = resolve_vocab_head_dims(
        label_vocab=args.label_vocab if Path(args.label_vocab).exists() else None,
        task_type=vocab_task_type,
    )
    inferred_grid, eff_num_classes, eff_num_concepts = _infer_arch_from_checkpoint(
        args.checkpoint,
        default_grid_size=8,
        default_num_classes=fallback_num_classes,
        default_num_concepts=fallback_num_concepts,
    )
    eff_grid_size = int(args.grid_size) if args.grid_size is not None else inferred_grid

    hemf_cfg = HEMFConfig(
        backbone_mode=args.backbone_mode,
        llm_model_name=args.llm_model_name,
        vlm_model_name=args.vlm_model_name,
        vit_name=args.vit_model_name,
        cnn_name=args.cnn_model_name,
        vision_mode=args.vision_mode,
        num_classes=eff_num_classes,
        num_concepts=eff_num_concepts,
        grid_size=eff_grid_size,
        token_budget=args.token_budget,
        torch_dtype="bfloat16" if use_bf16 else None,
    )
    model = HEMFMedLLM(hemf_cfg)
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.configure_training_stage(stage=args.stage, use_lora=not args.no_lora, lora_r=args.lora_r)

    _missing, unexpected = load_trainable_checkpoint(model, args.checkpoint)
    print(
        f"Loaded checkpoint: {args.checkpoint} "
        f"(grid_size={eff_grid_size}, num_classes={eff_num_classes}, "
        f"num_concepts={eff_num_concepts}, unexpected_keys={len(unexpected)})"
    )

    vit_transform, cnn_transform = build_vision_transforms(image_size=384)

    with Path(args.test_data).open("r", encoding="utf-8") as f:
        raw_records = json.load(f)
    if args.max_samples is not None:
        raw_records = raw_records[: args.max_samples]

    dataset = UnifiedMedicalDataset(
        records_or_path=raw_records,
        data_root=args.data_root,
        label_vocab=args.label_vocab,
        vit_transform=vit_transform,
        cnn_transform=cnn_transform,
        text_dropout_prob=0.0,
        rgb_drop_prob=args.rgb_drop_prob,
        seed=args.seed,
        return_pil_images=(args.backbone_mode == "native_vlm"),
        deterministic_per_index=True,
    )
    eff_workers = args.num_workers if torch.cuda.is_available() else 0
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=eff_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=MultiImageCollator(),
    )

    candidate_labels = _load_candidate_labels(args.label_vocab, args.task)
    label_counts = (
        _load_label_counts(args.label_vocab, candidate_labels)
        if args.task == "dental_121class"
        else None
    )
    metrics = run_inference_and_evaluate(
        model=model,
        dataloader=dataloader,
        candidate_labels=candidate_labels,
        task=args.task,
        max_new_tokens=args.max_new_tokens,
        output_dir=args.output_dir,
        use_bf16=use_bf16,
        label_counts=label_counts,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


if __name__ == "__main__":
    main()
