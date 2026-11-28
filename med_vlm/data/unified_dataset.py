"""Unified multi-image medical VLM dataset and variable-length batch collator."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from med_vlm.constants import MODALITY_OTHER, MODALITY_RGB, MODALITY_XRAY

__all__ = [
    "MODALITY_RGB",
    "MODALITY_XRAY",
    "MODALITY_OTHER",
    "LetterboxSquareResize",
    "build_vision_transforms",
    "strip_rgb_prompt_block",
    "UnifiedMedicalDataset",
    "MultiImageCollator",
]

_RGB_BLOCK_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:Images|Photographs|图片|照片)[ \t]*[:：][ \t]*(?:\n[ \t]*(?:image|photo|photograph|图片|照片)-\d+[ \t]*[:：][ \t]*<image>[ \t]*)*",
    flags=re.IGNORECASE,
)
_RGB_LINE_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:image|photo|photograph|图片|照片)-\d+[ \t]*[:：][ \t]*<image>[ \t]*",
    flags=re.IGNORECASE,
)


def strip_rgb_prompt_block(question: str) -> str:
    """Remove Images / 图片 blocks and image-<n>: <image> lines when RGB images are dropped."""
    if not question:
        return question
    cleaned = _RGB_BLOCK_RE.sub("\n", question)
    cleaned = _RGB_LINE_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


class LetterboxSquareResize:
    """Aspect-ratio-preserving resize along longest side + centered neutral gray padding."""

    def __init__(
        self,
        size: int = 384,
        fill: tuple[int, int, int] = (127, 127, 127),
    ) -> None:
        if size < 1:
            raise ValueError(f"size must be >= 1, got {size}")
        self.size = int(size)
        self.fill = (int(fill[0]), int(fill[1]), int(fill[2]))

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == self.size and h == self.size:
            return img
        scale = self.size / float(max(1, max(w, h)))
        new_w = max(1, min(self.size, int(round(w * scale))))
        new_h = max(1, min(self.size, int(round(h * scale))))
        resized = img.resize((new_w, new_h), resample=Image.Resampling.BICUBIC)
        if new_w == self.size and new_h == self.size:
            return resized
        canvas = Image.new("RGB", (self.size, self.size), color=self.fill)
        pad_left = (self.size - new_w) // 2
        pad_top = (self.size - new_h) // 2
        canvas.paste(resized, (pad_left, pad_top))
        return canvas


def build_vision_transforms(
    image_size: int = 384,
    fill: tuple[int, int, int] = (127, 127, 127),
) -> tuple[Callable[[Image.Image], torch.Tensor], Callable[[Image.Image], torch.Tensor]]:
    """Build aspect-ratio-preserving (vit_transform, cnn_transform) pipelines."""
    letterbox = LetterboxSquareResize(size=image_size, fill=fill)
    vit_transform = transforms.Compose(
        [
            letterbox,
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )
    cnn_transform = transforms.Compose(
        [
            letterbox,
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return vit_transform, cnn_transform


def _default_image_transform(image_size: int = 224) -> Callable[[Image.Image], torch.Tensor]:
    return transforms.Compose(
        [
            LetterboxSquareResize(size=image_size),
            transforms.ToTensor(),
        ]
    )


def _resolve_label_to_id(label_vocab: list[str] | dict[str, Any] | str | Path) -> dict[str, int]:
    if isinstance(label_vocab, (str, Path)):
        with Path(label_vocab).open("r", encoding="utf-8") as f:
            label_vocab = json.load(f)

    if isinstance(label_vocab, dict):
        if "label_to_id" in label_vocab:
            return {str(k): int(v) for k, v in label_vocab["label_to_id"].items()}
        if "labels" in label_vocab:
            return {str(lbl): idx for idx, lbl in enumerate(label_vocab["labels"])}
        return {str(k): int(v) for k, v in label_vocab.items()}

    return {str(lbl): idx for idx, lbl in enumerate(label_vocab)}


class UnifiedMedicalDataset(Dataset):
    """Dataset returning dual-branch (ViT + CNN) multi-image tensors, modality IDs, and multi-hot labels."""

    def __init__(
        self,
        records_or_path: list[dict[str, Any]] | str | Path,
        data_root: str | Path,
        label_vocab: list[str] | dict[str, Any] | str | Path,
        vit_transform: Callable[[Image.Image], torch.Tensor] | None = None,
        cnn_transform: Callable[[Image.Image], torch.Tensor] | None = None,
        text_dropout_prob: float = 0.0,
        rgb_drop_prob: float = 0.0,
        seed: int = 42,
        return_pil_images: bool = False,
        deterministic_per_index: bool = False,
    ) -> None:
        if isinstance(records_or_path, (str, Path)):
            with Path(records_or_path).open("r", encoding="utf-8") as f:
                self.records: list[dict[str, Any]] = json.load(f)
        else:
            self.records = list(records_or_path)

        self.data_root = Path(data_root)
        self.label_to_id = _resolve_label_to_id(label_vocab)
        self.num_classes = len(self.label_to_id)
        self.vit_transform = vit_transform or _default_image_transform(224)
        self.cnn_transform = cnn_transform or _default_image_transform(224)
        self.text_dropout_prob = float(text_dropout_prob)
        self.rgb_drop_prob = float(rgb_drop_prob)
        self.seed = int(seed)
        self.return_pil_images = bool(return_pil_images)
        self.deterministic_per_index = bool(deterministic_per_index)
        self._rng = random.Random(self.seed)
        self._worker_id: int | None = None

    def __len__(self) -> int:
        return len(self.records)

    def _get_rng(self, idx: int) -> random.Random:
        if self.deterministic_per_index:
            return random.Random(self.seed + idx * 1000003)
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None and self._worker_id != worker_info.id:
            self._worker_id = worker_info.id
            self._rng = random.Random(self.seed + worker_info.id * 1000003)
        return self._rng

    def _select_images_and_modalities(
        self,
        images: list[str],
        modalities: list[int],
        rng: random.Random | None = None,
    ) -> tuple[list[str], list[int], bool]:
        active_rng = rng if rng is not None else self._rng
        if self.rgb_drop_prob > 0.0 and active_rng.random() < self.rgb_drop_prob:
            non_rgb = [
                (img, mod)
                for img, mod in zip(images, modalities)
                if mod != MODALITY_RGB
            ]
            # Never leave a sample with 0 images if it only had RGB photographs
            if non_rgb:
                kept_imgs, kept_mods = zip(*non_rgb)
                dropped_rgb = len(kept_imgs) < len(images)
                return list(kept_imgs), list(kept_mods), dropped_rgb
        return images, modalities, False

    def _build_question(
        self,
        question: str,
        patient_info: str,
        rng: random.Random | None = None,
    ) -> str:
        if not patient_info:
            return question
        active_rng = rng if rng is not None else self._rng
        if self.text_dropout_prob > 0.0 and active_rng.random() < self.text_dropout_prob:
            return question
        return f"{question}\n\n{patient_info}" if question else patient_info

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        images = list(rec.get("images", []))
        modalities = list(rec.get("modalities", []))
        if len(modalities) != len(images):
            modalities = [MODALITY_OTHER] * len(images)

        rng = self._get_rng(idx)
        images, modalities, dropped_rgb = self._select_images_and_modalities(
            images, modalities, rng=rng
        )
        if not images:
            raise ValueError(f"Record {rec.get('id', idx)} has no images.")

        vit_list: list[torch.Tensor] = []
        cnn_list: list[torch.Tensor] = []
        pil_list: list[Image.Image] = []
        for rel_path in images:
            full_path = self.data_root / rel_path
            with Image.open(full_path) as img:
                rgb_img = img.convert("RGB")
                vit_list.append(self.vit_transform(rgb_img))
                cnn_list.append(self.cnn_transform(rgb_img))
                if self.return_pil_images:
                    pil_list.append(rgb_img.copy())

        vit_pixels = torch.stack(vit_list, dim=0)
        cnn_pixels = torch.stack(cnn_list, dim=0)
        modality_ids = torch.tensor(modalities, dtype=torch.long)

        aux_labels = torch.zeros(self.num_classes, dtype=torch.float32)
        for lbl in rec.get("target_labels", []):
            if lbl in self.label_to_id:
                aux_labels[self.label_to_id[lbl]] = 1.0

        raw_question = rec.get("question", "")
        if dropped_rgb:
            raw_question = strip_rgb_prompt_block(raw_question)
        question = self._build_question(
            raw_question,
            rec.get("patient_info", ""),
            rng=rng,
        )

        item: dict[str, Any] = {
            "vit_pixels": vit_pixels,
            "cnn_pixels": cnn_pixels,
            "modality_ids": modality_ids,
            "aux_labels": aux_labels,
            "question": question,
            "answer": rec.get("answer", ""),
            "id": str(rec.get("id", idx)),
            "checkup_id": str(rec.get("checkup_id", "")),
            "task_type": str(rec.get("task_type", "")),
            "answer_type": str(rec.get("answer_type", "")),
            "target_labels": list(rec.get("target_labels", [])),
        }
        if self.return_pil_images:
            item["pil_images"] = pil_list
        return item


class MultiImageCollator:
    """Collate variable-length multi-image samples (1..max_images) into padded batch tensors."""

    def __init__(self, max_images: int = 14, pad_modality_id: int = -1) -> None:
        self.max_images = int(max_images)
        self.pad_modality_id = int(pad_modality_id)

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        if not batch:
            raise ValueError("Cannot collate an empty batch.")

        bsz = len(batch)
        lengths = [min(item["vit_pixels"].shape[0], self.max_images) for item in batch]
        n_max = max(lengths)

        _, c_v, h_v, w_v = batch[0]["vit_pixels"].shape
        _, c_c, h_c, w_c = batch[0]["cnn_pixels"].shape
        vit_dtype = batch[0]["vit_pixels"].dtype
        cnn_dtype = batch[0]["cnn_pixels"].dtype

        vit_pixels = torch.zeros((bsz, n_max, c_v, h_v, w_v), dtype=vit_dtype)
        cnn_pixels = torch.zeros((bsz, n_max, c_c, h_c, w_c), dtype=cnn_dtype)
        modality_ids = torch.full((bsz, n_max), self.pad_modality_id, dtype=torch.long)
        image_mask = torch.zeros((bsz, n_max), dtype=torch.bool)

        for i, item in enumerate(batch):
            n = lengths[i]
            vit_pixels[i, :n] = item["vit_pixels"][:n]
            cnn_pixels[i, :n] = item["cnn_pixels"][:n]
            modality_ids[i, :n] = item["modality_ids"][:n]
            image_mask[i, :n] = True

        aux_labels = torch.stack([item["aux_labels"] for item in batch], dim=0)

        out: dict[str, Any] = {
            "vit_pixels": vit_pixels,
            "cnn_pixels": cnn_pixels,
            "modality_ids": modality_ids,
            "image_mask": image_mask,
            "aux_labels": aux_labels,
            "questions": [item["question"] for item in batch],
            "answers": [item["answer"] for item in batch],
            "ids": [item["id"] for item in batch],
            "checkup_ids": [item["checkup_id"] for item in batch],
            "task_types": [item["task_type"] for item in batch],
            "answer_types": [item.get("answer_type", "") for item in batch],
            "target_labels": [item.get("target_labels", []) for item in batch],
        }
        if any("pil_images" in item for item in batch):
            out["pil_images"] = [
                list(item.get("pil_images", []))[: lengths[i]]
                for i, item in enumerate(batch)
            ]
        return out
