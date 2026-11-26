"""SFT text tokenization, chat template formatting, and native VLM input preparation utilities."""

from __future__ import annotations

from typing import Any, Optional

import torch

__all__ = [
    "format_chat_prompt",
    "prepare_text_tensors",
    "prepare_native_vlm_inputs",
    "_prepare_text_tensors",
]


def _has_chat_template(tokenizer: Any) -> bool:
    return (
        tokenizer is not None
        and hasattr(tokenizer, "apply_chat_template")
        and bool(getattr(tokenizer, "chat_template", None))
    )


def format_chat_prompt(
    question: str,
    tokenizer: Any = None,
    system_prompt: Optional[str] = None,
) -> str:
    """Format a user question with the tokenizer's chat template when available, else raw text."""
    if _has_chat_template(tokenizer):
        messages = (
            [{"role": "system", "content": system_prompt}] if system_prompt else []
        ) + [{"role": "user", "content": question}]
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return f"{question}\n"


def prepare_text_tensors(
    batch: dict[str, Any],
    tokenizer: Any,
    max_length: int = 512,
    system_prompt: Optional[str] = None,
) -> dict[str, Any]:
    """Tokenize questions/answers with proper SFT prompt masking (-100 on prompt & pad, EOS on answer)."""
    if "input_ids" in batch:
        return batch
    if tokenizer is None:
        raise ValueError("Batch is missing input_ids and model has no tokenizer to tokenize questions/answers.")

    questions = batch.get("questions", [])
    answers = batch.get("answers", [""] * len(questions))

    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0

    uses_chat_template = _has_chat_template(tokenizer)

    seq_input_ids: list[list[int]] = []
    seq_labels: list[list[int]] = []

    for q, a in zip(questions, answers):
        prompt_text = format_chat_prompt(q, tokenizer=tokenizer, system_prompt=system_prompt)
        answer_text = str(a).strip()

        prompt_ids = tokenizer(prompt_text, add_special_tokens=not uses_chat_template)["input_ids"]
        answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
        if eos_id is not None and (not answer_ids or answer_ids[-1] != eos_id):
            answer_ids = list(answer_ids) + [int(eos_id)]

        # Preserve answer tokens by truncating prompt from the end if combined length exceeds max_length
        max_prompt_len = max(1, max_length - len(answer_ids))
        if len(prompt_ids) > max_prompt_len:
            prompt_ids = prompt_ids[:max_prompt_len]
        if len(prompt_ids) + len(answer_ids) > max_length:
            answer_ids = answer_ids[: max_length - len(prompt_ids)]

        ids = list(prompt_ids) + list(answer_ids)
        lbls = [-100] * len(prompt_ids) + list(answer_ids)
        seq_input_ids.append(ids)
        seq_labels.append(lbls)

    max_len = max((len(x) for x in seq_input_ids), default=1)
    bs = len(seq_input_ids)
    input_ids_t = torch.full((bs, max_len), int(pad_id), dtype=torch.long)
    attention_mask_t = torch.zeros((bs, max_len), dtype=torch.long)
    labels_t = torch.full((bs, max_len), -100, dtype=torch.long)

    for i, (ids, lbls) in enumerate(zip(seq_input_ids, seq_labels)):
        n = len(ids)
        input_ids_t[i, :n] = torch.tensor(ids, dtype=torch.long)
        attention_mask_t[i, :n] = 1
        labels_t[i, :n] = torch.tensor(lbls, dtype=torch.long)

    out = dict(batch)
    out["input_ids"] = input_ids_t
    out["attention_mask"] = attention_mask_t
    out["labels"] = labels_t
    return out


def prepare_native_vlm_inputs(
    batch: dict[str, Any],
    processor: Any,
    max_length: int = 512,
    training: bool = True,
    system_prompt: Optional[str] = None,
) -> dict[str, Any]:
    """Prepare multimodal processor inputs (and SFT labels when training=True) for native VLMs."""
    if processor is None:
        raise ValueError("processor is required to prepare native VLM inputs.")

    questions = batch.get("questions", [])
    answers = batch.get("answers", [""] * len(questions))
    pil_images_batch = batch.get("pil_images")
    if pil_images_batch is None:
        per_sample_images: list[list[Any]] = [[] for _ in questions]
    else:
        per_sample_images = [list(imgs) if imgs is not None else [] for imgs in pil_images_batch]

    tokenizer = getattr(processor, "tokenizer", processor)
    eos_token = getattr(tokenizer, "eos_token", None) or ""

    prompts: list[str] = []
    flat_images: list[Any] = []
    for i, q in enumerate(questions):
        q_str = str(q)
        imgs = per_sample_images[i] if i < len(per_sample_images) else []
        flat_images.extend(imgs)

        user_content: list[dict[str, Any]] = [{"type": "image"} for _ in imgs] + [
            {"type": "text", "text": q_str}
        ]
        messages = (
            [{"role": "system", "content": system_prompt}] if system_prompt else []
        ) + [{"role": "user", "content": user_content}]

        prompt_text: Optional[str] = None
        if hasattr(processor, "apply_chat_template"):
            try:
                prompt_text = str(
                    processor.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            except ValueError:
                prompt_text = None
        if prompt_text is None:
            prompt_text = f"{q_str}\n"
        prompts.append(prompt_text)

    if training:
        full_texts: list[str] = []
        ans_suffixes: list[str] = []
        for prompt_text, ans in zip(prompts, answers):
            ans_str = str(ans).strip()
            ans_suffix = (
                f"{ans_str}{eos_token}"
                if eos_token and not ans_str.endswith(eos_token)
                else ans_str
            )
            ans_suffixes.append(ans_suffix)
            full_texts.append(f"{prompt_text}{ans_suffix}")

        full_kwargs: dict[str, Any] = {
            "text": full_texts,
            "padding": True,
            "return_tensors": "pt",
        }
        if flat_images:
            full_kwargs["images"] = flat_images
            full_kwargs["truncation"] = False
        else:
            full_kwargs["truncation"] = True
            full_kwargs["max_length"] = max_length

        model_inputs = processor(**full_kwargs)

        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        for i, ans_suffix in enumerate(ans_suffixes):
            if not ans_suffix:
                ans_len = 0
            elif callable(tokenizer):
                try:
                    ans_ids = tokenizer(ans_suffix, add_special_tokens=False)["input_ids"]
                    ans_len = len(ans_ids)
                except TypeError:
                    ans_len = len(ans_suffix.split())
            else:
                ans_len = len(ans_suffix.split())

            valid_pos = torch.nonzero(attention_mask[i] == 1, as_tuple=False).squeeze(-1)
            if ans_len <= 0:
                labels[i, valid_pos] = -100
            elif ans_len < valid_pos.numel():
                labels[i, valid_pos[:-ans_len]] = -100
    else:
        infer_kwargs: dict[str, Any] = {
            "text": prompts,
            "padding": True,
            "return_tensors": "pt",
        }
        if flat_images:
            infer_kwargs["images"] = flat_images
            infer_kwargs["truncation"] = False
        else:
            infer_kwargs["truncation"] = True
            infer_kwargs["max_length"] = max_length
        model_inputs = processor(**infer_kwargs)
        labels = None

    out = dict(batch)
    out["input_ids"] = model_inputs["input_ids"]
    out["attention_mask"] = model_inputs["attention_mask"]
    if labels is not None:
        out["labels"] = labels
    for key in ("pixel_values", "image_grid_thw"):
        if key in model_inputs and model_inputs[key] is not None:
            out[key] = model_inputs[key]
    return out


_prepare_text_tensors = prepare_text_tensors
