"""Tests for Seam 5: 3-Way HEMFMedLLM, 2-Stage Trainer & Evaluation CLI."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from med_vlm.models.hemf_llm import HEMFConfig, HEMFMedLLM


class _TinyTokenizer:
    """Minimal deterministic tokenizer for fast CPU unit tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
        if skip_special_tokens:
            ids = [i for i in ids if i not in (self.pad_token_id, self.eos_token_id, self.bos_token_id)]
        return " ".join(f"tok{i}" for i in ids)

    def batch_decode(self, sequences, skip_special_tokens: bool = True) -> list[str]:
        return [self.decode(seq, skip_special_tokens=skip_special_tokens) for seq in sequences]


class _TinyMockVLM(nn.Module):
    """Tiny mock VLM mirroring Qwen2.5-VL structure (.visual + .language_model + .lm_head)."""

    def __init__(self, config: Qwen2Config) -> None:
        super().__init__()
        self.config = config
        self.visual = nn.Sequential(nn.Conv2d(3, 16, kernel_size=4, stride=4), nn.GELU())
        causal = Qwen2ForCausalLM(config)
        self.language_model = causal.model
        self.lm_head = causal.lm_head

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        inputs_embeds=None,
        labels=None,
        **kwargs,
    ):
        outputs = self.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        logits = self.lm_head(outputs.last_hidden_state)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        from transformers.modeling_outputs import CausalLMOutputWithPast

        return CausalLMOutputWithPast(loss=loss, logits=logits)


def _make_tiny_qwen_config() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )


def _make_dummy_batch(
    batch_size: int = 2,
    num_views: int = 2,
    img_size: int = 32,
    seq_len: int = 8,
    num_classes: int = 6,
    modality_ids: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    vit_pixels = torch.randn(batch_size, num_views, 3, img_size, img_size)
    cnn_pixels = torch.randn(batch_size, num_views, 3, img_size, img_size)
    if modality_ids is None:
        modality_ids = torch.tensor([[0, 1]] * batch_size, dtype=torch.long)
    if image_mask is None:
        image_mask = torch.ones((batch_size, num_views), dtype=torch.bool)
    input_ids = torch.randint(3, 200, (batch_size, seq_len), dtype=torch.long)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    labels = input_ids.clone()
    aux_labels = torch.zeros((batch_size, num_classes), dtype=torch.float32)
    aux_labels[:, 0] = 1.0
    return {
        "vit_pixels": vit_pixels,
        "cnn_pixels": cnn_pixels,
        "modality_ids": modality_ids,
        "image_mask": image_mask,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "aux_labels": aux_labels,
    }


def test_pure_llm_and_vlm_decoder_only_parity():
    """pure_llm and vlm_decoder_only produce identical visual token count, norm_ratio in [0.9, 1.1], finite loss & grads."""
    torch.manual_seed(42)
    qwen_cfg = _make_tiny_qwen_config()
    tokenizer = _TinyTokenizer(vocab_size=qwen_cfg.vocab_size)

    pure_llm_backbone = Qwen2ForCausalLM(qwen_cfg)
    mock_vlm_backbone = _TinyMockVLM(qwen_cfg)

    cfg_pure = HEMFConfig(
        backbone_mode="pure_llm",
        vision_dim=64,
        grid_size=4,
        num_classes=6,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )
    cfg_dec = HEMFConfig(
        backbone_mode="vlm_decoder_only",
        vision_dim=64,
        grid_size=4,
        num_classes=6,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )

    model_pure = HEMFMedLLM(cfg_pure, llm=pure_llm_backbone, tokenizer=tokenizer)
    model_dec = HEMFMedLLM(cfg_dec, llm=mock_vlm_backbone, tokenizer=tokenizer)

    # Verify vlm_decoder_only discarded the native ViT (.visual)
    assert not hasattr(model_dec.llm, "visual")

    batch = _make_dummy_batch(batch_size=2, num_views=2, seq_len=8, num_classes=6)

    out_pure = model_pure(**batch)
    out_dec = model_dec(**batch)

    # Identical visual token count (logits sequence length = visual_tokens + text_tokens)
    assert out_pure.logits.shape == out_dec.logits.shape
    expected_vis_tokens = 1 + 2 + 16  # z_u (1) + global (N=2) + top-B spatial (16)
    assert out_pure.logits.shape[1] == expected_vis_tokens + 8

    # norm_ratio calibrated in [0.9, 1.1]
    assert 0.9 <= float(out_pure.norm_ratio.detach()) <= 1.1
    assert 0.9 <= float(out_dec.norm_ratio.detach()) <= 1.1

    # Finite losses & backward gradients
    for model, out in [(model_pure, out_pure), (model_dec, out_dec)]:
        assert torch.isfinite(out.loss)
        assert torch.isfinite(out.lm_loss)
        assert torch.isfinite(out.edl_loss)
        out.loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        assert len(grads) > 0
        assert all(torch.isfinite(g).all() for g in grads)


def test_configure_training_stage_1_and_2_requires_grad_routing():
    """Stage 1 trains only SVA+HEMFBridge; Stage 2 adds LoRA on q/k/v/o_proj while keeping base LLM & vision backbones frozen."""
    torch.manual_seed(7)
    qwen_cfg = _make_tiny_qwen_config()
    tokenizer = _TinyTokenizer(vocab_size=qwen_cfg.vocab_size)

    for mode, backbone in [
        ("pure_llm", Qwen2ForCausalLM(qwen_cfg)),
        ("vlm_decoder_only", _TinyMockVLM(qwen_cfg)),
    ]:
        cfg = HEMFConfig(
            backbone_mode=mode,
            vision_dim=64,
            grid_size=4,
            num_classes=6,
            num_concepts=8,
            token_budget=16,
            use_stub_vision=True,
        )
        model = HEMFMedLLM(cfg, llm=backbone, tokenizer=tokenizer)

        # --- Stage 1 ---
        model.configure_training_stage(1)
        assert all(not p.requires_grad for p in model.llm.parameters())
        assert model.vision_encoder is not None and model.hemf_bridge is not None
        assert all(not p.requires_grad for p in model.vision_encoder.vit_encoder.parameters())
        assert all(not p.requires_grad for p in model.vision_encoder.cnn_encoder.parameters())
        assert all(p.requires_grad for p in model.vision_encoder.sva.parameters())
        assert all(p.requires_grad for p in model.vision_encoder.vit_proj.parameters())
        assert all(p.requires_grad for p in model.vision_encoder.cnn_proj.parameters())
        assert all(p.requires_grad for p in model.vision_encoder.global_proj.parameters())
        assert all(p.requires_grad for p in model.hemf_bridge.parameters())
        assert model.hemf_bridge.target_norm.beta.requires_grad
        assert model.hemf_bridge.target_norm.delta.requires_grad

        # --- Stage 2 with LoRA ---
        model.configure_training_stage(2, use_lora=True, lora_r=4)
        assert all(not p.requires_grad for p in model.vision_encoder.vit_encoder.parameters())
        assert all(not p.requires_grad for p in model.vision_encoder.cnn_encoder.parameters())
        assert all(p.requires_grad for p in model.vision_encoder.sva.parameters())
        assert all(p.requires_grad for p in model.hemf_bridge.parameters())

        lora_trainable = [n for n, p in model.llm.named_parameters() if p.requires_grad]
        base_trainable = [n for n, p in model.llm.named_parameters() if p.requires_grad and "lora_" not in n]
        assert len(lora_trainable) > 0
        assert base_trainable == []
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            assert any(proj in n for n in lora_trainable), f"Missing LoRA on {proj} for {mode}"

        # Forward + backward works after LoRA wrapping
        batch = _make_dummy_batch(batch_size=2, num_views=2, seq_len=8, num_classes=6)
        out = model(**batch)
        assert torch.isfinite(out.loss)
        out.loss.backward()


def test_native_vlm_mode_forward_and_stage2_lora():
    """native_vlm mode wraps VLM directly and supports Stage 2 LoRA fine-tuning."""
    qwen_cfg = _make_tiny_qwen_config()
    mock_vlm = _TinyMockVLM(qwen_cfg)
    cfg = HEMFConfig(backbone_mode="native_vlm")
    model = HEMFMedLLM(cfg, llm=mock_vlm, tokenizer=_TinyTokenizer(qwen_cfg.vocab_size))
    assert model.vision_encoder is None
    assert model.hemf_bridge is None

    model.configure_training_stage(2, use_lora=True, lora_r=4)
    batch = _make_dummy_batch(batch_size=2, num_views=2, seq_len=8, num_classes=6)
    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
    )
    assert out.edl_loss is None
    assert torch.isfinite(out.loss)
    out.loss.backward()


def test_forward_backward_all_three_modality_scenarios_zero_nans():
    """Verify (a) RGB+X-ray, (b) RGB-only (u_xray==1.0), (c) X-ray-only (u_rgb==1.0) with zero NaNs."""
    torch.manual_seed(11)
    qwen_cfg = _make_tiny_qwen_config()
    cfg = HEMFConfig(
        backbone_mode="pure_llm",
        vision_dim=64,
        grid_size=4,
        num_classes=6,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(cfg, llm=Qwen2ForCausalLM(qwen_cfg), tokenizer=_TinyTokenizer(qwen_cfg.vocab_size))
    model.configure_training_stage(1)

    scenarios = [
        # (name, modality_ids, image_mask, expect_rgb_vacuous, expect_xray_vacuous)
        (
            "rgb_and_xray",
            torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
            torch.tensor([[True, True], [True, True]], dtype=torch.bool),
            False,
            False,
        ),
        (
            "rgb_only_with_collator_pad",
            torch.tensor([[0, -1], [0, 0]], dtype=torch.long),
            torch.tensor([[True, False], [True, True]], dtype=torch.bool),
            False,
            True,
        ),
        (
            "xray_only",
            torch.tensor([[1, -1], [1, 1]], dtype=torch.long),
            torch.tensor([[True, False], [True, True]], dtype=torch.bool),
            True,
            False,
        ),
    ]

    for name, mod_ids, img_mask, exp_rgb_vac, exp_xray_vac in scenarios:
        model.zero_grad(set_to_none=True)
        batch = _make_dummy_batch(
            batch_size=2,
            num_views=2,
            seq_len=8,
            num_classes=6,
            modality_ids=mod_ids,
            image_mask=img_mask,
        )
        out = model(**batch)
        assert torch.isfinite(out.loss), f"Non-finite loss in {name}"
        assert torch.isfinite(out.lm_loss), f"Non-finite lm_loss in {name}"
        assert torch.isfinite(out.edl_loss), f"Non-finite edl_loss in {name}"
        assert torch.isfinite(out.u_patient).all(), f"Non-finite u_patient in {name}"
        assert torch.isfinite(out.conflict).all(), f"Non-finite conflict in {name}"

        if exp_rgb_vac:
            assert torch.allclose(out.u_rgb, torch.ones_like(out.u_rgb), atol=1e-6), f"{name}: expected u_rgb==1"
        else:
            assert (out.u_rgb < 1.0).all(), f"{name}: expected u_rgb < 1"

        if exp_xray_vac:
            assert torch.allclose(out.u_xray, torch.ones_like(out.u_xray), atol=1e-6), f"{name}: expected u_xray==1"
        else:
            assert (out.u_xray < 1.0).all(), f"{name}: expected u_xray < 1"

        out.loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        assert len(grads) > 0, f"No gradients in {name}"
        assert all(torch.isfinite(g).all() for g in grads), f"NaN/Inf gradient in {name}"


def test_generate_returns_texts_and_evidential_outputs():
    """generate() returns decoded texts + u_patient, u_rgb, u_xray, conflict, salience_maps."""
    torch.manual_seed(13)
    qwen_cfg = _make_tiny_qwen_config()
    tokenizer = _TinyTokenizer(qwen_cfg.vocab_size)
    cfg = HEMFConfig(
        backbone_mode="vlm_decoder_only",
        vision_dim=64,
        grid_size=4,
        num_classes=6,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(cfg, llm=_TinyMockVLM(qwen_cfg), tokenizer=tokenizer)
    batch = _make_dummy_batch(batch_size=2, num_views=2, seq_len=6, num_classes=6)

    gen_out = model.generate(
        vit_pixels=batch["vit_pixels"],
        cnn_pixels=batch["cnn_pixels"],
        modality_ids=batch["modality_ids"],
        image_mask=batch["image_mask"],
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        max_new_tokens=4,
    )
    assert len(gen_out["texts"]) == 2
    assert all(isinstance(t, str) for t in gen_out["texts"])
    assert gen_out["u_patient"].shape == (2, 6)
    assert gen_out["u_rgb"].shape == (2, 6)
    assert gen_out["u_xray"].shape == (2, 6)
    assert gen_out["conflict"].shape == (2, 1)
    assert gen_out["salience_maps"].shape == (2, 2, 16)


def test_train_one_step_and_run_training_two_step_cpu(tmp_path):
    """2-step train_one_step updates trainable bridge params cleanly; run_training saves checkpoint."""
    from med_vlm.training.trainer import TrainConfig, run_training, train_one_step

    torch.manual_seed(21)
    qwen_cfg = _make_tiny_qwen_config()
    cfg = HEMFConfig(
        backbone_mode="pure_llm",
        vision_dim=64,
        grid_size=4,
        num_classes=6,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(cfg, llm=Qwen2ForCausalLM(qwen_cfg), tokenizer=_TinyTokenizer(qwen_cfg.vocab_size))
    model.configure_training_stage(1)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-3)

    bridge_w_before = model.hemf_bridge.projector[0].weight.detach().clone()
    llm_w_before = model.llm.get_input_embeddings().weight.detach().clone()

    batch = _make_dummy_batch(batch_size=2, num_views=2, seq_len=8, num_classes=6)
    step1 = train_one_step(model, batch, optimizer, kl_weight=0.1, edl_weight=0.5, use_bf16=False)
    step2 = train_one_step(model, batch, optimizer, kl_weight=0.1, edl_weight=0.5, use_bf16=False)

    for metrics in (step1, step2):
        for key in ("loss", "lm_loss", "edl_loss", "norm_ratio", "u_patient", "conflict"):
            assert key in metrics
            assert torch.isfinite(torch.tensor(metrics[key]))

    assert not torch.allclose(bridge_w_before, model.hemf_bridge.projector[0].weight.detach())
    assert torch.equal(llm_w_before, model.llm.get_input_embeddings().weight.detach())

    # Full run_training smoke test with 2 steps & checkpoint saving
    train_cfg = TrainConfig(
        stage=1,
        max_steps=2,
        lr=1e-3,
        grad_accum_steps=1,
        bf16=False,
        gradient_checkpointing=False,
        log_every=1,
        save_every=2,
        output_dir=str(tmp_path / "ckpt_run"),
    )
    summary = run_training(train_cfg, model=model, dataloader=[batch, batch])
    assert len(summary["history"]) == 2
    assert (tmp_path / "ckpt_run" / "checkpoint_step_2.pt").exists()


def test_evaluate_predictions_all_tasks_and_missing_modality_stress():
    """evaluate_predictions integrates eval_metrics for 6-class, 121-class, SLAKE VQA, trustworthy, and stress test."""
    from med_vlm.evaluation.evaluator import evaluate_predictions, run_missing_modality_stress_test

    # 1. Dental 6-class (sample-level + checkup-level + trustworthy)
    dental6_preds = [
        {"y_true": "caries", "y_pred": "caries", "checkup_id": "c1", "uncertainty": 0.1},
        {"y_true": "caries", "y_pred": "caries", "checkup_id": "c1", "uncertainty": 0.2},
        {"y_true": "gingivitis", "y_pred": "caries", "checkup_id": "c2", "uncertainty": 0.9},
        {"y_true": "gingivitis", "y_pred": "gingivitis", "checkup_id": "c2", "uncertainty": 0.2},
    ]
    res6 = evaluate_predictions(dental6_preds, task="dental_6class")
    assert 0.0 <= res6["accuracy"] <= 1.0
    assert 0.0 <= res6["macro_f1"] <= 1.0
    assert res6["checkup_level"]["num_checkups"] == 2
    assert res6["checkup_level"]["accuracy"] == 1.0  # tie on c2 broken by lower uncertainty (0.2 < 0.9)
    assert "ece" in res6["trustworthy"]
    assert res6["trustworthy"]["error_detection_auroc"] == 1.0
    assert "aurc" in res6["trustworthy"]["accuracy_rejection"]

    # 2. Dental 121-class (Micro/Macro + Head/Medium/Tail)
    dental121_preds = [
        {"y_true_bin": [1, 0, 1], "y_pred_bin": [1, 0, 1], "uncertainty": 0.1},
        {"y_true_bin": [1, 1, 0], "y_pred_bin": [1, 0, 0], "uncertainty": 0.8},
    ]
    res121 = evaluate_predictions(
        dental121_preds,
        task="dental_121class",
        label_counts=[300, 50, 5],
    )
    assert 0.0 <= res121["micro_f1"] <= 1.0
    assert 0.0 <= res121["macro_f1"] <= 1.0
    assert res121["head_macro_f1"] == 1.0
    assert res121["medium_macro_f1"] == 0.0
    assert res121["tail_macro_f1"] == 1.0
    assert "ece" in res121["trustworthy"]

    # 3. SLAKE VQA (Closed/Open + trustworthy)
    slake_preds = [
        {"pred": "Yes", "ref": "yes", "answer_type": "CLOSED", "uncertainty": 0.1},
        {"pred": "No", "ref": "Yes", "answer_type": "CLOSED", "uncertainty": 0.85},
        {"pred": "left lung", "ref": "left lung", "answer_type": "OPEN", "uncertainty": 0.15},
    ]
    res_vqa = evaluate_predictions(slake_preds, task="slake_vqa")
    assert res_vqa["closed_accuracy"] == 0.5
    assert res_vqa["open_token_f1"] == 1.0
    assert "error_detection_auroc" in res_vqa["trustworthy"]

    # 4. Missing-Modality Stress Test across [0.0, 0.25, 0.5, 0.75, 1.0]
    def _mock_eval_fn(drop_prob: float) -> list[dict]:
        # Simulate mild degradation as rgb_drop_prob increases
        if drop_prob <= 0.5:
            return dental6_preds
        return [
            {"y_true": "caries", "y_pred": "caries", "checkup_id": "c1", "uncertainty": 0.3},
            {"y_true": "caries", "y_pred": "gingivitis", "checkup_id": "c1", "uncertainty": 0.7},
            {"y_true": "gingivitis", "y_pred": "caries", "checkup_id": "c2", "uncertainty": 0.9},
            {"y_true": "gingivitis", "y_pred": "caries", "checkup_id": "c2", "uncertainty": 0.8},
        ]

    stress = run_missing_modality_stress_test(
        predict_for_drop_rate=_mock_eval_fn,
        task="dental_6class",
    )
    assert stress["summary"]["drop_rates"] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert "accuracy" in stress["summary"]["metrics"]
    assert stress["summary"]["metrics"]["accuracy"]["degradation_delta"] >= 0.0
    assert 0.0 <= stress["summary"]["metrics"]["accuracy"]["normalized_retention_auc"] <= 1.0


def test_vlm_decoder_only_stage2_lora_generate_does_not_crash():
    """[P0-2] Stage 2 LoRA-wrapped vlm_decoder_only uses _greedy_decode_embeds instead of crashing."""
    torch.manual_seed(31)
    qwen_cfg = _make_tiny_qwen_config()
    tokenizer = _TinyTokenizer(qwen_cfg.vocab_size)
    cfg = HEMFConfig(
        backbone_mode="vlm_decoder_only",
        vision_dim=64,
        grid_size=4,
        num_classes=6,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(cfg, llm=_TinyMockVLM(qwen_cfg), tokenizer=tokenizer)
    model.configure_training_stage(2, use_lora=True, lora_r=4)

    batch = _make_dummy_batch(batch_size=2, num_views=2, seq_len=6, num_classes=6)
    gen_out = model.generate(
        vit_pixels=batch["vit_pixels"],
        cnn_pixels=batch["cnn_pixels"],
        modality_ids=batch["modality_ids"],
        image_mask=batch["image_mask"],
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        max_new_tokens=4,
    )
    assert len(gen_out["texts"]) == 2
    assert gen_out["generated_ids"].shape[0] == 2
    assert gen_out["generated_ids"].shape[1] <= 4


def test_extracted_causal_lm_gradient_checkpointing_and_input_require_grads():
    """[P1-3] _ExtractedCausalLM exposes gradient_checkpointing_enable/disable and enable_input_require_grads."""
    from med_vlm.models.hemf_llm import _ExtractedCausalLM

    qwen_cfg = _make_tiny_qwen_config()
    cfg = HEMFConfig(
        backbone_mode="vlm_decoder_only",
        vision_dim=64,
        grid_size=4,
        num_classes=6,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(cfg, llm=_TinyMockVLM(qwen_cfg), tokenizer=_TinyTokenizer(qwen_cfg.vocab_size))
    assert isinstance(model.llm, _ExtractedCausalLM)

    model.llm.gradient_checkpointing_enable()
    assert model.llm.config.use_cache is False
    model.llm.enable_input_require_grads()
    model.llm.gradient_checkpointing_disable()

    # Verify fallback hook when underlying language_model lacks enable_input_require_grads
    class _MinimalLangModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(16, 8)

        def get_input_embeddings(self) -> nn.Module:
            return self.embed

        def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
            return (inputs_embeds if inputs_embeds is not None else self.embed(input_ids),)

    minimal_lm = _MinimalLangModel()
    for p in minimal_lm.parameters():
        p.requires_grad = False
    extracted = _ExtractedCausalLM(minimal_lm, nn.Linear(8, 16), config=qwen_cfg)
    extracted.enable_input_require_grads()
    emb_out = extracted.get_input_embeddings()(torch.tensor([[1, 2]]))
    assert emb_out.requires_grad is True


def test_generate_left_padding_places_pad_before_visual_tokens():
    """[P0-6a] Left-padded attention_mask keeps leading 0s before visual_tokens (no 0-mask gap)."""
    torch.manual_seed(37)
    qwen_cfg = _make_tiny_qwen_config()
    tokenizer = _TinyTokenizer(qwen_cfg.vocab_size)
    cfg = HEMFConfig(
        backbone_mode="vlm_decoder_only",
        vision_dim=64,
        grid_size=4,
        num_classes=6,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(cfg, llm=_TinyMockVLM(qwen_cfg), tokenizer=tokenizer)
    batch = _make_dummy_batch(batch_size=2, num_views=2, seq_len=4, num_classes=6)
    left_padded_mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.long)

    captured: dict[str, torch.Tensor] = {}
    orig_greedy = model._greedy_decode_embeds

    def _spy_greedy(inputs_embeds, attention_mask, max_new_tokens):
        captured["attention_mask"] = attention_mask.detach().clone()
        return orig_greedy(inputs_embeds, attention_mask, max_new_tokens)

    model._greedy_decode_embeds = _spy_greedy  # type: ignore[method-assign]
    model.generate(
        vit_pixels=batch["vit_pixels"],
        cnn_pixels=batch["cnn_pixels"],
        modality_ids=batch["modality_ids"],
        image_mask=batch["image_mask"],
        input_ids=batch["input_ids"],
        attention_mask=left_padded_mask,
        max_new_tokens=2,
    )

    full_mask = captured["attention_mask"]
    vis_len = 1 + 2 + 16  # z_u (1) + global (2) + top-B spatial (16)
    assert full_mask.shape == (2, vis_len + 4)
    # Row 0: [0, 0] + [1]*vis_len + [1, 1] -> no 0-mask gap between visual and text tokens
    assert torch.equal(full_mask[0, :2], torch.tensor([0, 0], dtype=torch.long))
    assert torch.equal(full_mask[0, 2:], torch.ones(vis_len + 2, dtype=torch.long))
    # Row 1: all ones
    assert torch.equal(full_mask[1], torch.ones(vis_len + 4, dtype=torch.long))


def test_greedy_decode_embeds_stops_post_eos_token_leak():
    """[P0-6b] Finished rows emit pad_id instead of garbage tokens while other rows keep generating."""
    from types import SimpleNamespace

    qwen_cfg = _make_tiny_qwen_config()
    tokenizer = _TinyTokenizer(qwen_cfg.vocab_size)  # pad_token_id=0, eos_token_id=1
    cfg = HEMFConfig(
        backbone_mode="vlm_decoder_only",
        vision_dim=64,
        grid_size=4,
        num_classes=6,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(cfg, llm=_TinyMockVLM(qwen_cfg), tokenizer=tokenizer)

    # Scripted logits:
    # Step 0: row 0 -> eos (1), row 1 -> 10
    # Step 1: row 0 -> garbage (42), row 1 -> 11
    # Step 2: row 0 -> garbage (99), row 1 -> 12
    scripted_tokens = [(1, 10), (42, 11), (99, 12)]
    step_idx = {"i": 0}

    class _ScriptedLLM(nn.Module):
        def __init__(self, embed: nn.Module, vocab_size: int) -> None:
            super().__init__()
            self.embed = embed
            self.vocab_size = vocab_size

        def get_input_embeddings(self) -> nn.Module:
            return self.embed

        def forward(self, inputs_embeds, attention_mask=None, **kwargs):
            B, T, _ = inputs_embeds.shape
            logits = torch.full((B, T, self.vocab_size), -10.0, device=inputs_embeds.device)
            t0, t1 = scripted_tokens[step_idx["i"]]
            step_idx["i"] += 1
            logits[0, -1, t0] = 10.0
            logits[1, -1, t1] = 10.0
            return SimpleNamespace(logits=logits)

    model.llm = _ScriptedLLM(model.llm.get_input_embeddings(), qwen_cfg.vocab_size)
    inputs_embeds = torch.zeros((2, 3, qwen_cfg.hidden_size))
    attention_mask = torch.ones((2, 3), dtype=torch.long)

    gen_ids = model._greedy_decode_embeds(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        max_new_tokens=3,
    )
    assert torch.equal(gen_ids[0], torch.tensor([1, 0, 0], dtype=torch.long))
    assert torch.equal(gen_ids[1], torch.tensor([10, 11, 12], dtype=torch.long))


def test_dirichlet_forward_safe_aux_labels_handling():
    """[P0-5] Dirichlet/SLAKE VQA handles all-zero mismatched aux_labels safely without crashing."""
    import pytest

    torch.manual_seed(41)
    qwen_cfg = _make_tiny_qwen_config()
    cfg = HEMFConfig(
        backbone_mode="pure_llm",
        vision_dim=64,
        grid_size=4,
        num_classes=6,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(cfg, llm=Qwen2ForCausalLM(qwen_cfg), tokenizer=_TinyTokenizer(qwen_cfg.vocab_size))
    batch = _make_dummy_batch(batch_size=2, num_views=2, seq_len=6, num_classes=6)

    # 1. All-zero mismatched dummy labels (e.g. SLAKE open-ended VQA [2, 121] with num_concepts=8)
    batch["aux_labels"] = torch.zeros((2, 121), dtype=torch.float32)
    out = model(**batch, task_type="dirichlet")
    assert out.edl_loss is None
    assert torch.isfinite(out.lm_loss)
    assert torch.isfinite(out.loss)

    # 2. Non-zero mismatched labels should raise a clear ValueError
    bad_aux = torch.zeros((2, 121), dtype=torch.float32)
    bad_aux[0, 0] = 1.0
    batch["aux_labels"] = bad_aux
    with pytest.raises(ValueError, match="does not match"):
        model(**batch, task_type="dirichlet")

    # 3. Matching dim with partial valid rows computes finite edl_loss only on valid rows
    partial_aux = torch.zeros((2, 8), dtype=torch.float32)
    partial_aux[0, 3] = 1.0
    batch["aux_labels"] = partial_aux
    out_partial = model(**batch, task_type="dirichlet")
    assert out_partial.edl_loss is not None
    assert torch.isfinite(out_partial.edl_loss)

    # 4. Matching dim with all-zero rows sets edl_loss=None
    batch["aux_labels"] = torch.zeros((2, 8), dtype=torch.float32)
    out_zero = model(**batch, task_type="dirichlet")
    assert out_zero.edl_loss is None


def test_modality_other_ct_mri_preserved_through_forward():
    """[P1-2] MODALITY_OTHER=2 (CT/MRI) is preserved: u_rgb==1.0, u_xray==1.0, u_patient<1.0, zero NaNs."""
    torch.manual_seed(53)
    qwen_cfg = _make_tiny_qwen_config()
    cfg = HEMFConfig(
        backbone_mode="pure_llm",
        vision_dim=64,
        grid_size=4,
        num_classes=6,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(cfg, llm=Qwen2ForCausalLM(qwen_cfg), tokenizer=_TinyTokenizer(qwen_cfg.vocab_size))
    model.configure_training_stage(1)

    assert model.hemf_bridge is not None
    assert model.hemf_bridge.num_modalities == 3
    assert model.hemf_bridge.modality_embed.num_embeddings == 3

    mod_ids = torch.tensor([[2, -1], [2, 2]], dtype=torch.long)
    img_mask = torch.tensor([[True, False], [True, True]], dtype=torch.bool)
    batch = _make_dummy_batch(
        batch_size=2,
        num_views=2,
        seq_len=8,
        num_classes=6,
        modality_ids=mod_ids,
        image_mask=img_mask,
    )
    out = model(**batch)

    assert torch.isfinite(out.loss)
    assert torch.isfinite(out.lm_loss)
    assert torch.isfinite(out.edl_loss)
    assert torch.isfinite(out.u_patient).all()
    assert torch.isfinite(out.conflict).all()
    assert torch.allclose(out.u_rgb, torch.ones_like(out.u_rgb), atol=1e-6)
    assert torch.allclose(out.u_xray, torch.ones_like(out.u_xray), atol=1e-6)
    assert (out.u_patient < 1.0).all()

    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


class _MultimodalSpyVLM(nn.Module):
    """Mock VLM with visual.encoder + visual.merger projector, forward(), and generate() spies."""

    def __init__(self, config: Qwen2Config) -> None:
        super().__init__()
        self.config = config
        self.visual = nn.Module()
        self.visual.encoder = nn.Linear(16, 16)
        self.visual.merger = nn.Linear(16, config.hidden_size)
        causal = Qwen2ForCausalLM(config)
        self.language_model = causal.model
        self.lm_head = causal.lm_head
        self.forward_captured: dict[str, object] = {}
        self.generate_captured: dict[str, object] = {}

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        inputs_embeds=None,
        labels=None,
        pixel_values=None,
        image_grid_thw=None,
        **kwargs,
    ):
        self.forward_captured = {
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }
        embeds = (
            inputs_embeds
            if inputs_embeds is not None
            else self.language_model.get_input_embeddings()(input_ids)
        )
        if pixel_values is not None:
            vis_feat = self.visual.merger(self.visual.encoder(pixel_values))
            embeds = embeds + vis_feat.mean(dim=1, keepdim=True)
        outputs = self.language_model(
            inputs_embeds=embeds,
            attention_mask=attention_mask,
            **kwargs,
        )
        logits = self.lm_head(outputs.last_hidden_state)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        from transformers.modeling_outputs import CausalLMOutputWithPast

        return CausalLMOutputWithPast(loss=loss, logits=logits)

    def generate(
        self,
        input_ids=None,
        attention_mask=None,
        max_new_tokens: int = 4,
        pixel_values=None,
        image_grid_thw=None,
        **kwargs,
    ):
        self.generate_captured = {
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }
        B = input_ids.shape[0]
        return torch.full((B, max_new_tokens), 7, dtype=torch.long, device=input_ids.device)


def test_native_vlm_stage1_unfreezes_projector_and_visual_fallback():
    """[P0-1] native_vlm Stage 1 unfreezes visual.merger (or visual fallback) while freezing language decoder."""
    torch.manual_seed(59)
    qwen_cfg = _make_tiny_qwen_config()
    tokenizer = _TinyTokenizer(qwen_cfg.vocab_size)

    # Case A: VLM with visual.merger -> only merger is unfrozen; encoder + language_model + lm_head stay frozen
    spy_vlm = _MultimodalSpyVLM(qwen_cfg)
    model = HEMFMedLLM(HEMFConfig(backbone_mode="native_vlm"), llm=spy_vlm, tokenizer=tokenizer)
    model.configure_training_stage(1)

    trainable_names = [n for n, p in model.llm.named_parameters() if p.requires_grad]
    assert len(trainable_names) > 0
    assert all("merger" in n for n in trainable_names)
    assert all(not p.requires_grad for p in spy_vlm.visual.encoder.parameters())
    assert all(not p.requires_grad for p in spy_vlm.language_model.parameters())
    assert all(not p.requires_grad for p in spy_vlm.lm_head.parameters())

    batch = _make_dummy_batch(batch_size=2, num_views=2, seq_len=6, num_classes=6)
    pixel_values = torch.randn(2, 4, 16)
    image_grid_thw = torch.tensor([[1, 2, 2], [1, 2, 2]], dtype=torch.long)

    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
    )
    assert torch.isfinite(out.loss)
    out.loss.backward()
    merger_grads = [p.grad for p in spy_vlm.visual.merger.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in merger_grads)

    # Case B: Minimal VLM without merger name -> falls back to unfreezing "visual" while freezing language decoder
    minimal_vlm = _TinyMockVLM(qwen_cfg)
    model_min = HEMFMedLLM(HEMFConfig(backbone_mode="native_vlm"), llm=minimal_vlm, tokenizer=tokenizer)
    model_min.configure_training_stage(1)

    min_trainable = [n for n, p in model_min.llm.named_parameters() if p.requires_grad]
    assert len(min_trainable) > 0
    assert all("visual" in n for n in min_trainable)
    assert all(not p.requires_grad for p in minimal_vlm.language_model.parameters())
    assert all(not p.requires_grad for p in minimal_vlm.lm_head.parameters())


def test_native_vlm_forwards_pixel_values_and_image_grid_thw():
    """[P0-1] native_vlm forward() and generate() pass pixel_values and image_grid_thw to underlying VLM."""
    from types import SimpleNamespace

    torch.manual_seed(61)
    qwen_cfg = _make_tiny_qwen_config()
    tokenizer = _TinyTokenizer(qwen_cfg.vocab_size)
    fake_processor = SimpleNamespace(tokenizer=tokenizer)

    spy_vlm = _MultimodalSpyVLM(qwen_cfg)
    model = HEMFMedLLM(
        HEMFConfig(backbone_mode="native_vlm"),
        llm=spy_vlm,
        processor=fake_processor,
    )
    assert model.processor is fake_processor
    assert model.tokenizer is tokenizer

    batch = _make_dummy_batch(batch_size=2, num_views=2, seq_len=6, num_classes=6)
    pixel_values = torch.randn(2, 4, 16)
    image_grid_thw = torch.tensor([[1, 2, 2], [1, 2, 2]], dtype=torch.long)

    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
    )
    assert torch.isfinite(out.loss)
    assert spy_vlm.forward_captured["pixel_values"] is pixel_values
    assert spy_vlm.forward_captured["image_grid_thw"] is image_grid_thw

    gen_out = model.generate(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        max_new_tokens=3,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
    )
    assert spy_vlm.generate_captured["pixel_values"] is pixel_values
    assert spy_vlm.generate_captured["image_grid_thw"] is image_grid_thw
    assert len(gen_out["texts"]) == 2
    assert gen_out["generated_ids"].shape == (2, 3)


def test_native_vlm_generate_strips_echoed_prompt_input_ids():
    """[Seam Bug 1] native_vlm generate() strips echoed prompt input_ids and decodes ONLY new_tokens."""
    torch.manual_seed(67)
    qwen_cfg = _make_tiny_qwen_config()
    tokenizer = _TinyTokenizer(qwen_cfg.vocab_size)

    class _EchoingNativeVLM(nn.Module):
        def __init__(self, config: Qwen2Config) -> None:
            super().__init__()
            self.config = config
            causal = Qwen2ForCausalLM(config)
            self.language_model = causal.model
            self.lm_head = causal.lm_head

        def get_input_embeddings(self) -> nn.Module:
            return self.language_model.get_input_embeddings()

        def generate(self, input_ids=None, max_new_tokens: int = 3, **kwargs):
            new_tokens = torch.tensor(
                [[21, 22, 23], [31, 32, 33]],
                dtype=torch.long,
                device=input_ids.device,
            )[:, :max_new_tokens]
            return torch.cat([input_ids, new_tokens], dim=1)

    model = HEMFMedLLM(
        HEMFConfig(backbone_mode="native_vlm"),
        llm=_EchoingNativeVLM(qwen_cfg),
        tokenizer=tokenizer,
    )
    input_ids = torch.tensor([[5, 6, 7, 8], [9, 10, 11, 12]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)

    gen_out = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=3,
    )
    expected_new = torch.tensor([[21, 22, 23], [31, 32, 33]], dtype=torch.long)
    assert torch.equal(gen_out["generated_ids"], expected_new)
    assert gen_out["texts"] == ["tok21 tok22 tok23", "tok31 tok32 tok33"]


def test_dirichlet_forward_all_valid_rows_includes_unimodal_aux_supervision():
    """[Seam Bug 1b] When all rows have valid Dirichlet aux_labels, forward() calls hemf_bridge.evidential_loss."""
    from med_vlm.models.evidential_ops import dirichlet_evidential_loss

    torch.manual_seed(71)
    qwen_cfg = _make_tiny_qwen_config()
    cfg = HEMFConfig(
        backbone_mode="pure_llm",
        vision_dim=64,
        grid_size=4,
        num_classes=6,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(cfg, llm=Qwen2ForCausalLM(qwen_cfg), tokenizer=_TinyTokenizer(qwen_cfg.vocab_size))
    batch = _make_dummy_batch(batch_size=2, num_views=2, seq_len=6, num_classes=6)
    aux = torch.zeros((2, 8), dtype=torch.float32)
    aux[0, 1] = 1.0
    aux[1, 4] = 1.0
    batch["aux_labels"] = aux

    called = {"count": 0}
    assert model.hemf_bridge is not None
    orig_ev_loss = model.hemf_bridge.evidential_loss

    def _spy_ev_loss(output, targets, kl_weight=0.1, pos_weight=None, modality_loss_weight=0.2):
        called["count"] += 1
        patient_only = dirichlet_evidential_loss(
            alpha=output.alpha_patient, target_one_hot=targets, kl_weight=kl_weight
        )
        full_loss = orig_ev_loss(
            output=output,
            targets=targets,
            kl_weight=kl_weight,
            pos_weight=pos_weight,
            modality_loss_weight=modality_loss_weight,
        )
        assert float(full_loss.detach()) > float(patient_only.detach())
        return full_loss

    model.hemf_bridge.evidential_loss = _spy_ev_loss  # type: ignore[method-assign]
    out = model(**batch, task_type="dirichlet", kl_weight=0.1)
    assert called["count"] == 1
    assert out.edl_loss is not None and torch.isfinite(out.edl_loss)


def test_run_training_gradient_checkpointing_calls_enable_input_require_grads_and_vision_mode(tmp_path):
    """[Seam Bug 2 & 3] run_training with gradient_checkpointing=True calls enable_input_require_grads(), and trainer CLI parses --vision-mode."""
    from med_vlm.training.trainer import TrainConfig, parse_args, run_training

    parsed = parse_args(["--vision-mode", "vit_only", "--stage", "1"])
    assert parsed.vision_mode == "vit_only"
    assert parse_args([]).vision_mode == "vit_cnn"

    torch.manual_seed(73)
    qwen_cfg = _make_tiny_qwen_config()
    cfg = HEMFConfig(
        backbone_mode="vlm_decoder_only",
        vision_dim=64,
        grid_size=4,
        num_classes=6,
        num_concepts=8,
        token_budget=16,
        use_stub_vision=True,
    )
    model = HEMFMedLLM(cfg, llm=_TinyMockVLM(qwen_cfg), tokenizer=_TinyTokenizer(qwen_cfg.vocab_size))
    model.configure_training_stage(stage=2, use_lora=True, lora_r=4)

    calls = {"grad_ckpt": 0, "input_req_grads": 0}
    orig_gc = model.llm.gradient_checkpointing_enable
    orig_irg = model.llm.enable_input_require_grads

    def _spy_gc(*args, **kwargs):
        calls["grad_ckpt"] += 1
        return orig_gc(*args, **kwargs)

    def _spy_irg(*args, **kwargs):
        calls["input_req_grads"] += 1
        return orig_irg(*args, **kwargs)

    model.llm.gradient_checkpointing_enable = _spy_gc  # type: ignore[method-assign]
    model.llm.enable_input_require_grads = _spy_irg  # type: ignore[method-assign]

    batch = _make_dummy_batch(batch_size=2, num_views=2, seq_len=8, num_classes=6)
    train_cfg = TrainConfig(
        backbone_mode="vlm_decoder_only",
        stage=2,
        use_lora=True,
        lora_r=4,
        max_steps=1,
        lr=1e-3,
        grad_accum_steps=1,
        bf16=False,
        gradient_checkpointing=True,
        log_every=0,
        save_every=0,
        output_dir=str(tmp_path / "gc_ckpt_run"),
    )
    summary = run_training(train_cfg, model=model, dataloader=[batch])
    assert summary["steps"] == 1
    assert calls["grad_ckpt"] >= 1
    assert calls["input_req_grads"] >= 1








def test_guard_incompatible_torchao_turns_importerror_into_false(monkeypatch):
    """Outdated torchao (e.g. Kaggle 0.10.0) must not crash PEFT LoRA injection."""
    import peft.import_utils as piu
    import peft.tuners.lora.torchao as pt_ao

    from med_vlm.models import hemf_llm as hl

    def _raising() -> bool:
        raise ImportError("Found an incompatible version of torchao")

    monkeypatch.setattr(piu, "is_torchao_available", _raising)
    monkeypatch.setattr(pt_ao, "is_torchao_available", _raising)
    hl._guard_incompatible_torchao()
    assert piu.is_torchao_available() is False
    assert pt_ao.is_torchao_available() is False
    # Idempotent
    hl._guard_incompatible_torchao()
    assert piu.is_torchao_available() is False
    assert pt_ao.is_torchao_available() is False
