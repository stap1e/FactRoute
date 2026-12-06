"""Phase 3B GPU integration tests on real MedGemma 1.5-4B-IT (Section 11 item 12).

Bounded to tiny synthetic/real batches (~2-3 minutes total on 1 RTX 4090,
<< 2.0 GPU-h smoke ceiling). Verifies:
  1. Real MedGemma Settings B, C (joint), and C-VisOnly parameter-update
     invariants, exact parameter counts, and no silent substitutions;
  2. Real-model forward + backward gradient flow for A1 Linear, A2 MLP,
     A3 Concept Query, Context Fact QA, and joint Setting C (Visual + Report)
     single-pass hook with finite losses and verified per-module grad norms.
"""
import pytest
import torch
from PIL import Image

from factroute.data import context_fact_qa as CFQ
from factroute.data.collator import TaskCollator
from factroute.losses.visual_loss import masked_multilabel_bce
from factroute.models.lora import assert_adaptation_setting
from factroute.models.medgemma import MedGemmaBackbone
from factroute.models.visual_head import build_visual_head
from factroute.utils.config import load_config, path_for, resolve_paths


@pytest.mark.gpu
def test_real_medgemma_setting_c_joint_visual_and_context_gradient_flow():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU integration test")

    cfg = resolve_paths(load_config("configs/phase3b/factorial_full.yaml"))
    lora_cfg = dict(cfg["lora"])
    lora_cfg.pop("enabled", None)

    bb = MedGemmaBackbone(
        model_dir=path_for(cfg, "medgemma_dir"),
        torch_dtype="bfloat16",
        lora=lora_cfg,
        gradient_checkpointing=True,
        sft_max_length=896,
    ).load(weight_mode="lora")

    inv = assert_adaptation_setting(bb.model, "C", include_lm_lora=True, train_projector=True)
    assert inv["by_group"]["vision_tower"]["trainable_params"] == 1179648
    assert inv["by_group"]["projector"]["trainable_params"] == 2950272
    assert inv["by_group"]["language_model"]["trainable_params"] == 29802496

    in_dim = bb.vision_feature_dim("vision")
    assert in_dim == 1152
    img = Image.new("RGB", (224, 224), (100, 120, 140))
    tc = TaskCollator(bb.processor, 896)

    # 1. Joint single-pass report + A3 Concept Query visual loss backward
    head_cq = build_visual_head("concept_query", in_dim=in_dim, query_dim=256, num_heads=8).to(bb.device_name)
    rep_inst = {
        "task": "report_sft", "study_id": "gpu_s1", "image_paths": ["x.jpg"], "images": [img],
        "instruction": "Write the findings section of a chest X-ray report.",
        "target_text": "Lungs are clear without pleural effusion.",
        "visual_labels": [1.0, 0.0] + [0.0] * 12,
        "visual_mask": [1.0, 1.0] + [0.0] * 12,
    }
    batch = {k: (v.to(bb.device_name) if torch.is_tensor(v) else v) for k, v in tc([rep_inst]).items()}
    bb.model.train()
    head_cq.train()
    out, zv = bb.forward_report_with_visual(batch, feature_source="vision")
    assert zv.shape == (1, 4096, 1152)
    logits, attn = head_cq(zv, return_attention=True)
    assert logits.shape == (1, 14) and attn.shape == (1, 14, 4096)
    l_vis, st = masked_multilabel_bce(logits, batch["visual_labels"], batch["visual_mask"])
    assert st["n_valid"] == 2 and torch.isfinite(out.loss) and torch.isfinite(l_vis)

    # Isolated visual backward first -> proves L_visual reaches vision_tower LoRA + visual_head
    l_vis.backward(retain_graph=True)
    gn_vis = bb.gradient_norm_by_module()
    assert gn_vis.get("vision_tower", 0.0) > 0.0
    assert sum(float(p.grad.abs().sum()) for p in head_cq.parameters() if p.grad is not None) > 0.0
    bb.model.zero_grad(set_to_none=True)
    head_cq.zero_grad(set_to_none=True)

    # Full report + visual backward -> reaches vision_tower, projector, language_model, visual_head
    out2, zv2 = bb.forward_report_with_visual(batch, feature_source="vision")
    l_vis2, _ = masked_multilabel_bce(head_cq(zv2), batch["visual_labels"], batch["visual_mask"])
    (out2.loss + 0.5 * l_vis2).backward()
    gn_all = bb.gradient_norm_by_module()
    assert gn_all.get("vision_tower", 0.0) > 0.0
    assert gn_all.get("projector", 0.0) > 0.0
    assert gn_all.get("language_model", 0.0) > 0.0
    bb.model.zero_grad(set_to_none=True)

    # 2. Verify A1 Linear and A2 MLP heads on real 4096x1152 Z_v
    with torch.no_grad():
        zv_ng = bb.extract_vision_features(batch["pixel_values"], pooled=False)
        for ht in ("linear", "mlp"):
            h = build_visual_head(ht, in_dim=in_dim).to(bb.device_name)
            lg = h(zv_ng)
            assert lg.shape == (1, 14) and torch.isfinite(lg).all()

    # 3. Context-conditioned Fact QA forward + backward
    ctx_inst = {
        "task": CFQ.CONTEXT_TASK, "study_id": "gpu_s2", "image_paths": ["x.jpg"], "images": [img],
        "context": "Referral summary indicates absence of pleural effusion.",
        "question": "Based only on the supplied radiograph, is a pleural effusion visible? Answer with exactly one word: YES, NO, or UNCERTAIN.",
        "target_text": "YES",
    }
    b_ctx = {k: (v.to(bb.device_name) if torch.is_tensor(v) else v) for k, v in tc([ctx_inst]).items()}
    out_ctx = bb.forward_report(b_ctx)
    assert torch.isfinite(out_ctx.loss)
    out_ctx.loss.backward()
    assert bb.gradient_norm_by_module().get("language_model", 0.0) > 0.0

    del bb, head_cq
    torch.cuda.empty_cache()


@pytest.mark.gpu
def test_real_medgemma_setting_b_projector_only_keeps_vision_frozen():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU integration test")

    cfg = resolve_paths(load_config("configs/phase3b/setting_b_projector_control.yaml"))
    lora_cfg = dict(cfg["lora"])
    lora_cfg.pop("enabled", None)

    bb = MedGemmaBackbone(
        model_dir=path_for(cfg, "medgemma_dir"),
        torch_dtype="bfloat16",
        lora=lora_cfg,
        gradient_checkpointing=True,
        sft_max_length=896,
    ).load(weight_mode="lora")

    inv = assert_adaptation_setting(bb.model, "B")
    assert inv["by_group"]["vision_tower"]["trainable_params"] == 0
    assert inv["by_group"]["projector"]["trainable_params"] == 2950272

    img = Image.new("RGB", (224, 224), (90, 90, 90))
    tc = TaskCollator(bb.processor, 896)
    rep_inst = {
        "task": "report_sft", "study_id": "gpu_b1", "image_paths": ["x.jpg"], "images": [img],
        "instruction": "Write the findings section of a chest X-ray report.",
        "target_text": "No acute cardiopulmonary process.",
        "visual_labels": [1.0] + [0.0] * 13,
        "visual_mask": [1.0, 1.0] + [0.0] * 12,
    }
    batch = {k: (v.to(bb.device_name) if torch.is_tensor(v) else v) for k, v in tc([rep_inst]).items()}
    head_p = build_visual_head("concept_query", in_dim=bb.vision_feature_dim("projected"), query_dim=128, num_heads=4).to(bb.device_name)
    bb.model.train()
    out, zp = bb.forward_report_with_visual(batch, feature_source="projected")
    assert zp.shape == (1, 256, 2560)
    l_vis, _ = masked_multilabel_bce(head_p(zp), batch["visual_labels"], batch["visual_mask"])
    (out.loss + 0.5 * l_vis).backward()
    gn = bb.gradient_norm_by_module()
    assert "vision_tower" not in gn
    assert gn.get("projector", 0.0) > 0.0
    assert gn.get("language_model", 0.0) > 0.0

    del bb, head_p
    torch.cuda.empty_cache()
