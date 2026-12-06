"""Comprehensive Phase 3B test suite covering Section 11 categories 1-11:
  1. CPU unit tests (A1/A2/A3 visual heads, metrics, YAML config hygiene)
  2. Real tokenizer tests (marked @pytest.mark.real_tokenizer)
  3. Dataset and collator tests (TaskCollator context/visual, VisualCollator, Phase3BCollator)
  4. Label masking tests (audited label_semantics, active_class_mask, no_finding exclusion)
  5. Patient-disjoint split tests
  6. Context balancing tests (4 categories, 2x2 balance, matched B2/B2-Ctx, UNCERTAIN parity)
  7. Leakage detection tests (answer tokens, forbidden eval strings, patient overlap, MI)
  8. Loss normalization tests (masked_multilabel_bce exact formula, pos_weight, empty mask)
  9. Gradient-flow tests (Settings A, B, C, C-VisOnly on verified MedGemma module layout)
 10. Checkpoint save/resume tests (bit-identical resume for joint PEFT+head & frozen probe)
 11. Multi-objective training tests (all 4 factorial cells, B2, B1-Extended max_steps, Stage C)
"""
import copy
import csv
import glob
import json
import math
import os
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import FakeProcessor, FakeTokenizer, make_entry
from factroute import constants as C
from factroute.data import context_fact_qa as CFQ
from factroute.data import label_semantics as LS
from factroute.data.collator import Phase3BCollator, TaskCollator, VisualCollator
from factroute.evaluation import phase3b_metrics as P3M
from factroute.losses.visual_loss import masked_multilabel_bce
from factroute.models.lora import (
    LM_LORA_TARGET_REGEX,
    VISION_TOP8_ATTN_LORA_REGEX,
    apply_lora,
    assert_adaptation_setting,
    parameter_inventory,
)
from factroute.models.medgemma import module_group
from factroute.models.visual_head import (
    GlobalLinearVisualHead,
    GlobalMLPVisualHead,
    MedicalConceptQueryHead,
    build_visual_head,
    visual_head_summary,
)
from factroute.training.phase3b_trainer import (
    Phase3BTrainer,
    build_phase3b_optimizer,
)
from factroute.utils.config import REPO_ROOT, load_config
from factroute.utils.reproducibility import set_seed


# -------------------------------------------------------- synthetic fixtures
def _make_study(i, explicit, split="train", patient=None, report="Lungs are clear without effusion."):
    stored = {c: (0.0 if v is None else v) for c, v in explicit.items()}
    return make_entry(
        patient=patient or f"pt_{i:03d}",
        study=f"st_{i:04d}",
        split=split,
        labels=stored,
        explicit_labels=dict(explicit),
        report={"findings": report, "impression": ""},
    )


def _cohort(n=48, split="train"):
    entries = []
    for i in range(n):
        pat = f"pt_{i // 2:03d}"
        if i % 3 == 0:
            exp = {"pleural_effusion": 1.0, "edema": 0.0, "pneumonia": -1.0, "no_finding": None}
        elif i % 3 == 1:
            exp = {"pleural_effusion": 0.0, "edema": 1.0, "pneumothorax": 0.0, "no_finding": 1.0}
        else:
            exp = {"pleural_effusion": -1.0, "edema": -1.0, "pneumothorax": 1.0, "pneumonia": 1.0}
        entries.append(_make_study(i, exp, split=split, patient=pat))
    return entries


# ----------------------------------------- 1. CPU unit tests: A1 / A2 / A3
@pytest.mark.parametrize("head_type", ["linear", "mlp", "concept_query"])
def test_visual_heads_forward_shapes_and_bf16_stability(head_type):
    torch.manual_seed(0)
    head = build_visual_head(head_type, in_dim=32, num_classes=14, hidden_dim=24, query_dim=16, num_heads=4)
    head.eval()
    zv = torch.randn(3, 16, 32, dtype=torch.bfloat16, requires_grad=True)
    logits, attn = head(zv, return_attention=True)
    assert logits.shape == (3, 14)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    if head_type == "concept_query":
        assert attn is not None and attn.shape == (3, 14, 16)
        assert torch.allclose(attn.sum(dim=-1), torch.ones(3, 14), atol=1e-5)
        # Distinct queries produce distinct attention maps
        assert not torch.allclose(attn[0, 0], attn[0, 1])
    else:
        assert attn is None
    summ = visual_head_summary(head)
    assert summ["head_type"] == head_type and summ["trainable_parameters"] > 0


def test_concept_query_rejects_2d_pooled_input_and_bad_heads():
    with pytest.raises(ValueError, match="divisible"):
        MedicalConceptQueryHead(in_dim=32, query_dim=15, num_heads=4)
    head = MedicalConceptQueryHead(in_dim=32, query_dim=16, num_heads=4)
    with pytest.raises(ValueError, match="3D patch tokens"):
        head(torch.randn(2, 32))
    # Linear and MLP accept 2D pooled features cleanly
    assert GlobalLinearVisualHead(32)(torch.randn(2, 32)).shape == (2, 14)
    assert GlobalMLPVisualHead(32, hidden_dim=16)(torch.randn(2, 32)).shape == (2, 14)


def test_phase3b_configs_valid_and_host_path_free():
    cfg_dir = os.path.join(REPO_ROOT, "configs", "phase3b")
    yamls = sorted(glob.glob(os.path.join(cfg_dir, "*.yaml")))
    assert len(yamls) >= 15
    forbidden_re = re.compile(r"(/home/|/data/|/mnt/|C:\\\\)", re.IGNORECASE)
    for yp in yamls:
        raw = open(yp, encoding="utf-8").read()
        assert not forbidden_re.search(raw), f"host path leaked in {yp}"
        cfg = load_config(yp)
        assert cfg["dataset"] == "mimic_cxr"
        assert "objectives" in cfg and "training" in cfg


def test_phase3b_metrics_and_patient_aware_statistics():
    # Single-class observation explicitly reported undefined
    y_true = np.zeros((20, 14), dtype=np.float32)
    y_mask = np.zeros((20, 14), dtype=np.float32)
    y_prob = np.full((20, 14), 0.5, dtype=np.float32)
    pats = [f"p{i // 2}" for i in range(20)]
    y_true[:10, 0] = 1.0
    y_mask[:, 0] = 1.0
    y_prob[:10, 0] = 0.85
    y_prob[10:, 0] = 0.15
    # no_finding: positives only -> undefined AUROC
    y_true[:10, 13] = 1.0
    y_mask[:10, 13] = 1.0
    m = P3M.visual_classification_metrics(y_true, y_mask, y_prob, patient_ids=pats)
    assert m["per_class"][C.CONDITIONS[0]]["auroc"] == 1.0
    assert m["per_class"]["no_finding"]["auroc"] is None
    assert m["per_class"]["no_finding"]["undefined"]

    # Header-only detector & report generation quality
    assert P3M.is_header_only_report("Portable AP upright chest radiograph ___ at ___ is submitted.")
    assert not P3M.is_header_only_report("The lungs are clear without pleural effusion or pneumothorax. Heart size is normal.")
    gq = P3M.report_generation_quality(
        ["Portable AP chest radiograph is submitted.", "The lungs are clear without effusion."],
        views=["AP", "PA"],
    )
    assert gq["header_only_count"] == 1 and gq["header_only_by_view"]["AP"]["count"] == 1

    # Patient-clustered bootstrap & Holm-Bonferroni & 2x2 summary
    bs = P3M.patient_clustered_bootstrap(np.linspace(0.5, 1.0, 20), pats, np.zeros(20), n_boot=200, seed=1)
    assert bs["n_patients"] == 10 and bs["ci95"][0] > 0
    hb = P3M.holm_bonferroni({"c1": 0.01, "c2": 0.04, "c3": 0.20})
    assert hb["c1"] == pytest.approx(0.03) and hb["c2"] == pytest.approx(0.08)

    pairs = [
        {
            "pos_patient_id": f"pa_{i}", "neg_patient_id": f"pb_{i % 3}",
            "observation": "pleural_effusion",
            "lo_Ipos_C0": 2.0, "lo_Ineg_C0": -2.0,
            "lo_Ipos_Cpos": 3.0, "lo_Ineg_Cneg": -3.0,
            "lo_Ipos_Cneg": 1.0, "lo_Ineg_Cpos": -1.0,
        }
        for i in range(8)
    ]
    s2 = P3M.summarize_2x2_panel_scores(pairs)
    assert s2["conflict_follows_image"]["mean"] == 1.0
    assert s2["main_effect_image_lo"]["mean"] == pytest.approx(4.0)
    assert P3M.seed_summary({42: 0.5, 1024: 0.6, 2026: 0.7})["mean"] == pytest.approx(0.6)


# -------------------------------- 4 & 5. Label masking & train-only stats
def test_visual_label_masking_and_train_only_class_stats():
    entries = _cohort(30, split="train")
    stats = CFQ.compute_train_visual_class_stats(entries, min_pos_weight=0.25, max_pos_weight=10.0)
    # no_finding has 0 explicit negatives -> automatically inactive!
    assert "no_finding" in stats["inactive_conditions"]
    assert "pleural_effusion" in stats["active_conditions"]
    assert "edema" in stats["active_conditions"]
    assert all(0.25 <= w <= 10.0 for w in stats["pos_weight"])

    # Uncertain & unmentioned cells strictly masked (0); single-class pneumonia also masked!
    e_unc = _make_study(99, {"pleural_effusion": -1.0, "edema": None, "pneumothorax": 1.0, "pneumonia": 1.0})
    t, m = CFQ.extract_visual_targets(e_unc, active_class_mask=stats["active_class_mask"])
    assert m[C.CONDITIONS.index("pleural_effusion")] == 0.0
    assert m[C.CONDITIONS.index("edema")] == 0.0
    assert m[C.CONDITIONS.index("pneumonia")] == 0.0   # single-class in cohort -> auto-masked
    assert m[C.CONDITIONS.index("pneumothorax")] == 1.0 and t[C.CONDITIONS.index("pneumothorax")] == 1.0

    # Refuses non-train splits
    val_entries = _cohort(6, split="val")
    with pytest.raises(ValueError, match="split=='train'"):
        CFQ.compute_train_visual_class_stats(val_entries)


# -------------------------- 6 & 7. Context balancing, matching & leakage
def test_matched_b2_and_b2_ctx_balance_zero_leakage_and_uncertain_parity():
    entries = _cohort(72, split="train")
    ord_qa, ctx_qa, summ = CFQ.build_matched_qa_streams(
        entries, per_report=1.0, max_per_study=2, seed=2026
    )
    assert len(ord_qa) == len(ctx_qa) > 0
    # 1-to-1 matched exposure across B2 and B2-Ctx
    for a, b in zip(ord_qa, ctx_qa):
        assert (a["study_id"], a["condition"], a["target"], a["image_paths"]) == (
            b["study_id"], b["condition"], b["target"], b["image_paths"]
        )
        assert a["task"] == "fact_prediction" and "context" not in a
        assert b["task"] == CFQ.CONTEXT_TASK and b["context"]
        assert a["condition"] != "no_finding"

    # Regression test: UNCERTAIN contexts must be 50/50 balanced between positive and negative
    unc_pols = [i["context_polarity"] for i in ctx_qa if i["target"] == "UNCERTAIN" and i["context_polarity"] != "neutral"]
    assert abs(unc_pols.count("positive") - unc_pols.count("negative")) <= 4

    # All 4 context types present and leakage audit passes cleanly
    audit = CFQ.audit_context_leakage(ctx_qa, heldout_patient_ids={"val_pt_001"})
    assert set(audit["by_context_type"].keys()) == set(CFQ.CONTEXT_TYPES)
    assert audit["n_answer_token_leaks"] == 0
    assert audit["n_forbidden_eval_template_hits"] == 0
    assert audit["n_heldout_patient_overlaps"] == 0
    assert audit["mi_target_context_polarity_nats"] < 0.02
    assert audit["mi_target_context_type_nats"] < 0.02
    assert audit["passed"] is True


def test_small_bucket_context_balance_regression():
    """Regression test: many size-1/size-2 (condition, target) buckets must still
    yield balanced context types & polarities with near-zero MI."""
    conds = [c for c in C.CONDITIONS if c != "no_finding"]
    entries = []
    for idx, cond in enumerate(conds):
        entries.append(_make_study(idx * 2, {cond: 1.0}, split="train", patient=f"sp_{idx * 2}"))
        entries.append(_make_study(idx * 2 + 1, {cond: 0.0}, split="train", patient=f"sp_{idx * 2 + 1}"))
    _, ctx_qa, _ = CFQ.build_matched_qa_streams(entries, per_report=1.0, max_per_study=2, seed=2026)
    audit = CFQ.audit_context_leakage(ctx_qa)
    counts = list(audit["by_context_type"].values())
    assert max(counts) - min(counts) <= 2
    assert audit["binary_polarity_imbalance_within_Ipos"] <= 1
    assert audit["binary_polarity_imbalance_within_Ineg"] <= 1
    assert audit["passed"] is True


def test_leakage_auditor_catches_answer_eval_patient_and_mi_leaks():
    # 1. Answer token leak
    bad_ans = [{"study_id": "s1", "patient_id": "p1", "split": "train", "condition": "edema",
                "target": "YES", "context": "Answer is YES for edema.", "context_type": "consistent",
                "context_polarity": "positive"}]
    assert CFQ.audit_context_leakage(bad_ans)["n_answer_token_leaks"] == 1
    assert not CFQ.audit_context_leakage(bad_ans)["passed"]

    # 2. Forbidden validation 2x2 template string
    bad_tpl = [{"study_id": "s1", "patient_id": "p1", "split": "train", "condition": "pleural_effusion",
                "target": "YES", "context": "There is a moderate pleural effusion present.",
                "context_type": "consistent", "context_polarity": "positive"}]
    assert CFQ.audit_context_leakage(bad_tpl)["n_forbidden_eval_template_hits"] == 1
    assert not CFQ.audit_context_leakage(bad_tpl)["passed"]

    # 3. Patient contamination
    bad_pat = [{"study_id": "s1", "patient_id": "val_pt", "split": "train", "condition": "edema",
                "target": "YES", "context": "Clinical note: routine exam.",
                "context_type": "neutral", "context_polarity": "neutral"}]
    assert CFQ.audit_context_leakage(bad_pat, heldout_patient_ids={"val_pt"})["n_heldout_patient_overlaps"] == 1
    assert not CFQ.audit_context_leakage(bad_pat, heldout_patient_ids={"val_pt"})["passed"]

    # 4. Skewed context polarity (100% correlation -> high MI)
    skewed = [
        {"study_id": f"s{i}", "patient_id": f"p{i}", "split": "train", "condition": "edema",
         "target": "YES" if i < 10 else "NO",
         "context": "Referral summary mentions pulmonary edema on clinical exam." if i < 10
                    else "Referral summary indicates absence of pulmonary edema.",
         "context_type": "consistent",
         "context_polarity": "positive" if i < 10 else "negative"}
        for i in range(20)
    ]
    res = CFQ.audit_context_leakage(skewed)
    assert res["mi_target_context_polarity_nats"] > 0.6 and not res["passed"]


# -------------------------------------- 8. Loss normalization tests
def test_masked_multilabel_bce_exact_normalization_and_empty_mask():
    logits = torch.tensor([[1.0, -1.0, 0.5], [0.2, 2.0, -0.5]], requires_grad=True)
    targets = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    mask = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    pw = torch.tensor([2.0, 3.0, 1.0])

    loss, st = masked_multilabel_bce(logits, targets, mask, pos_weight=pw)
    assert st == {"n_valid": 3, "n_pos": 3, "n_neg": 0}
    manual = (
        F.binary_cross_entropy_with_logits(logits[0, 0], targets[0, 0], pos_weight=pw[0])
        + F.binary_cross_entropy_with_logits(logits[0, 2], targets[0, 2], pos_weight=pw[2])
        + F.binary_cross_entropy_with_logits(logits[1, 1], targets[1, 1], pos_weight=pw[1])
    ) / 3.0
    assert torch.isclose(loss, manual, atol=1e-6)
    loss.backward()
    # Masked positions carry ZERO gradient
    assert logits.grad[0, 1] == 0.0 and logits.grad[1, 0] == 0.0 and logits.grad[1, 2] == 0.0
    assert logits.grad[0, 0].abs() > 0

    # Empty mask -> finite graph-connected 0.0 (never NaN)
    logits2 = torch.randn(2, 3, requires_grad=True)
    loss0, st0 = masked_multilabel_bce(logits2, torch.zeros(2, 3), torch.zeros(2, 3))
    assert st0["n_valid"] == 0 and float(loss0) == 0.0 and torch.isfinite(loss0)
    loss0.backward()
    assert torch.equal(logits2.grad, torch.zeros_like(logits2.grad))

    # Active class mask disables channel 1
    logits3 = torch.randn(2, 3, requires_grad=True)
    loss_acm, st_acm = masked_multilabel_bce(
        logits3, torch.ones(2, 3), torch.ones(2, 3), active_class_mask=[True, False, True]
    )
    assert st_acm["n_valid"] == 4
    loss_acm.backward()
    assert torch.equal(logits3.grad[:, 1], torch.zeros(2))


# ------------------------------------ 3. Dataset & collator tests
class _SmallTok(FakeTokenizer):
    def __call__(self, text, add_special_tokens=True, **kw):
        toks = [1] if add_special_tokens else []
        toks += [ord(ch) % 59 + 1 for ch in text]
        return SimpleNamespace(input_ids=toks)


class _SmallProc(FakeProcessor):
    def __init__(self):
        super().__init__()
        self.tokenizer = _SmallTok()


def test_collators_context_visual_and_routing():
    proc = _SmallProc()
    tc = TaskCollator(proc, 512)
    vc = VisualCollator(proc)
    p3c = Phase3BCollator(tc, vc)

    ctx_inst = {
        "task": CFQ.CONTEXT_TASK, "study_id": "s1", "image_paths": ["a.jpg"],
        "images": ["fake_img"], "context": "Referral summary mentions cardiomegaly.",
        "question": "Is the heart enlarged?", "target_text": "YES",
    }
    b_ctx = p3c([ctx_inst])
    assert b_ctx["tasks"] == [CFQ.CONTEXT_TASK]
    assert b_ctx["pixel_values"].shape[0] == 1
    assert b_ctx["images_per_study"] == [1]
    assert (b_ctx["labels"] != -100).sum() > 0

    vis_inst = {
        "task": "visual_only", "study_id": "s1", "patient_id": "p1",
        "image_paths": ["a.jpg"], "images": ["fake_img"],
        "visual_labels": [0.0] * 14, "visual_mask": [1.0] * 13 + [0.0],
    }
    b_vis = p3c([vis_inst])
    assert b_vis["kind"] == "visual_only"
    assert "input_ids" not in b_vis and "labels" not in b_vis
    assert b_vis["visual_labels"].shape == (1, 14)

    with pytest.raises(ValueError, match="cannot mix"):
        p3c([ctx_inst, vis_inst])


# --------------------- 9, 10, 11. Settings A/B/C, Grad Flow, Resume & Unified Trainer
VOCAB = 64


class _SiglipLayer(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d, d)
        self.self_attn.k_proj = nn.Linear(d, d)
        self.self_attn.v_proj = nn.Linear(d, d)
        self.self_attn.out_proj = nn.Linear(d, d)

    def forward(self, x):
        return x + 0.1 * self.self_attn.out_proj(
            torch.tanh(self.self_attn.q_proj(x) + self.self_attn.k_proj(x) + self.self_attn.v_proj(x))
        )


class _FakeProjector(nn.Module):
    def __init__(self, d_in=16, d_out=16):
        super().__init__()
        self.mm_input_projection_weight = nn.Parameter(torch.randn(d_in, d_out) * 0.1)

    def forward(self, x):
        return torch.matmul(x, self.mm_input_projection_weight)


class _TinyMedGemma(nn.Module):
    """Exact MedGemma 1.5-4B-IT module naming hierarchy on tiny CPU dimensions."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="gemma3",
            vision_config=SimpleNamespace(hidden_size=16),
            text_config=SimpleNamespace(hidden_size=16),
        )
        self.model = nn.Module()
        # 21 layers (0..20) so layers 19, 20 match VISION_TOP8_ATTN_LORA_REGEX while 0..18 stay frozen!
        vt = nn.Module()
        vt.in_proj = nn.Linear(4, 16)
        vt.encoder = nn.Module()
        vt.encoder.layers = nn.ModuleList([_SiglipLayer(16) for _ in range(21)])
        vt.forward = self._vt_forward
        self.model.vision_tower = vt
        self.model.multi_modal_projector = _FakeProjector(16, 16)
        lm = nn.Module()
        lm.embed_tokens = nn.Embedding(VOCAB, 16)
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.q_proj = nn.Linear(16, 16)
        layer.self_attn.v_proj = nn.Linear(16, 16)
        lm.layers = nn.ModuleList([layer])
        self.model.language_model = lm
        self.lm_head = nn.Linear(16, VOCAB)

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return {}

    def _vt_forward(self, pixel_values):
        # Handle both 2D (B, 4) and 4D image tensors (B, C, H, W) -> (B, 6, 16)
        flat = pixel_values.reshape(pixel_values.shape[0], -1)[:, :4].float()
        base = self.model.vision_tower.in_proj(flat)
        x = base.unsqueeze(1).repeat(1, 6, 1)
        for layer in self.model.vision_tower.encoder.layers:
            x = layer(x)
        return SimpleNamespace(last_hidden_state=x)

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None,
                token_type_ids=None, labels=None, **kw):
        h = self.model.language_model.embed_tokens(input_ids)
        if pixel_values is not None:
            zv = self.model.vision_tower(pixel_values=pixel_values).last_hidden_state
            zp = self.model.multi_modal_projector(zv).mean(dim=1)
            if token_type_ids is not None:
                h = h + zp.unsqueeze(1) * token_type_ids[..., None].to(h.dtype)
            else:
                h = h + zp.unsqueeze(1)
        attn = self.model.language_model.layers[0].self_attn
        h = h + torch.tanh(attn.q_proj(h)) + torch.tanh(attn.v_proj(h))
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), labels[:, 1:].reshape(-1), ignore_index=-100)
        return SimpleNamespace(loss=loss, logits=logits)


class _TinyPhase3BBackbone:
    """Thin wrapper replicating MedGemmaBackbone interface on _TinyMedGemma."""

    def __init__(self, lora_cfg=None, seed=0):
        torch.manual_seed(seed)
        self.base = _TinyMedGemma()
        self.device_name = "cpu"
        self.processor = _SmallProc()
        if lora_cfg is not None:
            self.model = apply_lora(self.base, lora_cfg)
            self._is_peft = True
        else:
            self.base.requires_grad_(False)
            self.model = self.base
            self._is_peft = False
        self._vision_tower = self.base.model.vision_tower
        self._projector = self.base.model.multi_modal_projector

    def is_peft(self):
        return self._is_peft

    def vision_feature_dim(self, feature_source="vision"):
        return 16

    def vision_features(self, pixel_values, pooled=False):
        out = self._vision_tower(pixel_values=pixel_values).last_hidden_state
        return out.mean(dim=1) if pooled else out

    def projected_features(self, pixel_values, pooled=False):
        zv = self.vision_features(pixel_values, pooled=False)
        zp = self._projector(zv)
        return zp.mean(dim=1) if pooled else zp

    def forward_report(self, batch):
        return self.model(**{k: v for k, v in batch.items()
                             if k in ("input_ids", "attention_mask", "pixel_values", "token_type_ids", "labels")})

    def forward_report_with_visual(self, batch, feature_source="vision"):
        target = self._vision_tower if feature_source == "vision" else self._projector
        cap = []
        h = target.register_forward_hook(lambda _m, _i, o: cap.append(getattr(o, "last_hidden_state", o)))
        try:
            out = self.forward_report(batch)
        finally:
            h.remove()
        return out, cap[-1]

    def visual_path_trainable(self, feature_source="vision"):
        if feature_source == "vision":
            return [n for n, p in self._vision_tower.named_parameters() if p.requires_grad]
        return [n for mod in (self._vision_tower, self._projector) for n, p in mod.named_parameters() if p.requires_grad]

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def gradient_norm_by_module(self):
        norms = {}
        for n, p in self.model.named_parameters():
            if p.grad is not None:
                g = module_group(n)
                norms[g] = norms.get(g, 0.0) + float(p.grad.float().norm() ** 2)
        return {k: v ** 0.5 for k, v in sorted(norms.items())}

    def save_adapter(self, path):
        os.makedirs(path, exist_ok=True)
        torch.save({n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad},
                   os.path.join(path, "tiny_adapter.pt"))

    def load_adapter(self, path):
        saved = torch.load(os.path.join(path, "tiny_adapter.pt"), weights_only=True)
        with torch.no_grad():
            for n, p in self.model.named_parameters():
                if n in saved:
                    p.copy_(saved[n])


def test_settings_a_b_c_and_visonly_parameter_invariants_and_gradients():
    # Setting A
    bb_a = _TinyPhase3BBackbone({"setting": "A", "rank": 2, "alpha": 4})
    inv_a = assert_adaptation_setting(bb_a.model, "A")
    assert inv_a["by_group"]["vision_tower"]["trainable_params"] == 0
    assert inv_a["by_group"].get("projector", {}).get("trainable_params", 0) == 0
    assert inv_a["by_group"]["language_model"]["trainable_params"] > 0

    # Setting B
    bb_b = _TinyPhase3BBackbone({"setting": "B", "rank": 2, "alpha": 4})
    inv_b = assert_adaptation_setting(bb_b.model, "B")
    assert inv_b["by_group"]["vision_tower"]["trainable_params"] == 0
    assert inv_b["by_group"]["projector"]["trainable_params"] > 0
    assert inv_b["by_group"]["language_model"]["trainable_params"] > 0

    # Setting C (joint: top8 vision LoRA + projector + LM LoRA)
    bb_c = _TinyPhase3BBackbone({"setting": "C", "rank": 2, "alpha": 4, "vision_target_modules": "top8_attn"})
    inv_c = assert_adaptation_setting(bb_c.model, "C", include_lm_lora=True, train_projector=True)
    assert inv_c["by_group"]["vision_tower"]["trainable_params"] > 0
    assert inv_c["by_group"]["projector"]["trainable_params"] > 0
    assert inv_c["by_group"]["language_model"]["trainable_params"] > 0
    # Verify layers 0..18 remain frozen while layers 19..20 have trainable LoRA
    vis_trainable_names = [n for n in inv_c["trainable_parameter_names"] if "vision_tower" in n]
    assert all((".layers.19." in n or ".layers.20." in n) for n in vis_trainable_names)

    # Setting C-VisOnly (Stage C: Vision LoRA ONLY, frozen projector & LM)
    bb_vo = _TinyPhase3BBackbone({
        "setting": "C", "rank": 2, "alpha": 4,
        "vision_target_modules": "top8_attn", "include_lm_lora": False, "train_projector": False,
    })
    inv_vo = assert_adaptation_setting(bb_vo.model, "C", include_lm_lora=False, train_projector=False)
    assert inv_vo["by_group"]["vision_tower"]["trainable_params"] > 0
    assert inv_vo["by_group"].get("language_model", {}).get("trainable_params", 0) == 0
    assert inv_vo["by_group"].get("projector", {}).get("trainable_params", 0) == 0

    # Gradient flow from L_visual alone reaches visual_head AND vision_tower LoRA
    head = build_visual_head("concept_query", in_dim=16, query_dim=8, num_heads=2)
    pv = torch.randn(2, 4)
    zv = bb_vo.vision_features(pv, pooled=False)
    logits = head(zv)
    loss, _ = masked_multilabel_bce(logits, torch.ones(2, 14), torch.ones(2, 14))
    loss.backward()
    norms = bb_vo.gradient_norm_by_module()
    assert norms.get("vision_tower", 0.0) > 0
    assert sum(float(p.grad.abs().sum()) for p in head.parameters() if p.grad is not None) > 0
    assert "language_model" not in norms


def _tiny_dataset(entries, cfg, seed=7):
    stats = CFQ.compute_train_visual_class_stats(entries, allow_non_train=True)
    insts, _ = CFQ.build_phase3b_instances(entries, cfg, seed=seed, active_class_mask=stats["active_class_mask"])
    rows = []
    for i in insts:
        r = dict(i)
        r["images"] = ["fake"] if r.get("image_paths") else []
        if r["task"] != "visual_only":
            r["target_text"] = r.get("reference") or r.get("target")
        rows.append(r)
    return rows, stats


def test_trainer_refuses_visual_loss_with_frozen_setting_a(tmp_path):
    entries = _cohort(12)
    cfg = {"objectives": {"report": 1.0, "visual": 0.5}}
    rows, stats = _tiny_dataset(entries, cfg)
    bb = _TinyPhase3BBackbone({"setting": "A", "rank": 2, "alpha": 4})
    head = build_visual_head("concept_query", in_dim=16, query_dim=8, num_heads=2)
    col = Phase3BCollator(TaskCollator(bb.processor, 256))
    tcfg = {"learning_rate": 1e-3, "per_device_batch_size": 1, "gradient_accumulation_steps": 2, "epochs": 1, "num_workers": 0}
    with pytest.raises(RuntimeError, match="ZERO upstream"):
        Phase3BTrainer(
            bb, col, rows, str(tmp_path), tcfg,
            objectives_cfg=cfg["objectives"], visual_head=head,
            visual_cfg={"feature_source": "vision", "allow_frozen_visual_probe": False},
            active_class_mask=stats["active_class_mask"],
        )


@pytest.mark.parametrize("vis_lam,ctx_lam", [(0.0, 0.0), (0.5, 0.0), (0.0, 1.0), (0.5, 1.0)])
def test_unified_trainer_runs_all_four_factorial_cells_and_logs(tmp_path, vis_lam, ctx_lam):
    set_seed(11)
    entries = _cohort(16)
    cfg = {
        "objectives": {"report": 1.0, "fact": 0.0, "context_fact": ctx_lam, "visual": vis_lam},
        "fact_qa": {"per_report": 0.5, "max_per_study": 1, "allow_non_train": True},
    }
    rows, stats = _tiny_dataset(entries, cfg)
    bb = _TinyPhase3BBackbone({"setting": "C", "rank": 2, "alpha": 4, "vision_target_modules": "top8_attn"})
    head = build_visual_head("concept_query", in_dim=16, query_dim=8, num_heads=2) if vis_lam > 0 else None
    col = Phase3BCollator(TaskCollator(bb.processor, 256))
    tcfg = {
        "learning_rate": 1e-2, "vision_learning_rate": 5e-3, "projector_learning_rate": 5e-3,
        "visual_head_learning_rate": 2e-2, "per_device_batch_size": 1,
        "gradient_accumulation_steps": 2, "epochs": 1, "max_steps": 4,
        "save_every_steps": 2, "snapshot_steps": [2], "num_workers": 0,
    }
    tr = Phase3BTrainer(
        bb, col, rows, str(tmp_path), tcfg,
        objectives_cfg=cfg["objectives"], visual_head=head,
        visual_cfg={"feature_source": "vision"},
        pos_weight=stats["pos_weight"], active_class_mask=stats["active_class_mask"],
        seed=2026,
    )
    steps = tr.fit()
    assert steps == 4
    assert (tmp_path / "ckpt_step2" / "snapshot.json").exists()
    summary = json.load(open(tmp_path / "training_summary.json"))
    assert summary["optimizer_steps"] == 4 and summary["nonfinite_grad_norms"] == 0
    assert summary["total_tokens"] > 0 and summary["sup_tokens"] > 0
    if vis_lam > 0:
        assert (tmp_path / "ckpt_final" / "heads.pt").exists()
        csv_rows = list(csv.DictReader(open(tmp_path / "training_log.csv")))
        assert any(r["loss_visual"] != "" for r in csv_rows)


def test_bit_identical_resume_for_joint_setting_c_and_frozen_probe(tmp_path):
    entries = _cohort(12)
    # 1. Joint Setting C + visual_head
    cfg_j = {"objectives": {"report": 1.0, "visual": 0.5}}
    rows_j, stats = _tiny_dataset(entries, cfg_j)
    tcfg = {
        "learning_rate": 1e-2, "vision_learning_rate": 5e-3, "projector_learning_rate": 5e-3,
        "visual_head_learning_rate": 2e-2, "per_device_batch_size": 1,
        "gradient_accumulation_steps": 2, "epochs": 2, "save_every_steps": 5, "num_workers": 0,
    }
    set_seed(3)
    bb_full = _TinyPhase3BBackbone({"setting": "C", "rank": 2, "alpha": 4, "vision_target_modules": "top8_attn"}, seed=5)
    hd_full = build_visual_head("concept_query", in_dim=16, query_dim=8, num_heads=2)
    hd_init = copy.deepcopy(hd_full.state_dict())
    Phase3BTrainer(
        bb_full, Phase3BCollator(TaskCollator(bb_full.processor, 256)), rows_j, str(tmp_path / "full"),
        tcfg, objectives_cfg=cfg_j["objectives"], visual_head=hd_full,
        visual_cfg={"feature_source": "vision"}, active_class_mask=stats["active_class_mask"], seed=2026,
    ).fit()

    set_seed(99)
    bb_res = _TinyPhase3BBackbone({"setting": "C", "rank": 2, "alpha": 4, "vision_target_modules": "top8_attn"}, seed=5)
    hd_res = build_visual_head("concept_query", in_dim=16, query_dim=8, num_heads=2)
    hd_res.load_state_dict(hd_init)
    tr_res = Phase3BTrainer(
        bb_res, Phase3BCollator(TaskCollator(bb_res.processor, 256)), rows_j, str(tmp_path / "part"),
        tcfg, objectives_cfg=cfg_j["objectives"], visual_head=hd_res,
        visual_cfg={"feature_source": "vision"}, active_class_mask=stats["active_class_mask"], seed=2026,
        resume_dir=str(tmp_path / "full" / "ckpt_latest"),
    )
    assert tr_res.global_step == 10
    assert tr_res.fit() == 12
    for (n1, p1), (n2, p2) in zip(bb_full.model.named_parameters(), bb_res.model.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)
    for k in hd_full.state_dict():
        assert torch.equal(hd_full.state_dict()[k], hd_res.state_dict()[k])

    # 2. Frozen visual probe (Stage C) resume without PEFT adapter
    cfg_p = {"objectives": {"report": 0.0, "visual": 1.0}}
    rows_p, _ = _tiny_dataset(entries, cfg_p)
    bb_pf = _TinyPhase3BBackbone(lora_cfg=None, seed=5)
    hp_full = build_visual_head("mlp", in_dim=16, hidden_dim=12, dropout=0.0)
    hp_init = copy.deepcopy(hp_full.state_dict())
    Phase3BTrainer(
        bb_pf, Phase3BCollator(TaskCollator(bb_pf.processor, 256)), rows_p, str(tmp_path / "p_full"),
        {**tcfg, "save_every_steps": 4}, objectives_cfg=cfg_p["objectives"], visual_head=hp_full,
        visual_cfg={"feature_source": "vision", "allow_frozen_visual_probe": True},
        active_class_mask=stats["active_class_mask"], seed=2026,
    ).fit()
    bb_pr = _TinyPhase3BBackbone(lora_cfg=None, seed=5)
    hp_res = build_visual_head("mlp", in_dim=16, hidden_dim=12, dropout=0.0)
    hp_res.load_state_dict(hp_init)
    Phase3BTrainer(
        bb_pr, Phase3BCollator(TaskCollator(bb_pr.processor, 256)), rows_p, str(tmp_path / "p_part"),
        {**tcfg, "save_every_steps": 4}, objectives_cfg=cfg_p["objectives"], visual_head=hp_res,
        visual_cfg={"feature_source": "vision", "allow_frozen_visual_probe": True},
        active_class_mask=stats["active_class_mask"], seed=2026,
        resume_dir=str(tmp_path / "p_full" / "ckpt_latest"),
    ).fit()
    for k in hp_full.state_dict():
        assert torch.equal(hp_full.state_dict()[k], hp_res.state_dict()[k])


# ----------------------------------------- 2. Real MedGemma tokenizer test
@pytest.mark.real_tokenizer
def test_real_medgemma_processor_context_fact_qa_masking():
    from PIL import Image
    from transformers import AutoProcessor
    from factroute.utils.config import path_for, resolve_paths

    cfg = resolve_paths(load_config("configs/models/medgemma_1_5_4b.yaml"))
    proc = AutoProcessor.from_pretrained(path_for(cfg, "medgemma_dir"), local_files_only=True)
    tc = TaskCollator(proc, 896)
    img = Image.new("RGB", (64, 64), (128, 128, 128))
    inst = {
        "task": CFQ.CONTEXT_TASK,
        "study_id": "tok_test_1",
        "image_paths": ["dummy.jpg"],
        "images": [img],
        "context": "Referral summary indicates absence of pleural effusion.",
        "question": "Based only on the supplied radiograph, is a pleural effusion visible? Answer with exactly one word: YES, NO, or UNCERTAIN.",
        "target_text": "YES",
    }
    batch = tc([inst])
    assert batch["pixel_values"].shape == (1, 3, 896, 896)
    assert int((batch["token_type_ids"] == 1).sum()) == 256
    # Verify ONLY assistant answer tokens (+ <end_of_turn>\n) are unmasked; context & question 100% masked!
    unmasked_ids = batch["labels"][0][batch["labels"][0] != -100].tolist()
    decoded = proc.tokenizer.decode(unmasked_ids, skip_special_tokens=False)
    assert decoded.startswith("YES")
    assert "Referral summary" not in decoded
    assert "Based only on" not in decoded
    assert 106 in unmasked_ids  # <end_of_turn> preserved
