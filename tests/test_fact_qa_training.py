"""Generative fact supervision (task D): standardized questions, the class-
balanced interleaved sampler, the text-only leakage guard, the fact-QA loss and
ISOLATED gradient flow through a LoRA-injected stand-in that uses the real
target regex (each objective backwarded on its own, as the task document
requires)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, inject_adapter_in_model
import pytest

from conftest import make_entry, SimpleNamespace, FakeProcessor, FakeTokenizer
from factroute import constants as C
from factroute.data import fact_qa as FQ
from factroute.data import label_semantics as LS
from factroute.data.pair_builder import (build_instances, fact_question, FACT_QUESTIONS,
                                         FACT_QA_PREFIX, FACT_QA_SUFFIX, TEXT_ONLY_INSTRUCTION)
from factroute.data.task_dataset import TaskDataset
from factroute.data.collator import TaskCollator
from factroute.losses.fact_qa_loss import fact_qa_loss
from factroute.losses.report_loss import report_loss
from factroute.models.lora import LM_LORA_TARGET_REGEX, assert_vision_frozen
from factroute.models.medgemma import module_group

PNEU, EFF, EDE = "pneumonia", "pleural_effusion", "edema"


def study(i, explicit, report="Lungs are clear. No acute abnormality."):
    stored = {c: (0.0 if v is None else v) for c, v in explicit.items()}
    return make_entry(patient=f"p{i}", study=f"s{i:03d}", labels=stored,
                      explicit_labels=dict(explicit),
                      report={"findings": report, "impression": ""})


def cohort():
    """30 pneumonia-positive, 20 explicit-negative, 10 uncertain studies; a few
    carry extra eligible observations."""
    out = []
    for i in range(30):
        extra = {EFF: 1.0, EDE: 0.0} if i % 10 == 0 else {}
        out.append(study(i, {PNEU: 1.0, **extra}))
    for i in range(30, 50):
        out.append(study(i, {PNEU: 0.0}))
    for i in range(50, 60):
        out.append(study(i, {PNEU: -1.0}))
    return out


# ------------------------------------------------------------ questions
def test_standard_questions_cover_every_observation_and_leak_nothing():
    assert set(FACT_QUESTIONS) == set(C.CONDITIONS)
    for obs in C.CONDITIONS:
        q = fact_question(obs)
        assert q.startswith(FACT_QA_PREFIX) and q.endswith(FACT_QA_SUFFIX)
        assert all(w in q for w in ("YES", "NO", "UNCERTAIN"))
        assert "_" not in q                                        # no raw snake_case keys
    pos = build_instances([study(1, {PNEU: 1.0})], "fact_prediction")[0]
    neg = build_instances([study(2, {PNEU: 0.0})], "fact_prediction")[0]
    assert pos["question"] == neg["question"] == fact_question(PNEU)
    assert (pos["target"], neg["target"]) == ("YES", "NO")


def test_only_eligible_cells_become_qa_instances():
    e = study(1, {PNEU: 1.0, EFF: 0.0, EDE: -1.0, "fracture": None})
    inst = {i["condition"]: i for i in FQ.build_fact_qa_instances([e])}
    assert {k: v["target"] for k, v in inst.items()} == {PNEU: "YES", EFF: "NO", EDE: "UNCERTAIN"}
    assert all(i["task"] == "fact_prediction" for i in inst.values())
    merged = make_entry(study="m", labels={PNEU: 0.0})             # stored zero, no source
    assert FQ.build_fact_qa_instances([merged]) == []              # nothing to teach: not an error
    conflict = make_entry(study="c", labels={PNEU: 1.0}, explicit_labels={PNEU: 0.0})
    assert FQ.build_fact_qa_instances([conflict]) == []


# ------------------------------------------------------------- sampler
def test_quotas_split_equally_and_redistribute_shortfalls():
    q = FQ._quotas({"YES": 100, "NO": 50, "UNCERTAIN": 10}, 150)
    assert q == {"YES": 90, "NO": 50, "UNCERTAIN": 10}
    assert sum(FQ._quotas({"YES": 4, "NO": 4, "UNCERTAIN": 4}, 100).values()) == 12
    assert FQ._quotas({"YES": 5, "NO": 5, "UNCERTAIN": 5}, 2) == {"NO": 1, "UNCERTAIN": 1, "YES": 0}
    assert FQ._quotas({"YES": 0, "NO": 0, "UNCERTAIN": 0}, 10) == {"NO": 0, "UNCERTAIN": 0, "YES": 0}


def test_interleave_is_deterministic_balanced_capped_and_order_free():
    entries = cohort()
    reports = build_instances(entries, "report_sft")
    qa = FQ.build_fact_qa_instances(entries)
    a, sa = FQ.interleave(reports, qa, per_report=1.0, max_per_study=2, seed=7)
    b, sb = FQ.interleave(reports, qa, per_report=1.0, max_per_study=2, seed=7)
    rev, _ = FQ.interleave(reports[::-1], qa[::-1], per_report=1.0, max_per_study=2, seed=7)
    assert a == b == rev                                               # pure function of its inputs
    other, _ = FQ.interleave(reports, qa, per_report=1.0, max_per_study=2, seed=8)
    assert [i["study_id"] for i in a] != [i["study_id"] for i in other]
    picked = [i for i in a if i["task"] == "fact_prediction"]
    assert len([i for i in a if i["task"] == "report_sft"]) == 60      # every report is kept
    assert sa["n_fact_qa"] == len(picked)                              # <= 60: labels / cap bound it
    assert sa["available_by_class"] == {"YES": 33, "NO": 23, "UNCERTAIN": 10}
    # balanced as far as the labels allow: UNCERTAIN has only 10; the other two
    # classes absorb the shortfall (quotas YES 27 / NO 23 / UNCERTAIN 10 = 60)
    assert sa["quota_by_class"] == {"YES": 27, "NO": 23, "UNCERTAIN": 10}
    assert sa["sampled_by_class"]["UNCERTAIN"] == 10
    assert sa["sampled_by_class"]["YES"] == 27
    assert sa["sampled_by_class"]["NO"] <= 23                      # capped per study
    assert sa["n_fact_qa"] == sum(sa["sampled_by_class"].values())
    per_study = {}
    for i in picked:
        per_study[i["study_id"]] = per_study.get(i["study_id"], 0) + 1
    assert max(per_study.values()) <= 2                                # capped per study
    assert FQ.exposure_report(a)["fact_qa_by_answer"] == sa["sampled_by_class"]
    tiny, st = FQ.interleave(reports[:5], qa, per_report=0.5, max_per_study=1, seed=7)
    assert st["n_fact_qa"] == 2 and st["fact_qa_fraction_of_instances"] == round(2 / 7, 4)


def test_b7_draws_the_same_qa_sample_as_b2():
    entries = cohort()
    qa = FQ.build_fact_qa_instances(entries)
    b2, _ = FQ.interleave(build_instances(entries, "report_sft"), qa, 1.0, 2, seed=7)
    b7, _ = FQ.sample_balanced(qa, len(entries), np_rng(7), max_per_study=2)
    key = lambda i: (i["study_id"], i["condition"])                   # noqa: E731
    assert sorted([i for i in b2 if i["task"] == "fact_prediction"], key=key) == sorted(b7, key=key)


def np_rng(seed):
    import numpy as np
    return np.random.default_rng(seed)


# ---------------------------------------------------- text-only leakage guard
def test_text_only_instances_carry_no_image_and_no_finding_information():
    e = study(1, {PNEU: 1.0}, report="There is a large pneumonia.")
    (inst,) = build_instances([e], "text_only")
    assert inst["image_paths"] == [] and inst["instruction"] == TEXT_ONLY_INSTRUCTION
    assert "pneumonia" not in inst["instruction"].lower()
    row = TaskDataset([inst])[0]
    assert row["images"] == []
    batch = TaskCollator(FakeProcessor(), 64)([{**inst, "target_text": inst["reference"]}])
    assert "pixel_values" not in batch and batch["tasks"] == ["text_only"]
    assert batch["labels"].ne(-100).sum() > 0


# ------------------------------------------------------------- loss
def test_fact_qa_loss_equals_report_loss_and_handles_an_empty_mask():
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 11)
    labels = torch.tensor([[-100, -100, 3, 4, -100, -100], [-100, 1, 2, 5, 6, -100]])
    loss, n = fact_qa_loss(logits, labels)
    assert n == 6 and torch.isclose(loss, report_loss(logits, labels))
    empty, n0 = fact_qa_loss(logits, torch.full((2, 6), -100))
    assert n0 == 0 and float(empty) == 0.0 and torch.isfinite(empty)
    with pytest.raises(ValueError):
        fact_qa_loss(logits, labels[:, :4])


# ------------------------------------------------- isolated gradient flow
VOCAB = 64


class SmallTokenizer(FakeTokenizer):
    """Character codes kept inside TinyVLM's vocabulary (pad = 0)."""

    def __call__(self, text, add_special_tokens=True, **kw):
        toks = [1] if add_special_tokens else []
        toks += [ord(ch) % 59 + 1 for ch in text]
        return SimpleNamespace(input_ids=toks)


class SmallVocabProcessor(FakeProcessor):
    def __init__(self):
        super().__init__()
        self.tokenizer = SmallTokenizer()


class TinyVLM(nn.Module):
    """Stand-in with the real module NAMES; image tokens receive the projected
    vision feature so the vision path exists but is frozen under setting A."""

    def __init__(self):
        super().__init__()
        self.vision_tower = nn.Module()
        self.vision_tower.q_proj = nn.Linear(4, 8)            # must NOT receive LoRA
        self.multi_modal_projector = nn.Linear(8, 8)
        self.language_model = nn.Module()
        self.language_model.embed_tokens = nn.Embedding(VOCAB, 8)
        attn = nn.Module()
        attn.q_proj = nn.Linear(8, 8)
        attn.v_proj = nn.Linear(8, 8)
        layer = nn.Module()
        layer.self_attn = attn
        self.language_model.layers = nn.ModuleList([layer])
        self.lm_head = nn.Linear(8, VOCAB)

    def forward(self, input_ids, attention_mask=None, pixel_values=None, token_type_ids=None,
                labels=None, **kw):
        h = self.language_model.embed_tokens(input_ids)
        if pixel_values is not None:
            img = self.multi_modal_projector(self.vision_tower.q_proj(pixel_values)).mean(0)
            h = h + img * token_type_ids[..., None].to(h.dtype)
        attn = self.language_model.layers[0].self_attn
        h = h + torch.tanh(attn.q_proj(h)) + torch.tanh(attn.v_proj(h))
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), labels[:, 1:].reshape(-1),
                                   ignore_index=-100)
        return SimpleNamespace(loss=loss, logits=logits)


class Backbone:
    def __init__(self):
        self.model = TinyVLM()
        self.model = inject_adapter_in_model(
            LoraConfig(r=2, lora_alpha=4, lora_dropout=0.0, target_modules=LM_LORA_TARGET_REGEX,
                       bias="none"), self.model)
        for n, p in self.model.named_parameters():
            p.requires_grad_("lora_" in n)                  # setting A: LM LoRA only
        self.device_name = "cpu"

    def forward_report(self, batch):
        return self.model(**{k: v for k, v in batch.items() if torch.is_tensor(v)})

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def gradient_norm_by_module(self):
        norms = {}
        for n, p in self.model.named_parameters():
            if p.grad is not None:
                g = module_group(n)
                norms[g] = norms.get(g, 0.0) + float(p.grad.float().norm() ** 2)
        return {k: round(v ** 0.5, 6) for k, v in sorted(norms.items())}


def _isolated_backward(task):
    """One objective alone: first backward (LoRA B = 0 at initialisation, so only
    the B side can carry a gradient), one plain step, second backward (A and B)."""
    bb = Backbone()
    assert_vision_frozen(bb.model)
    names = [n for n, _ in bb.model.named_parameters()]
    assert not any("vision_tower" in n and "lora_" in n for n in names)   # regex spared the tower
    e = study(1, {PNEU: 1.0}, report="There is a large pneumonia.")
    inst = build_instances([e], task)[0]
    inst["target_text"] = inst.get("reference") or inst.get("target")
    batch = TaskCollator(SmallVocabProcessor(), 64)([inst])
    out = bb.forward_report(batch)
    assert torch.isfinite(out.loss)                              # finite with eligible supervision
    out.loss.backward()
    trainable = {n: p for n, p in bb.model.named_parameters() if p.requires_grad}
    assert trainable and all("language_model" in n for n in trainable)
    frozen = [p for p in bb.model.parameters() if not p.requires_grad]
    assert all(p.grad is None for p in frozen)                    # nothing flows into frozen weights
    for n, p in trainable.items():
        assert p.grad is not None
        if "lora_B" in n:
            assert p.grad.abs().sum() > 0                        # output side: gradient at step 0
    with torch.no_grad():
        for p in trainable.values():
            p -= 0.1 * p.grad
    for p in trainable.values():
        p.grad = None
    bb.forward_report(batch).loss.backward()
    for n, p in trainable.items():
        if "lora_A" in n:
            assert p.grad is not None and p.grad.abs().sum() > 0  # input side: after one step
    return bb, trainable


@pytest.mark.parametrize("task", ["report_sft", "fact_prediction", "text_only"])
def test_each_objective_alone_reaches_the_lm_lora_and_nothing_frozen(task):
    bb, trainable = _isolated_backward(task)
    groups = bb.gradient_norm_by_module()
    assert set(groups) == {"language_model"} and groups["language_model"] > 0
    assert len(trainable) == 4                                     # q_proj + v_proj: A and B each


def test_no_eligible_label_makes_no_instance_and_an_empty_loss_is_finite():
    bb = Backbone()
    e = make_entry(study="blank", labels={c: 0.0 for c in C.CONDITIONS})    # nothing eligible
    assert FQ.build_fact_qa_instances([e]) == []
    logits = torch.randn(1, 4, VOCAB, requires_grad=True)
    loss, n = fact_qa_loss(logits, torch.full((1, 4), -100))
    assert n == 0 and torch.isfinite(loss)
    loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits.grad))
