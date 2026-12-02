"""Generative verification (B4), shared-backbone alignment (B3) and the
fixed-weight multitask streams (B5): which targets the label sources justify,
stratum balance, the statement vocabulary and its truth rules, the rectangular
InfoNCE, and every stream running through the Trainer on CPU stand-ins."""
import json
import os

import pytest
import torch
import torch.nn.functional as F

from conftest import make_entry, SimpleNamespace
from factroute import constants as C
from factroute.data import label_semantics as LS
from factroute.data import alignment as AL
from factroute.data import fact_qa as FQ
from factroute.data import streams as ST
from factroute.data.verification import (label_verification_instances, shortcut_audit,
                                         REASON_HEDGED, REASON_NO_EVIDENCE)
from factroute.data.task_dataset import StreamDataset
from factroute.data.collator import StreamCollator, AlignCollator
from factroute.losses.alignment_loss import info_nce_loss
from factroute.training.objectives import align_objective
from factroute.training.trainer import Trainer

PNEU, EFF, EDE, FRA = "pneumonia", "pleural_effusion", "edema", "fracture"


def study(sid, patient, explicit, split="train"):
    stored = {c: (0.0 if v is None else v) for c, v in explicit.items()}
    e = make_entry(split=split, patient=patient, study=sid, labels=stored,
                   explicit_labels=dict(explicit))
    e.image_paths = [f"{sid}.png"]
    return e


# ------------------------------------------------------------------ B4
def test_verification_targets_follow_the_label_sources():
    e = study("s", "p", {PNEU: 1.0, EFF: 0.0, EDE: -1.0, FRA: None})
    inst = label_verification_instances([e])
    by = {}
    for i in inst:
        by.setdefault(i["entity"], []).append(i)
    assert {k: sorted(i["target"] for i in v) for k, v in by.items()} == {
        PNEU: ["CONTRADICTED", "INSUFFICIENT", "SUPPORTED"],
        EFF: ["CONTRADICTED", "INSUFFICIENT", "SUPPORTED"],
        EDE: ["INSUFFICIENT", "INSUFFICIENT"]}
    assert FRA not in by                              # absent from the reference: never contradicted
    pneu = {i["claim_polarity"]: i for i in by[PNEU]}
    assert pneu["present"]["target"] == "SUPPORTED" and pneu["absent"]["target"] == "CONTRADICTED"
    assert pneu["present"]["verdict_reason"] == "explicit_positive"
    assert pneu["historical_change"]["target"] == "INSUFFICIENT"
    assert pneu["historical_change"]["verdict_reason"] == REASON_NO_EVIDENCE
    assert "prior examination" in pneu["historical_change"]["claim"]
    eff = {i["claim_polarity"]: i for i in by[EFF]}
    assert eff["present"]["target"] == "CONTRADICTED" and eff["absent"]["target"] == "SUPPORTED"
    assert all(i["verdict_reason"] == REASON_HEDGED for i in by[EDE])
    assert all(i["task"] == "verification" and i["label_source"] for i in inst)
    assert all("laterality" not in i["stratum"] for i in inst)   # no laterality claims exist


def test_verification_text_alone_does_not_reveal_the_verdict():
    """Every claim text appears with both SUPPORTED and CONTRADICTED targets when
    both label polarities exist, so a text-only verifier sits at chance."""
    entries = [study(f"p{i}", f"pp{i}", {PNEU: 1.0}) for i in range(10)]
    entries += [study(f"n{i}", f"qn{i}", {PNEU: 0.0}) for i in range(10)]
    inst = label_verification_instances(entries)
    audit = shortcut_audit(inst)
    # SUPPORTED and CONTRADICTED are balanced per claim text; INSUFFICIENT
    # (historical / hedged) claim texts are unique, so they are readable
    assert audit["ceiling_definite_claims"] == 0.5                # only the image decides these
    assert audit["ceiling_evidence_unavailable_claims"] == 1.0     # text-decidable by design
    assert audit["verdict_counts"]["supported"] == audit["verdict_counts"]["contradicted"] == 20
    # a label imbalance makes a claim text decidable: the audit must show it
    skewed = [i for i in label_verification_instances([study(f"k{i}", f"q{i}", {PNEU: 0.0})
                                                       for i in range(10)])
              if i["verdict_reason"].startswith("explicit")]        # one label polarity only
    assert shortcut_audit(skewed)["ceiling_definite_claims"] == 1.0
    # the balanced sampler evens the strata
    picked, s = FQ.sample_balanced(inst, 30, __import__("numpy").random.default_rng(0), key="stratum")
    assert len(set(p["stratum"] for p in picked)) == 5 and s["balanced_by"] == "stratum"
    assert max(s["sampled_by_class"].values()) - min(s["sampled_by_class"].values()) <= 1


def _train_script():
    """scripts/train.py loaded as a module (it pins a GPU only when -g is in argv)."""
    import importlib.util
    from factroute.utils.config import REPO_ROOT
    spec = importlib.util.spec_from_file_location(
        "factroute_train_script", os.path.join(REPO_ROOT, "scripts", "train.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_b4_task_list_interleaves_reports_and_verification():
    build_training_instances = _train_script().build_training_instances
    entries = [study(f"s{i}", f"p{i}", {PNEU: 1.0 if i % 2 else 0.0}) for i in range(20)]
    cfg = {"tasks": ["report", "verify"], "verification": {"per_report": 0.5, "max_per_study": 2}}
    name, inst, summary = build_training_instances(cfg, entries, seed=3)
    assert name == "report+verify"
    assert summary["n_report"] == 20 and summary["n_auxiliary"] == 10
    assert "text_shortcut_audit" in summary
    with pytest.raises(SystemExit):
        build_training_instances({"tasks": ["report", "align"]}, entries, seed=3)


# ------------------------------------------------------------------ B3
def test_statement_vocabulary_and_truth_rules():
    texts = [t for _, _, t in AL.VOCAB]
    assert len(AL.VOCAB) == 42 and len(set(texts)) == 42
    assert AL.fact_statement(PNEU, LS.POSITIVE) == "Findings: pneumonia is present."
    assert AL.fact_statement(EFF, LS.NEGATIVE) == "Findings: pleural effusion is absent."
    assert AL.fact_statement(FRA, LS.UNCERTAIN) == "Findings: fracture is uncertain."
    assert all("_" not in t for t in texts)
    pos = LS.resolve_label(study("a", "p", {PNEU: 1.0}), PNEU)
    assert AL.statement_truth(pos, LS.POSITIVE) == AL.TRUE
    assert AL.statement_truth(pos, LS.NEGATIVE) == AL.FALSE
    assert AL.statement_truth(pos, LS.UNCERTAIN) == AL.UNKNOWN
    unc = LS.resolve_label(study("b", "q", {PNEU: -1.0}), PNEU)
    assert all(AL.statement_truth(unc, p) == AL.UNKNOWN for p in (LS.POSITIVE, LS.NEGATIVE))
    merged = make_entry(study="c", labels={PNEU: 0.0})                  # stored zero, no source
    unk = LS.resolve_label(merged, PNEU)
    assert all(AL.statement_truth(unk, p) == AL.UNKNOWN for p in AL.STATEMENT_POLARITIES)
    row = AL.truth_row(study("d", "s", {PNEU: 1.0, EFF: 0.0}))
    assert len(row) == 42 and row.count(AL.TRUE) == 2 and row.count(AL.FALSE) == 2


def test_align_items_are_split_pure_and_need_a_negative():
    entries = [study(f"s{i}", f"p{i}", {PNEU: 1.0, EFF: 0.0} if i % 2 == 0 else {PNEU: 0.0},
                     split="train" if i < 8 else "val") for i in range(12)]
    items = AL.align_items(entries, group_size=4)
    assert items and all(len(i["study_ids"]) <= 4 for i in items)
    assert all(len({e.split for e in entries if e.study_id in i["study_ids"]}) == 1 for i in items)
    assert all(i["n_usable_rows"] > 0 and i["n_negative"] > 0 for i in items)
    assert all(len(row) == 42 for i in items for row in i["truth"])
    # a definite POSITIVE does give negatives (the contradicting statement is false):
    positives_only = [study(f"x{i}", f"z{i}", {PNEU: 1.0}) for i in range(8)]
    assert len(AL.align_items(positives_only, group_size=4)) == 2
    # without any DEFINITE label (merged zeros, no explicit source) nothing is usable
    unlabelled = [make_entry(study=f"u{i}", labels={PNEU: 0.0}) for i in range(8)]
    for e in unlabelled:
        e.image_paths = [f"{e.study_id}.png"]
    assert AL.align_items(unlabelled, group_size=4) == []                   # BLOCKED by construction


def test_rectangular_info_nce_masks_unknown_truth():
    torch.manual_seed(0)
    img = F.normalize(torch.randn(3, 8), dim=-1).requires_grad_()
    txt = F.normalize(torch.randn(42, 8), dim=-1)
    truth = torch.full((3, 42), -1)
    truth[0, 5] = truth[0, 9] = 1                    # multi-positive
    truth[1, 5] = 0                                  # one negative
    loss, stats = info_nce_loss(img, txt, positive_mask=truth == 1, forbid_mask=truth == -1)
    assert torch.isfinite(loss) and stats["rows_used"] == 1     # row 1: 1 positive + 1 negative
    loss.backward()
    assert img.grad is not None and img.grad[0].abs().sum() > 0   # the used row gets a gradient
    assert img.grad[1:].abs().sum() == 0                         # rows without a positive: no loss
    with pytest.raises(ValueError):
        info_nce_loss(img, txt)                                    # rectangular without a mask


class EmbedBackbone:
    """pooled_embeddings from learnable tables: the objective's gradient must reach them."""
    device_name = "cpu"

    def __init__(self):
        self.img_table = torch.nn.Embedding(4, 8)
        self.txt_table = torch.nn.Embedding(42, 8)
        self.model = torch.nn.Linear(1, 1)
        self.seen_prompts = []

    def pooled_embeddings(self, images=None, texts=None):
        if images is not None:
            return F.normalize(self.img_table.weight[:len(images)], dim=-1)
        self.seen_prompts += list(texts)
        return F.normalize(self.txt_table.weight, dim=-1)

    def forward_report(self, batch):
        return SimpleNamespace(loss=self.model(torch.ones(1, 1)).sum() * 0
                               + sum(p.sum() for p in self.img_table.parameters()) * 0 + 1.0)

    def trainable_parameters(self):
        return list(self.img_table.parameters()) + list(self.model.parameters())

    def gradient_norm_by_module(self):
        return {"tiny": 1.0}

    def save_adapter(self, path):
        os.makedirs(path, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(path, "w.pt"))


def test_align_objective_uses_the_vocabulary_and_reaches_the_image_side():
    bb = EmbedBackbone()
    truth = [[1 if j in (5, 9) else (0 if j == 20 else -1) for j in range(42)]]
    batch = {"kind": "align", "tasks": ["align"], "images_list": [[object()]], "truth": truth}
    loss, n_neg = align_objective(bb, batch)
    assert torch.isfinite(loss) and n_neg == 1
    loss.backward()
    assert bb.img_table.weight.grad.abs().sum() > 0
    assert [t for _, _, t in AL.VOCAB] == bb.seen_prompts           # the 42 statements, nothing else
    out = AlignCollator()([{"kind": "align", "study_ids": ["a"], "images_list": [[object()]],
                            "truth": truth}])
    assert out["tasks"] == ["align"] and len(out["truth"]) == 1
    with pytest.raises(ValueError):
        AlignCollator()([{"kind": "rank_cf"}])


def test_streams_compose_verify_and_align_with_fixed_weights():
    entries = [study(f"s{i}", f"p{i}", {PNEU: 1.0 if i % 2 == 0 else 0.0,           # both balanced:
                                           EFF: 0.0 if i % 2 == 0 else 1.0}) for i in range(20)]
    spec = {"report": {"source": "full"}, "fact_qa": {"per_report": 0.5},
            "verify": {"per_report": 0.5}, "align": {"per_report": 0.4, "group_size": 4},
            "weights": {"report_sft": 1.0, "verification": 2.0, "align": 0.5}}
    inst, s = ST.compose_streams(entries, spec, seed=5)
    assert s["by_task"]["report_sft"] == 20 and s["by_task"]["verification"] == 10
    assert s["by_task"]["fact_prediction"] == 10
    assert s["streams"]["align"]["n_groups"] == 2 and s["streams"]["align"]["status"] == "OK"
    assert s["image_units"]["align"] == 8                          # 2 groups x 4 studies
    assert s["weights"] == spec["weights"]                         # fixed, from the config
    # the ceilings are measured on the claim POPULATION, not on the small sample
    audit = s["streams"]["verify"]["text_shortcut_audit"]
    assert audit["n_instances"] > s["streams"]["verify"]["n_sampled"]
    # only the image decides the definite claims: their text ceiling is chance
    assert audit["ceiling_definite_claims"] == 0.5
    # the change statements are INSUFFICIENT by construction: text-decidable
    assert audit["ceiling_evidence_unavailable_claims"] == 1.0
    # 80 definite claims at chance + 40 change statements that text decides
    assert audit["text_only_accuracy_ceiling"] == pytest.approx(80 / 120, abs=1e-4)
    assert audit["n_definite_claims"] == 80 and audit["n_evidence_unavailable_claims"] == 40
    unlabelled = [make_entry(study=f"u{i}", labels={PNEU: 0.0}) for i in range(8)]
    _, s2 = ST.compose_streams(unlabelled, {"report": {"source": "full"}, "align": {"per_report": 1.0}},
                               seed=5)
    assert s2["streams"]["align"]["status"].startswith("BLOCKED") and s2["by_task"] == {"report_sft": 8}
    with pytest.raises(ValueError):
        ST.compose_streams(entries, {"report": {"source": "full"}, "routing": {}})


def test_trainer_runs_the_multitask_stream_mix(tmp_path):
    items = [{"task": "report_sft", "x": torch.ones(1)} for _ in range(2)]
    items.append({"task": "verification", "x": torch.ones(1)})
    items.append({"task": "align", "kind": "align"})

    def collate(batch):
        if batch[0].get("kind") == "align":
            return {"kind": "align", "tasks": ["align"], "images_list": [[object()]],
                    "truth": [[1 if j == 3 else (0 if j == 4 else -1) for j in range(42)]]}
        return {"tasks": [b["task"] for b in batch], "x": torch.stack([i["x"] for i in batch])}

    bb = EmbedBackbone()
    bb.forward_report = lambda batch: SimpleNamespace(loss=bb.model(batch["x"]).sum() ** 2)
    cfg = {"learning_rate": 0.05, "weight_decay": 0.0, "warmup_ratio": 0.1, "epochs": 1,
           "per_device_batch_size": 1, "gradient_accumulation_steps": 4, "max_grad_norm": 1e9,
           "save_every_steps": 0, "num_workers": 0}
    out = str(tmp_path / "run")
    assert Trainer(bb, collate, items, out, cfg, seed=2026,
                   stream_objectives={"align": lambda b: align_objective(bb, b)},
                   stream_weights={"align": 0.5}).fit() == 1
    step = [json.loads(line) for line in open(os.path.join(out, "training_log.jsonl"))
            if "loss_by_stream" in line][0]
    assert set(step["loss_by_stream"]) == {"report_sft", "verification", "align"}
