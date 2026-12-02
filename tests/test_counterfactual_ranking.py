"""Counterfactual-style ranking (task F): the hinge loss and its gradient, the
three pairings (matched / random / label-preserving shuffling), near-duplicate
exclusion, the training streams and their exposure accounting, and the Trainer
driving a ranking stream on a CPU stand-in."""
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import make_entry, SimpleNamespace
from factroute import constants as C
from factroute.data import matched_pairs as MP
from factroute.data import streams as ST
from factroute.data.task_dataset import StreamDataset
from factroute.data.collator import RankCollator, StreamCollator
from factroute.losses.ranking_loss import ranking_loss, decision_margin, ranking_accuracy
from factroute.training.objectives import rank_objective
from factroute.training.trainer import Trainer

PNEU, EFF, EDE = "pneumonia", "pleural_effusion", "edema"
RED, BLUE = (255, 0, 0), (0, 0, 255)


# ------------------------------------------------------------------ the loss
def test_ranking_loss_is_the_documented_hinge_and_keeps_the_graph():
    pos = torch.tensor([[-0.2, -2.0], [-1.5, -0.3]], requires_grad=True)   # s = +1.8, -1.2
    neg = torch.tensor([[-2.0, -0.2], [-0.4, -1.4]], requires_grad=True)   # s = -1.8, +1.0
    loss, n = ranking_loss(pos, neg, margin=1.0)
    assert n == 2
    assert float(loss) == pytest.approx(((0.0) + (1.0 - (-1.2) + 1.0)) / 2)   # 1.6 / 2
    loss.backward()
    assert pos.grad is not None and neg.grad is not None                 # nothing detached
    assert pos.grad[1].abs().sum() > 0 and pos.grad[0].abs().sum() == 0  # only the violated pair
    separated = ranking_loss(torch.tensor([[-0.1, -5.0]]), torch.tensor([[-5.0, -0.1]]))
    assert float(separated[0]) == 0.0 and separated[1] == 1
    empty = torch.zeros(0, 2, requires_grad=True)
    loss0, n0 = ranking_loss(empty, empty)
    assert n0 == 0 and float(loss0) == 0.0 and torch.isfinite(loss0)
    with pytest.raises(ValueError):
        ranking_loss(pos, neg, margin=0.0)
    with pytest.raises(ValueError):
        ranking_loss(pos[:, 0], neg[:, 0])
    assert decision_margin(pos).tolist() == pytest.approx([1.8, -1.2])
    assert ranking_accuracy(pos.detach(), neg.detach()) == 0.5 and ranking_accuracy(empty, empty) is None


# ------------------------------------------------------------------ pairings
def study(sid, patient, explicit, split="train", views=("PA",)):
    stored = {c: (0.0 if v is None else v) for c, v in explicit.items()}
    e = make_entry(split=split, patient=patient, study=sid, labels=stored,
                   explicit_labels=dict(explicit), views=list(views))
    e.image_paths = [f"{sid}.png"]
    return e


def profile_pool():
    """20 positives with profile A and 20 with profile A'; 20 negatives matching A
    and 20 matching A'. One-to-one matching: every pairing uses all negatives, so
    only WHICH negative a positive gets tells matching from random pairing."""
    A = {PNEU: 1.0, EFF: 1.0, EDE: None}
    A2 = {PNEU: 1.0, EFF: None, EDE: 1.0}
    NA = {PNEU: 0.0, EFF: 1.0, EDE: None}
    NA2 = {PNEU: 0.0, EFF: None, EDE: 1.0}
    out = [study(f"pos{i}", f"pp{i}", A if i % 2 == 0 else A2) for i in range(40)]
    out += [study(f"negA{i}", f"pn{i}", NA) for i in range(20)]
    out += [study(f"negB{i}", f"qn{i}", NA2) for i in range(20)]
    return out


def test_matched_pairs_beat_random_pairs_on_the_non_target_profile():
    pool = profile_pool()
    by = {e.study_id: e for e in pool}
    matched = MP.build_pairs(pool, PNEU, seed=3, match="profile")
    random_ = MP.build_pairs(pool, PNEU, seed=3, match="random")
    assert len(matched) == 40 and all(p["non_target_distance"] == 0 for p in matched)
    assert sum(p["non_target_distance"] > 0 for p in random_) >= 10     # ~half are cross-paired
    assert all(p["match"] == "profile" for p in matched) and all(p["match"] == "random" for p in random_)
    MP.validate_pairs(matched + random_, by)


def test_shuffled_control_keeps_the_labels_and_the_negative_set():
    pool = profile_pool()
    by = {e.study_id: e for e in pool}
    matched = MP.build_pairs(pool, PNEU, seed=5, match="profile")
    shuffled = MP.build_pairs(pool, PNEU, seed=5, match="shuffled")
    assert shuffled == MP.build_pairs(pool, PNEU, seed=5, match="shuffled")   # deterministic
    assert {p["positive_study_id"] for p in shuffled} == {p["positive_study_id"] for p in matched}
    assert sorted(p["negative_study_id"] for p in shuffled) == \
        sorted(p["negative_study_id"] for p in matched)                       # the same negatives
    assert all(p["match"] == "shuffled" and "original_negative_study_id" in p for p in shuffled)
    MP.validate_pairs(shuffled, by)                                           # labels still valid
    assert all(p["same_view"] for p in shuffled)                              # constraint kept


def test_a_positive_is_never_paired_with_its_own_patient():
    """Regression: on real MIMIC data a positive took its own patient's other
    study (the best label match); the pair validator caught it, the unit pool
    did not. Here the SAME-patient negative is the only perfect match."""
    pos = study("pos", "pa", {PNEU: 1.0, EFF: 1.0})
    own = study("own", "pa", {PNEU: 0.0, EFF: 1.0})                    # same patient, distance 0
    other = study("other", "pb", {PNEU: 0.0, EFF: None})               # distance 1
    by = {e.study_id: e for e in (pos, own, other)}
    for match in ("profile", "random", "shuffled"):
        for seed in range(5):
            pairs = MP.build_pairs([pos, own, other], PNEU, seed=seed, match=match)
            assert [p["negative_study_id"] for p in pairs] == ["other"]
            MP.validate_pairs(pairs, by)


def test_near_duplicate_images_are_never_paired():
    pos = study("pos", "pp", {PNEU: 1.0})
    dup = study("dup", "pd", {PNEU: 0.0})
    other = study("other", "po", {PNEU: 0.0})
    pool = [pos, dup, other]
    sig = {"pos": MP.image_signature(Image.new("L", (64, 64), 10)),
           "dup": MP.image_signature(Image.new("L", (64, 64), 11)),       # same frame
           "other": MP.image_signature(Image.new("L", (64, 64), 200))}    # a different image
    assert MP.near_duplicate(sig["pos"], sig["dup"]) and not MP.near_duplicate(sig["pos"], sig["other"])
    for seed in range(6):                                   # whatever the seeded order, never the duplicate
        pairs = MP.build_pairs(pool, PNEU, seed=seed, signatures=sig)
        assert all(p["negative_study_id"] == "other" for p in pairs)


# ------------------------------------------------------------------ streams
def test_rank_stream_is_split_pure_capped_and_deterministic():
    pool = profile_pool()
    items, s = ST.build_rank_stream(pool, per_report=0.25, match="profile", seed=11)
    again, _ = ST.build_rank_stream(pool, per_report=0.25, match="profile", seed=11)
    assert items == again and len(items) == 20 == s["n_rank_items"]       # 0.25 x 80 studies
    assert all(i["split"] == "train" and i["kind"] == "rank_cf" for i in items)
    assert all(i["pos_patient_id"] != i["neg_patient_id"] for i in items)
    assert all(i["question"].startswith("Based only on the supplied radiograph") for i in items)
    assert s["quality"]["n_pairs"] == 20 and s["quality"]["non_target_distance"] == {
        "mean": 0.0, "median": 0.0, "min": 0, "max": 0}
    small, s2 = ST.build_rank_stream(pool, per_report=0.01, seed=11)
    assert s2["n_rank_items"] == len(small) == 1


def test_compose_streams_records_exposure_in_instances_and_image_units():
    pool = profile_pool()
    spec = {"report": {"source": "full"}, "fact_qa": {"per_report": 0.5, "max_per_study": 2},
            "rank_cf": {"per_report": 0.25, "match": "profile"}, "weights": {"rank_cf": 1.0}}
    inst, s = ST.compose_streams(pool, spec, seed=4)
    again, _ = ST.compose_streams(pool[::-1], spec, seed=4)
    assert inst == again                                                   # input-order free
    assert s["by_task"] == {"report_sft": 80, "fact_prediction": 40, "rank_cf": 20}
    assert s["image_units"] == {"report_sft": 80, "fact_prediction": 40, "rank_cf": 40}  # 2 sides
    assert s["n_studies"] == 80 and s["weights"] == {"rank_cf": 1.0}
    only, s3 = ST.compose_streams(pool, {"report": {"source": "full"}}, seed=4)
    assert s3["image_units"] == {"report_sft": 80}
    with pytest.raises(ValueError):
        ST.compose_streams(pool, {"report": True, "align_head": {}})
    with pytest.raises(ValueError):                       # unknown observation name
        ST.compose_streams(pool, {"rank_cf": {"per_report": 0.1, "observations": ["cancer"]}}, seed=1)


class ColorBackbone:
    device_name = "cpu"

    def answer_scores(self, questions, images_list, candidates=("YES", "NO"), grad=True):
        rows = []
        for imgs in images_list:
            red = bool(imgs) and imgs[0].getpixel((0, 0)) == RED
            rows.append([-0.1, -3.0] if red else [-3.0, -0.1])
        return torch.tensor(rows)


def test_rank_collator_and_objective():
    img = lambda c: [Image.new("RGB", (8, 8), c)]                           # noqa: E731
    items = [{"task": "rank_cf", "kind": "rank_cf", "question": "Q?", "pos_images": img(RED),
              "neg_images": img(BLUE), "pair_id": "p", "study_id": "s"},
             {"task": "rank_cf", "kind": "rank_cf", "question": "Q?", "pos_images": img(BLUE),
              "neg_images": img(RED), "pair_id": "q", "study_id": "t"}]
    batch = RankCollator()(items)
    assert batch["kind"] == "rank_cf" and len(batch["questions"]) == 2
    loss, n = rank_objective(ColorBackbone(), batch, margin=1.0)
    assert n == 2 and float(loss) == pytest.approx(0.0 + (1.0 + 2.9 + 2.9) / 2)
    route = StreamCollator(lambda b: {"tasks": [x["task"] for x in b]})
    assert route([{"task": "report_sft"}]) == {"tasks": ["report_sft"]}
    assert route(items)["kind"] == "rank_cf"
    with pytest.raises(ValueError):
        route([{"task": "report_sft"}, items[0]])
    with pytest.raises(ValueError):
        RankCollator()([{"task": "report_sft", "kind": None}])


def test_stream_dataset_loads_both_sides(tmp_path):
    from PIL import Image as I
    for name, color in (("a", RED), ("b", BLUE)):
        I.new("RGB", (8, 8), color).save(tmp_path / f"{name}.png")
    ds = StreamDataset([{"task": "rank_cf", "kind": "rank_cf",
                         "pos_image_paths": [str(tmp_path / "a.png")],
                         "neg_image_paths": [str(tmp_path / "b.png")]}])
    row = ds[0]
    assert row["pos_images"][0].getpixel((0, 0)) == RED and row["neg_images"][0].getpixel((0, 0)) == BLUE
    assert row["images"] == []


# ------------------------------------------------- Trainer over a rank stream
POS_SIDE, NEG_SIDE = object(), object()


class TinyRankBackbone:
    def __init__(self):
        self.model = torch.nn.Linear(3, 1)
        self.p = torch.nn.Parameter(torch.tensor([0.1]))      # s(I_pos) = 4p, s(I_neg) = -4p
        self.device_name = "cpu"

    def forward_report(self, batch):
        return SimpleNamespace(loss=((self.model(batch["x"]).squeeze(-1) - batch["y"]) ** 2).mean())

    def answer_scores(self, questions, images_list, candidates=("YES", "NO"), grad=True):
        n = len(questions)
        s = torch.tensor([2.0 if imgs[0] is POS_SIDE else -2.0 for imgs in images_list])
        return torch.cat([self.p * s[:, None], -self.p * s[:, None]], dim=1)

    def trainable_parameters(self):
        return [self.p] + list(self.model.parameters())

    def gradient_norm_by_module(self):
        return {"tiny": 1.0}

    def save_adapter(self, path):
        os.makedirs(path, exist_ok=True)
        torch.save({"w": self.model.state_dict(), "p": self.p.detach()}, os.path.join(path, "w.pt"))


def _collate(items):
    if items[0].get("kind") == "rank_cf":
        return {"kind": "rank_cf", "tasks": ["rank_cf"], "questions": ["Q"] * len(items),
                "pos_images": [[POS_SIDE]] * len(items), "neg_images": [[NEG_SIDE]] * len(items)}
    return {"tasks": [i["task"] for i in items],
            "x": torch.stack([i["x"] for i in items]), "y": torch.stack([i["y"] for i in items])}


def test_trainer_steps_a_ranking_stream_and_logs_each_stream(tmp_path):
    g = torch.Generator().manual_seed(1)
    items = [{"task": "report_sft", "x": torch.randn(3, generator=g), "y": torch.randn(1, generator=g)[0]}
             for _ in range(2)]
    items.append({"task": "rank_cf", "kind": "rank_cf"})
    cfg = {"learning_rate": 0.05, "weight_decay": 0.0, "warmup_ratio": 0.1, "epochs": 1,
           "per_device_batch_size": 1, "gradient_accumulation_steps": 3, "max_grad_norm": 1e9,
           "save_every_steps": 0, "num_workers": 0}
    out = str(tmp_path / "run")
    backbone = TinyRankBackbone()
    trainer = Trainer(backbone, _collate, items, out, cfg, seed=2026,
                      stream_objectives={"rank_cf": lambda b: rank_objective(backbone, b, 1.0)},
                      stream_weights={"rank_cf": 2.0})
    assert trainer.fit() == 1
    logs = [json.loads(line) for line in open(os.path.join(out, "training_log.jsonl"))]
    step = [r for r in logs if "loss_by_stream" in r][0]
    assert set(step["loss_by_stream"]) == {"report_sft", "rank_cf"}
    assert step["loss_by_stream"]["rank_cf"] == pytest.approx(0.4, abs=1e-5)   # 2 x (1 - 8p), p = 0.1
    rank_batch = _collate([items[2]])
    raw, _ = rank_objective(trainer.backbone, rank_batch)
    assert float(trainer._forward_loss(rank_batch)) == pytest.approx(2.0 * float(raw))   # weighted
    with pytest.raises(ValueError, match="no objective"):
        Trainer(TinyRankBackbone(), _collate, items, str(tmp_path / "x"), cfg,
                stream_objectives={})._forward_loss(rank_batch)
