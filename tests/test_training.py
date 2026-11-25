"""Training-loop semantics on tiny CPU stand-ins (spec §9/§19 + review CR-02,
CR-06, CR-09, MJ-05): real Trainer / MultitaskTrainer / checkpoint code, a
two-layer stand-in for the 4B backbone.

The resume test is the one v1 could never pass: an interrupted-then-resumed
run must be BIT-IDENTICAL to the uninterrupted run (weights, LR, sample order),
with dropout active so RNG restoration is actually exercised.
"""
import csv
import json
import math
import os

import pytest
import torch
import torch.nn as nn

from factroute.utils.reproducibility import set_seed
from factroute.training.trainer import Trainer
from factroute.training.multitask_trainer import MultitaskTrainer
from factroute.training.callbacks import CSVLogger
from factroute.models.fact_head import FactHead
from factroute.models.alignment_head import ProjectionHead


class _Out:
    def __init__(self, loss):
        self.loss = loss


def _init(module):
    g = torch.Generator().manual_seed(7)
    for p in module.parameters():
        with torch.no_grad():
            p.copy_(torch.randn(p.shape, generator=g) * 0.5)
    return module


class TinyBackbone:
    """Dropout -> Linear -> GELU -> Linear; regression loss on batch['x'], batch['y']."""

    def __init__(self, visual=False):
        self.model = _init(nn.Sequential(nn.Dropout(0.4), nn.Linear(6, 8), nn.GELU(), nn.Linear(8, 1)))
        self.device_name = "cpu"
        if visual:
            self.visual = _init(nn.Linear(5, 6))         # stands for vision tower + projector
            self.model = nn.ModuleList([self.model, self.visual])
        self.seen = []

    def forward_report(self, batch):
        self.seen.append([int(i) for i in batch["idx"]])
        pred = self.model[0](batch["x"]).squeeze(-1) if isinstance(self.model, nn.ModuleList) \
            else self.model(batch["x"]).squeeze(-1)
        return _Out(((pred - batch["y"]) ** 2).mean())

    def projected_features(self, pixel_values, pooled=True):
        return self.visual(pixel_values)

    def feature_path_trainable(self):
        return ["visual"] if isinstance(self.model, nn.ModuleList) else []

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def gradient_norm_by_module(self):
        s = sum(float(p.grad.norm() ** 2) for p in self.model.parameters() if p.grad is not None)
        return {"tiny": round(s ** 0.5, 5)}

    def save_adapter(self, path):
        os.makedirs(path, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(path, "tiny.pt"))

    def load_adapter(self, path):
        self.model.load_state_dict(torch.load(os.path.join(path, "tiny.pt"), weights_only=True))


class TinyReportDataset(torch.utils.data.Dataset):
    def __init__(self, n):
        g = torch.Generator().manual_seed(3)
        self.x = torch.randn(n, 6, generator=g)
        self.y = torch.randn(n, generator=g)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {"x": self.x[i], "y": self.y[i], "idx": torch.tensor(i)}


def tiny_collate(items):
    return {"x": torch.stack([it["x"] for it in items]),
            "y": torch.stack([it["y"] for it in items]),
            "idx": torch.tensor([it["idx"] for it in items])}


CFG = {"learning_rate": 0.05, "weight_decay": 0.0, "warmup_ratio": 0.1, "epochs": 3,
       "per_device_batch_size": 2, "gradient_accumulation_steps": 2, "max_grad_norm": 1e9,
       "save_every_steps": 2, "num_workers": 0}


def _flat(backbone):
    return torch.cat([p.detach().flatten() for p in backbone.model.parameters()])


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_trainer_steps_and_logs_grad_norms(tmp_path):
    set_seed(1)
    bb = TinyBackbone()
    tr = Trainer(bb, tiny_collate, TinyReportDataset(11), str(tmp_path), dict(CFG), seed=2026)
    steps = tr.fit()
    assert steps == 9                       # ceil(11/2)=6 batches / accum 2 -> 3 steps x 3 epochs
    rows = [json.loads(l) for l in open(tmp_path / "training_log.jsonl") if '"train_step"' in l]
    assert len(rows) == 9
    assert all(r["grad_norms"]["total"] > 0 for r in rows)       # v1 logged {} every step
    assert rows[0]["grad_norms"]["by_module"] == {"tiny": pytest.approx(rows[0]["grad_norms"]["total"], rel=1e-5)}
    csv_rows = _rows(tmp_path / "training_log.csv")
    assert len(csv_rows) == 9 and float(csv_rows[-1]["lr"]) == pytest.approx(0.0, abs=1e-12)


def test_resume_is_bit_identical_mid_epoch(tmp_path):
    n = 11
    full = tmp_path / "full"
    set_seed(1)
    bb_full = TinyBackbone()
    Trainer(bb_full, tiny_collate, TinyReportDataset(n), str(full), dict(CFG), seed=2026).fit()
    # ckpt_latest was written at the last step that is a multiple of save_every (step 8 of 9)
    state = torch.load(full / "ckpt_latest" / "trainer_state.pt", weights_only=False)
    assert state["step"] == 8 and state["position"]["epoch"] == 2
    assert state["position"]["batch_in_epoch"] == 4 and state["position"]["pending_micro"] == 0

    part = tmp_path / "part"
    set_seed(99)                                             # different global RNG before resume
    bb_part = TinyBackbone()
    tr = Trainer(bb_part, tiny_collate, TinyReportDataset(n), str(part), dict(CFG), seed=2026,
                 resume_dir=str(full / "ckpt_latest"))
    assert tr.global_step == 8 and tr.epoch == 2 and tr.batch_in_epoch == 4
    n_before = len(bb_part.seen)
    assert tr.fit() == 9
    # identical weights, identical remaining sample order, identical LR stream
    assert torch.equal(_flat(bb_full), _flat(bb_part))
    assert bb_part.seen[n_before:] == bb_full.seen[len(bb_full.seen) - 2:]
    assert len(bb_full.seen) == 18 and len(bb_part.seen) == 2          # 6 batches x 3 epochs; 2 left
    lr_full = [float(r["lr"]) for r in _rows(full / "training_log.csv")]
    lr_part = [float(r["lr"]) for r in _rows(part / "training_log.csv")]
    assert lr_part == lr_full[8:]
    summary = json.load(open(part / "training_summary.json"))
    assert summary["optimizer_steps"] == 9 and summary["resumed_from"].endswith("ckpt_latest")


def test_resume_from_epoch_boundary(tmp_path):
    cfg = {**CFG, "epochs": 6, "save_every_steps": 5}
    full, part = tmp_path / "full", tmp_path / "part"
    set_seed(1)
    bb_full = TinyBackbone()
    Trainer(bb_full, tiny_collate, TinyReportDataset(11), str(full), dict(cfg), seed=2026).fit()
    set_seed(5)
    bb_part = TinyBackbone()
    tr = Trainer(bb_part, tiny_collate, TinyReportDataset(11), str(part), dict(cfg), seed=2026,
                 resume_dir=str(full / "ckpt_latest"))
    assert (tr.epoch, tr.batch_in_epoch, tr.global_step) == (5, 0, 15)   # step 15 ends epoch index 4
    tr.fit()
    assert torch.equal(_flat(bb_full), _flat(bb_part))
    assert len(bb_part.seen) == 6                                      # only the last epoch is re-walked


def test_load_rng_states_restores_all_three_streams():
    import random
    import numpy as np
    from factroute.utils.reproducibility import rng_states, load_rng_states
    set_seed(3)
    random.random(), np.random.rand(3), torch.rand(3)          # advance the streams
    saved = rng_states()
    expected = (random.random(), float(np.random.rand()), torch.rand(2))
    random.seed(999), np.random.seed(999), torch.manual_seed(999)   # scramble everything
    load_rng_states(saved)                                          # v1: AttributeError here
    got = (random.random(), float(np.random.rand()), torch.rand(2))
    assert got[:2] == expected[:2] and torch.equal(got[2], expected[2])


def test_resumed_csv_appends_rows(tmp_path):
    out = tmp_path / "run"
    set_seed(1)
    Trainer(TinyBackbone(), tiny_collate, TinyReportDataset(11), str(out), dict(CFG), seed=2026).fit()
    resumed = Trainer(TinyBackbone(), tiny_collate, TinyReportDataset(11), str(out), dict(CFG),
                      seed=2026, resume_dir=str(out / "ckpt_latest"))
    assert resumed.fit() == 9                                      # 8 steps done, the 9th is run
    text = open(out / "training_log.csv").read()
    assert text.count("time,epoch,step") == 1 and len(_rows(out / "training_log.csv")) == 10


def test_checkpoint_rejects_partial_window_resume(tmp_path):
    out = tmp_path / "run"
    cfg = {**CFG, "epochs": 1, "save_every_steps": 0, "gradient_accumulation_steps": 4}
    set_seed(1)
    Trainer(TinyBackbone(), tiny_collate, TinyReportDataset(11), str(out), dict(cfg), seed=2026).fit()
    with pytest.raises(RuntimeError, match="partial accumulation window"):
        Trainer(TinyBackbone(), tiny_collate, TinyReportDataset(11), str(tmp_path / "r"),
                dict(cfg), seed=2026, resume_dir=str(out / "ckpt_final"))


def test_csv_logger_append(tmp_path):
    p = str(tmp_path / "x.csv")
    first = CSVLogger(p, ["a", "b"])
    first.log(a=1, b=2)
    first.close()
    second = CSVLogger(p, ["a", "b"], append=True)
    second.log(a=3, b=4)
    second.close()
    assert [line for line in open(p).read().splitlines() if line] == ["a,b", "1,2", "3,4"]


# ----------------------------------------------------------------- multitask
def _loaders(n, bs, with_align=False):
    g = torch.Generator().manual_seed(11)
    rep = [{"x": torch.randn(6, generator=g), "y": torch.randn(1, generator=g),
            "input_ids": torch.zeros(1, 1, dtype=torch.long), "idx": torch.tensor(i)} for i in range(n)]
    fac = [{"pixel_values": torch.randn(5, generator=g), "fact_labels": torch.zeros(14, dtype=torch.long),
            "fact_mask": torch.ones(14, dtype=torch.bool)} for _ in range(n)]
    mk = lambda rows: torch.utils.data.DataLoader(rows, batch_size=bs, shuffle=False,  # noqa: E731
                                                  collate_fn=lambda b: {k: torch.stack([r[k] for r in b]) for k in b[0]})
    loaders = {"report": mk(rep), "fact": mk(fac)}
    if with_align:
        al = [{"pixel_values": torch.randn(5, generator=g), "txt_emb": torch.randn(6, generator=g)} for _ in range(n)]
        loaders["align"] = mk(al)
    return loaders


MT_CFG = {"learning_rate": 0.05, "weight_decay": 0.0, "warmup_ratio": 0.0, "epochs": 1,
          "gradient_accumulation_steps": 1, "max_grad_norm": 1e9}
def make_heads():
    return {"fact": _init(FactHead(6)), "align": _init(ProjectionHead(6, out_dim=4))}


def test_multitask_constructs_with_documented_dict_and_none(tmp_path):
    bb = TinyBackbone(visual=True)
    MultitaskTrainer(bb, {"report": _loaders(4, 2)["report"]}, str(tmp_path / "a"), dict(MT_CFG),
                     {"report": 1.0})
    MultitaskTrainer(bb, _loaders(4, 2), str(tmp_path / "b"), dict(MT_CFG),
                     {"report": 1.0, "fact": 1.0}, heads=make_heads())       # plain dict, as documented


@pytest.mark.parametrize("accum,expected_steps", [(1, 4), (2, 2), (4, 1), (16, 0)])
def test_multitask_steps_per_accumulation(tmp_path, accum, expected_steps):
    bb = TinyBackbone(visual=True)
    tr = MultitaskTrainer(bb, _loaders(4, 1), str(tmp_path), {**MT_CFG, "gradient_accumulation_steps": accum},
                         {"report": 1.0, "fact": 1.0}, heads=make_heads())
    assert tr.fit() == expected_steps                       # v1: NameError / 0 steps


def test_multitask_accumulation_averages_micro_gradients(tmp_path):
    import copy
    from factroute.losses.fact_loss import fact_loss
    bb = TinyBackbone(visual=True)
    heads = {"fact": _init(FactHead(6))}
    head_param = next(heads["fact"].parameters())
    # reference at the INITIAL weights: per-micro-batch fact gradients, each scaled by 1/accum
    vis0, head0 = copy.deepcopy(bb.visual), copy.deepcopy(heads["fact"])
    reference = torch.zeros_like(head_param)
    for row in _loaders(4, 1)["fact"].dataset:
        loss, _ = fact_loss(head0(vis0(row["pixel_values"][None]).float()),
                            row["fact_labels"][None], row["fact_mask"][None])
        (loss / 4).backward()
        reference += next(head0.parameters()).grad.clone()
        head0.zero_grad(set_to_none=True)
    captured = {}
    real = torch.optim.AdamW

    class Capture(real):
        def step(self, *a, **k):
            captured["grad"] = {id(p): p.grad.detach().clone()
                                for g in self.param_groups for p in g["params"]}
            return super().step(*a, **k)

    torch.optim.AdamW = Capture
    try:
        tr = MultitaskTrainer(bb, _loaders(4, 1), str(tmp_path), {**MT_CFG, "gradient_accumulation_steps": 4},
                             {"report": 1.0, "fact": 1.0}, heads=heads)
        tr.fit()
    finally:
        torch.optim.AdamW = real
    assert torch.allclose(captured["grad"][id(head_param)], reference, atol=1e-7)


def test_multitask_saves_heads_and_restores_them(tmp_path):
    bb = TinyBackbone(visual=True)
    heads = {"fact": _init(FactHead(6))}
    tr = MultitaskTrainer(bb, _loaders(4, 1), str(tmp_path), dict(MT_CFG),
                         {"report": 1.0, "fact": 1.0}, heads=dict(heads))
    tr.fit()
    assert (tmp_path / "ckpt_final" / "heads.pt").exists()     # v1 never saved heads
    trained = {k: v.clone() for k, v in tr.heads["fact"].state_dict().items()}
    from factroute.training.checkpoint import load_checkpoint
    fresh = {"fact": _init(FactHead(6))}
    bb2 = TinyBackbone(visual=True)
    opt = torch.optim.AdamW(list(bb2.model.parameters()) + list(fresh["fact"].parameters()), lr=0.1)
    load_checkpoint(str(tmp_path / "ckpt_final"), bb2, opt, None, heads=fresh)
    assert all(torch.equal(trained[k], fresh["fact"].state_dict()[k]) for k in trained)


def test_multitask_refuses_no_trainable_feature_path():
    bb = TinyBackbone(visual=False)                           # "setting A": nothing upstream is trainable
    with pytest.raises(RuntimeError, match="cannot\s+change the report model|CR-07"):
        MultitaskTrainer(bb, _loaders(2, 1), "/tmp/_fr_never", dict(MT_CFG),
                         {"report": 1.0, "fact": 1.0}, heads=make_heads())


def test_multitask_refuses_align_batch_size_one():
    bb = TinyBackbone(visual=True)
    with pytest.raises(ValueError, match="CR-09"):
        MultitaskTrainer(bb, _loaders(2, 1, with_align=True), "/tmp/_fr_never", dict(MT_CFG),
                         {"report": 1.0, "align": 1.0}, heads=make_heads())


def test_multitask_refuses_verify_training():
    bb = TinyBackbone(visual=True)
    with pytest.raises(NotImplementedError):
        MultitaskTrainer(bb, {**_loaders(2, 1), "verify": _loaders(2, 1)["report"]},
                         "/tmp/_fr_never", dict(MT_CFG), {"report": 1.0, "verify": 1.0})


def test_multitask_align_runs_with_negatives_and_logs_them(tmp_path):
    bb = TinyBackbone(visual=True)
    ld = _loaders(4, 2, with_align=True)
    tr = MultitaskTrainer(bb, {"report": ld["report"], "align": ld["align"]}, str(tmp_path), dict(MT_CFG),
                         {"report": 1.0, "align": 1.0},
                         heads={"align": _init(ProjectionHead(6, out_dim=4))})
    assert tr.fit() == 2
    rows = [json.loads(l) for l in open(tmp_path / "training_log.jsonl") if '"train_step"' in l]
    assert all(r["align_effective_negatives"] == 1 for r in rows)
    assert math.isfinite(rows[-1]["total_loss"])
