"""Phase 3A tooling: auditable result cache, fixed evaluation sheets, and the
trainer's snapshot steps / exposure bookkeeping (none changes the optimisation)."""
import csv
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image
from conftest import SimpleNamespace, make_entry

from factroute.data import subsets as SB
from factroute.evaluation import monitor as MN
from factroute.evaluation import visual_dependency as VD
from factroute.training.checkpoint import load_checkpoint
from factroute.training.trainer import Trainer
from factroute.utils import result_cache as RC


# ---------------------------------------------------------------- result cache
def test_result_cache_round_trip_and_key_discipline(tmp_path):
    root = str(tmp_path / "cache")
    key = {"component": "score", "sheet_sha256": "a" * 64, "checkpoint": {"adapter_sha1": "b" * 16}}
    assert RC.read(root, key) is None
    RC.write(root, key, [{"x": 1}, {"x": 2}])
    assert RC.read(root, key) == [{"x": 1}, {"x": 2}]
    # any difference in the key is a different entry — never the cached one
    other = {**key, "checkpoint": {"adapter_sha1": "c" * 16}}
    assert RC.digest(other) != RC.digest(key) and RC.read(root, other) is None
    # key order does not matter
    assert RC.read(root, dict(reversed(list(key.items())))) == [{"x": 1}, {"x": 2}]
    # a hand-edited sidecar is refused
    rec, meta = RC.paths(root, key)
    m = json.load(open(meta))
    m["key"]["sheet_sha256"] = "f" * 64
    json.dump(m, open(meta, "w"))
    with pytest.raises(RuntimeError, match="does not match"):
        RC.read(root, key)
    # a truncated record file is refused
    json.dump({"schema": RC.SCHEMA, "digest": RC.digest(key), "key": key, "n_records": 5}, open(meta, "w"))
    with pytest.raises(RuntimeError, match="records"):
        RC.read(root, key)


# ------------------------------------------------------------- evaluation sheet
def _jpg(path, seed):
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(path)
    return str(path)


def _pool(tmp_path):
    a, b, c = (_jpg(tmp_path / f"i{i}.jpg", i) for i in range(3))
    return ([make_entry(patient="p1", study="s1", image_paths=[a], labels={"edema": 1.0}),
             make_entry(patient="p2", study="s2", image_paths=[b], labels={"edema": 0.0},
                        explicit_labels={"edema": 0.0}, views=["AP"]),
             make_entry(patient="p3", study="s3", image_paths=[c], labels={"no_finding": 1.0},
                        explicit_labels={"no_finding": 1.0})])


def test_sheet_is_fixed_complete_and_hash_verified(tmp_path):
    pool = _pool(tmp_path)
    sheet = MN.build_sheet(pool, pool, seed=2026)
    conds = {r["condition"] for r in sheet["rows"]}
    assert {VD.CORRECT, VD.NO_IMAGE, VD.NEUTRAL_IMAGE, VD.RANDOM_IMAGE} <= conds
    row = next(r for r in sheet["rows"] if r["study_id"] == "s1" and r["condition"] == VD.RANDOM_IMAGE)
    assert row["image_paths"] == pool[1].image_paths or row["image_paths"] == pool[2].image_paths
    assert row["image_patient_id"] != "p1"                         # never the same patient
    assert len(row["image_fingerprints"]) == 1 and len(row["questions"]) == 1
    neutral = next(r for r in sheet["rows"] if r["study_id"] == "s1" and r["condition"] == VD.NEUTRAL_IMAGE)
    assert neutral["image_paths"] == [] and neutral["n_images"] == 1
    assert MN.load_row_images(neutral)[0].size == (896, 896)
    # same inputs -> same hash; changed seed -> other random partner -> other hash
    assert MN.sheet_sha256(MN.build_sheet(list(reversed(pool)), pool, seed=2026)) == MN.sheet_sha256(sheet)
    other = MN.build_sheet(pool, pool, seed=7)
    assert MN.sheet_sha256(other) != MN.sheet_sha256(sheet) or all(
        r["image_study_id"] == o["image_study_id"] for r, o in zip(sheet["rows"], other["rows"]))
    path = str(tmp_path / "sheet.json")
    sha = MN.save_sheet(sheet, path)
    loaded, loaded_sha = MN.load_sheet(path)
    assert loaded_sha == sha == MN.sheet_sha256(sheet) and loaded["rows"] == sheet["rows"]
    loaded["rows"][0]["questions"][0]["question"] += "?"
    json.dump(loaded, open(path, "w"))
    with pytest.raises(ValueError, match="sidecar"):
        MN.load_sheet(path)
    # a changed image file is detected when the row is re-loaded
    img = pool[0].image_paths[0]
    own = next(r for r in sheet["rows"] if r["study_id"] == "s1" and r["condition"] == VD.CORRECT)
    _jpg(tmp_path / "i0.jpg", 99)
    os.replace(tmp_path / "i0.jpg", img)
    with pytest.raises(RuntimeError, match="fingerprints"):
        MN.load_row_images(own)


class _Backbone:
    device_name = "cpu"

    def score_questions(self, questions, images, candidates, context, batch_size):
        return [{"candidates": list(candidates), "n_tokens": [1, 1, 1], "log_prob": [-0.36, -1.6, -2.3],
                 "log_prob_per_token": [-0.36, -1.6, -2.3], "probabilities": [0.6, 0.25, 0.15],
                 "argmax": 0, "n_images": len(images or []), "context": context} for _ in questions]


def test_scored_records_feed_the_m0_summaries_and_the_calibration_block(tmp_path):
    pool = _pool(tmp_path)
    sheet = MN.build_sheet(pool, pool, seed=2026)
    rows = MN.filter_rows(sheet, ["s1", "s2"])
    assert {r["study_id"] for r in rows} == {"s1", "s2"} and MN.filter_rows(sheet) == sheet["rows"]
    records = MN.score_rows(_Backbone(), rows)
    assert all(set(MN.RECORD_SCORE_KEYS) <= set(r) for r in records) and records[0]["answer"] == "YES"
    summary = VD.summarize(MN.as_result(records, 2))
    assert VD.CORRECT in summary["conditions"] and summary["n_studies"] == 2
    cal = MN.fact_calibration(records)
    assert cal["n"] == 2 and cal["accuracy"] == 0.5
    assert cal["mean_p_reference"] == pytest.approx((0.6 + 0.25) / 2) and cal["mean_max_probability"] == 0.6
    assert cal["answer_rate_by_reference"]["NO"] == {"YES": 1}
    # a single-class correctness block stays explicitly undefined
    only = MN.fact_calibration([r for r in records if r["reference"] == "YES"])
    assert only["calibration_of_p_reference"] is None and only["undefined"]
    # confidence calibration: both answers state 0.6 and are right half of the time
    assert cal["confidence_calibration"]["ece"] == pytest.approx(0.1, abs=1e-4)
    assert cal["accuracy_at_confidence"]["0.5"] == {"coverage": 1.0, "n": 2, "accuracy": 0.5}
    assert cal["accuracy_at_confidence"]["0.99"] == {"coverage": 0.0, "n": 0, "accuracy": None}
    assert "confidence_calibration" not in only
    key = MN.component_key("score", "s" * 64, ["s2", "s1"], {"adapter_sha1": "x"}, {"size": 896},
                           {"batch_size": 12}, {"torch": "2"})
    assert key["studies_sha256"] == MN.component_key(
        "score", "s" * 64, ["s1", "s2"], {"adapter_sha1": "x"}, {"size": 896}, {"batch_size": 12},
        {"torch": "2"})["studies_sha256"]


# --------------------------------------------------------------------- trainer
class _Tiny:
    def __init__(self):
        self.model = torch.nn.Linear(3, 1)
        self.device_name = "cpu"

    def forward_report(self, batch):
        return SimpleNamespace(loss=((self.model(batch["x"]).squeeze(-1) - batch["y"]) ** 2).mean())

    def trainable_parameters(self):
        return list(self.model.parameters())

    def gradient_norm_by_module(self):
        return {}

    def save_adapter(self, path):
        os.makedirs(path, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(path, "w.pt"))


def test_trainer_honours_snapshot_steps_and_logs_exposure(tmp_path):
    g = torch.Generator().manual_seed(1)
    items = [{"x": torch.randn(3, generator=g), "y": torch.randn(1, generator=g)[0]} for _ in range(8)]

    def collate(b):
        return {"x": torch.stack([i["x"] for i in b]), "y": torch.stack([i["y"] for i in b]),
                "labels": torch.tensor([[-100, 5, 6]] * len(b)), "pixel_values": torch.zeros(1, 1),
                "tasks": ["report_sft"] * len(b)}

    cfg = {"learning_rate": 0.05, "epochs": 1, "per_device_batch_size": 2, "gradient_accumulation_steps": 2,
           "warmup_ratio": 0.1, "num_workers": 0, "save_every_steps": 0, "snapshot_steps": [1, 2]}
    out = str(tmp_path / "run")
    steps = Trainer(_Tiny(), collate, items, out, cfg, seed=2026).fit()
    assert steps == 2
    assert os.path.isdir(os.path.join(out, "ckpt_step1")) and os.path.isdir(os.path.join(out, "ckpt_step2"))
    summary = json.load(open(os.path.join(out, "training_summary.json")))
    assert summary["sup_tokens"] == 4 * 4 and summary["images"] == 4          # 4 micro-batches: 4 labels / 1 image
    assert summary["instances_by_stream"] == {"report_sft": 8} and summary["nonfinite_grad_norms"] == 0
    assert summary["snapshots"] == [1, 2] and summary["skipped_batches"] == 0 and summary["wall_seconds"] >= 0
    with open(os.path.join(out, "training_log.csv")) as f:
        rows = list(csv.DictReader(f))
    assert [r["step"] for r in rows] == ["1", "2"] and sum(int(r["sup_tokens"]) for r in rows) == 16
    assert all(float(r["elapsed_s"]) >= 0 for r in rows)
    with open(os.path.join(out, "training_log.jsonl")) as f:
        events = [json.loads(l) for l in f]
    assert events[-1]["event"] == "train_end" and "instances_by_stream" in events[-1]
    plain = str(tmp_path / "plain")
    Trainer(_Tiny(), collate, items, plain, dict(cfg, snapshot_steps=[]), seed=2026).fit()
    assert not os.path.exists(os.path.join(plain, "ckpt_step1"))              # off unless configured
    with pytest.raises(FileNotFoundError):
        load_checkpoint(os.path.join(out, "ckpt_step1"), _Tiny(), None, None)   # snapshots are not resumable


def test_train_subset_manifest_selects_exactly_the_frozen_studies(tmp_path):
    rows = [{"rank": 0, "study_id": "s1", "patient_id": "p1", "split": "train", "n_images": 1,
             "views": ["PA"], "findings_words": 3},
            {"rank": 1, "study_id": "s2", "patient_id": "p1", "split": "train", "n_images": 1,
             "views": ["PA"], "findings_words": 4}]
    path = str(tmp_path / "pilot.jsonl")
    sha = SB.write_manifest(path, rows, {"name": "pilot"})
    # residual filled with whole patients, fewest first; an unreachable residual is an error
    c3 = {p: [f"{p}{i}" for i in range(3)] for p in "ab"}          # two patients with 3 studies
    one = {"a": ["a0"], "b": ["b0"]}
    assert SB._fill_residual(list("abc"), {**one, "c": ["c0", "c1"]}, 2) == ["c"]        # fewest patients
    assert SB._fill_residual(list("abc"), {**one, "c": ["c0", "c1", "c2"]}, 2) == ["a", "b"]
    assert SB._fill_residual(["a"], c3, 0) == []
    with pytest.raises(ValueError, match="cannot fill"):
        SB._fill_residual(list("ab"), c3, 2)                       # 3 + 3 never sums to 2
    with pytest.raises(ValueError, match="cannot fill"):
        SB.select({"p1": ["a", "b"]}, 1)
    counts = {"t1": ["a", "b", "c"], "t2": ["d", "e", "f"], **{f"s{i}": [f"x{i}"] for i in range(4)}}
    for seed in range(6):                      # every order reaches exactly 4 with whole patients
        sel = SB.select(counts, 4, seed=seed)
        assert len(sel["studies"]) == 4
        assert sorted(sel["studies"]) == sorted(s for p in sel["patients"] for s in counts[p])
    assert SB.read_manifest(path)[1] == sha


def test_frozen_path_digest_depends_on_weights_only_not_on_dtype():
    from factroute.models.medgemma import MedGemmaBackbone

    def backbone(dtype, source=None):
        bb = MedGemmaBackbone.__new__(MedGemmaBackbone)
        bb._vision_tower, bb._projector = torch.nn.Linear(6, 6).to(dtype), torch.nn.Linear(6, 6).to(dtype)
        if source is not None:                       # same values, stored in another dtype
            bb._vision_tower.load_state_dict(source._vision_tower.state_dict())
            bb._projector.load_state_dict(source._projector.state_dict())
        return bb
    torch.manual_seed(0)
    a = backbone(torch.bfloat16)                     # the real model is loaded in bf16
    d = a.frozen_path_digest()
    assert d["n_tensors"] == 4 and d["n_params"] == 2 * (36 + 6) and len(d["sha256"]) == 64
    assert backbone(torch.bfloat16, a).frozen_path_digest()["sha256"] == d["sha256"]   # same weights
    assert backbone(torch.float32, a).frozen_path_digest()["sha256"] == d["sha256"]    # bf16 -> fp32 is exact
    assert backbone(torch.bfloat16).frozen_path_digest()["sha256"] != d["sha256"]      # other weights
    c = backbone(torch.bfloat16, a)
    with torch.no_grad():
        c._projector.weight[0, 0] += 1.0
    assert c.frozen_path_digest()["sha256"] != d["sha256"]            # a changed tensor changes the digest


def test_monitor_subset_allows_valid_zero_label_studies_and_refuses_foreign_or_labelled_missing():
    import importlib.util
    spec = importlib.util.spec_from_file_location("phase3a_monitor", "scripts/phase3a_monitor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    e1 = make_entry(patient="p1", study="s1", labels={"edema": 1.0})
    e2 = make_entry(patient="p2", study="s2", labels={})               # all cells unknown
    e3 = make_entry(patient="p3", study="s3", labels={"edema": 1.0})   # labelled but omitted from sheet
    by_id = {"s1": e1, "s2": e2, "s3": e3}
    selected, info = mod.resolve_subset_studies(
        ["s1"], by_id, [{"study_id": "s1"}, {"study_id": "s2"}], "val", "mon.jsonl", "a" * 64)
    assert selected == ["s1"]
    assert info["n_studies_manifest"] == 2 and info["n_studies"] == 1
    assert info["n_zero_label_absent_from_sheet"] == 1 and info["zero_label_study_ids"] == ["s2"]
    with pytest.raises(SystemExit, match="not in the val manifest"):
        mod.resolve_subset_studies(["s1"], by_id, [{"study_id": "foreign"}], "val", "mon.jsonl", "a" * 64)
    with pytest.raises(SystemExit, match="labelled studies of the subset have no sheet rows"):
        mod.resolve_subset_studies(["s1"], by_id, [{"study_id": "s3"}], "val", "mon.jsonl", "a" * 64)
