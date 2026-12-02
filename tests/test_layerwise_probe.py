"""Layer-wise probing (task C): depth mapping, pooling, the verified question
span, cache keys, the extractor's stages, probe metrics with undefined-when-
unsupported rules, controls, and the candidate failure-state classifier. All
model-free (fake backbones, synthetic features)."""
import json

import numpy as np
import pytest
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score

from conftest import SimpleNamespace, FakeProcessor
from factroute.models import layer_features as LF
from factroute.models import probing
from factroute.models.medgemma import MedGemmaBackbone
from factroute.analysis import failure_states as FS


# ------------------------------------------------------------ depth and pooling
def test_layer_index_rounds_half_up_and_stays_inside_the_stack():
    assert [LF.layer_index(34, f) for f in (0.25, 0.5, 0.75, 1.0)] == [9, 17, 26, 34]
    assert [LF.layer_index(1, f) for f in (0.25, 0.5, 0.75, 1.0)] == [1, 1, 1, 1]
    for bad in (0.0, 1.5):
        with pytest.raises(ValueError):
            LF.layer_index(34, bad)


def test_pool_hidden_mean_and_max():
    h = torch.tensor([[1.0, 4.0], [3.0, 2.0], [100.0, 100.0]])
    mask = torch.tensor([True, True, False])
    assert LF.pool_hidden(h, mask, "mean").tolist() == [2.0, 3.0]
    assert LF.pool_hidden(h, mask, "max").tolist() == [3.0, 4.0]
    with pytest.raises(ValueError):
        LF.pool_hidden(h, mask, "cls")
    with pytest.raises(ValueError):
        LF.pool_hidden(h, torch.tensor([False, False, False]))


class BoiTokenizer:
    """<start_of_image> is ONE token (id 7); every other character is a token."""
    boi_token = "<start_of_image>"
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False, **kw):
        ids = []
        for i, part in enumerate(text.split(self.boi_token)):
            if i:
                ids.append(7)
            ids += [ord(c) % 1000 + 10 for c in part]
        return SimpleNamespace(input_ids=ids)


def test_question_span_is_verified_against_the_token_ids():
    proc = FakeProcessor()
    proc.tokenizer = BoiTokenizer()
    proc.full_image_sequence = "abc"
    proc.image_processor = SimpleNamespace(size={"height": 896, "width": 896},
                                           resample="BICUBIC", do_pan_and_scan=False,
                                           image_mean=[0.5, 0.5, 0.5], image_std=[0.25, 0.25, 0.25])
    bb = MedGemmaBackbone("unused")
    bb.processor = proc
    q = "Is there a pneumothorax?"
    prompt = proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}],
        add_generation_prompt=True, tokenize=False)
    full = proc.tokenizer(prompt.replace(proc.tokenizer.boi_token, proc.full_image_sequence),
                          add_special_tokens=False).input_ids
    start, end = bb.question_span(prompt, q, full)
    assert full[start:end] == proc.tokenizer(q, add_special_tokens=False).input_ids
    assert start == 3 + 1                                       # the boi expands to 3 tokens, then the space
    with pytest.raises(RuntimeError, match="cannot be verified"):
        bad = list(full)
        bad[start] = 0                                           # a corrupted question token is refused
        bb.question_span(prompt, q, bad)
    with pytest.raises(ValueError, match="not part"):
        bb.question_span(prompt, "not in the prompt", full)
    # the preprocessing and the cache key follow the processor
    prep = LF.preprocessing_config(proc)
    assert prep["size"] == {"height": 896, "width": 896} and prep["do_pan_and_scan"] is False
    assert prep["rescale_factor"] is None and prep["image_std"] == [0.25, 0.25, 0.25]


# ------------------------------------------------------------------ cache keys
def test_cache_key_changes_with_every_component():
    ck = {"base_model_config_sha1": "a" * 16, "adapter_sha1": "b" * 16}
    base = LF.cache_key("mimic_cxr", ck, (0.25, 0.5), "mean", {"size": 896}, ["edema"])
    same = LF.cache_key("mimic_cxr", dict(ck), [0.25, 0.5], "mean", {"size": 896}, ["edema"])
    assert base["sha1"] == same["sha1"]
    for other in (LF.cache_key("iu_xray", ck, (0.25, 0.5), "mean", {"size": 896}, ["edema"]),
                  LF.cache_key("mimic_cxr", {**ck, "adapter_sha1": "c" * 16}, (0.25, 0.5), "mean",
                               {"size": 896}, ["edema"]),
                  LF.cache_key("mimic_cxr", ck, (0.25, 0.5, 0.75), "mean", {"size": 896}, ["edema"]),
                  LF.cache_key("mimic_cxr", ck, (0.25, 0.5), "max", {"size": 896}, ["edema"]),
                  LF.cache_key("mimic_cxr", ck, (0.25, 0.5), "mean", {"size": 448}, ["edema"]),
                  LF.cache_key("mimic_cxr", ck, (0.25, 0.5), "mean", {"size": 896}, ["pneumonia"])):
        assert other["sha1"] != base["sha1"]
    scoped = LF.cache_key("mimic_cxr", ck, (0.25, 0.5), "mean", {"size": 896}, ["edema"],
                          scope={"limit_per_split": 40, "reports": False})
    assert scoped["sha1"] != base["sha1"]                  # contents differ -> another file
    assert LF.cache_filename("mimic_cxr", base["sha1"]) == f"features_mimic_cxr_layers_{base['sha1']}.npz"


def test_checkpoint_identity_hashes_base_and_adapter(tmp_path):
    (tmp_path / "config.json").write_text('{"model": "x"}')
    a = LF.checkpoint_identity(str(tmp_path))
    assert set(a) == {"base_model_config_sha1"}
    ad = tmp_path / "ckpt"
    ad.mkdir()
    (ad / "adapter_model.safetensors").write_bytes(b"weights-1")
    b = LF.checkpoint_identity(str(tmp_path), str(ad))
    assert b["adapter_name"] == "ckpt" and b["adapter_sha1"] != a["base_model_config_sha1"]
    (ad / "adapter_model.safetensors").write_bytes(b"weights-2")
    assert LF.checkpoint_identity(str(tmp_path), str(ad))["adapter_sha1"] != b["adapter_sha1"]


# ------------------------------------------------------------------- extractor
class FakeBackbone:
    """Records every call; hidden states encode positions, labels never enter."""
    device_name = "cpu"

    def __init__(self):
        self.calls = []
        self.processor = FakeProcessor()
        self.model = torch.nn.Linear(2, 2).requires_grad_(False)

    def extract_vision_and_projected(self, pixel_values):
        return torch.full((1, 4), float(pixel_values.shape[-1])), torch.full((1, 6), 2.0)

    def extract_hidden_states(self, images, question, fractions):
        self.calls.append(("hidden", len(images or []), question))
        T = 6
        layers = {f: torch.arange(T, dtype=torch.float32).unsqueeze(1).repeat(1, 5) + f for f in fractions}
        return {"n_layers": 4, "layers": layers,
                "image_mask": torch.tensor([True, True, True, False, False, False]),
                "question_span": (3, 6) if question is not None else None}

    def score_candidates(self, question, images):
        self.calls.append(("score", question))
        return {"probabilities": [0.2, 0.3, 0.5]}


def test_extractor_stages_and_label_independence():
    bb = FakeBackbone()
    ex = LF.StudyFeatureExtractor(bb, pooling="mean")
    img = [Image.new("RGB", (8, 8))]
    f = ex.study_features(img, {"edema": "Q-edema", "pneumonia": "Q-pneumonia"})
    assert set(f) == {"vision", "projected"} | {f"lm_imageTokens@{x}" for x in LF.DEPTH_FRACTIONS} \
        | {f"lm_questionTokens@{x}|{o}" for x in LF.DEPTH_FRACTIONS for o in ("edema", "pneumonia")} \
        | {"factqa|edema", "factqa|pneumonia"}
    assert f["vision"].tolist() == [8.0] * 4 and f["projected"].tolist() == [2.0] * 6
    assert f["lm_imageTokens@0.25"].tolist() == [1.25] * 5       # mean of 0,1,2 (+0.25) over image tokens
    assert f["lm_questionTokens@1.0|edema"].tolist() == [5.0] * 5  # mean of 3,4,5 (+1.0) over the question
    assert f["factqa|edema"].tolist() == pytest.approx([0.2, 0.3, 0.5])
    assert ("hidden", 1, None) in bb.calls and ("hidden", 1, "Q-edema") in bb.calls
    assert ("score", "Q-pneumonia") in bb.calls
    # the inputs depend on images and questions only: nothing label-shaped is ever passed
    assert all(len(call) <= 3 for call in bb.calls)
    mx = LF.StudyFeatureExtractor(bb, pooling="max").study_features(img)
    assert mx["lm_imageTokens@0.75"].tolist() == [2.75] * 5
    with pytest.raises(ValueError):
        LF.StudyFeatureExtractor(bb, pooling="sum")
    with pytest.raises(ValueError):
        ex.study_features([], None)
    assert ex.spec() == {"fractions": list(LF.DEPTH_FRACTIONS), "pooling": "mean",
                         "n_text_layers": 4,                       # recorded after extraction
                         "layer_indices": {0.25: 1, 0.5: 2, 0.75: 3, 1.0: 4}}


# ------------------------------------------------------------ probe metrics
def test_binary_metrics_undefined_without_class_support():
    m = probing.binary_metrics([0, 1, 0, 1], [0.1, 0.9, 0.4, 0.8])
    assert m["roc_auc"] == 1.0 and m["balanced_accuracy"] == 1.0 and m["macro_f1"] == 1.0
    assert m["auprc"] == 1.0 and m["recall_by_class"] == {0: 1.0, 1: 1.0}
    one = probing.binary_metrics([1, 1], [0.7, 0.9])
    assert one["roc_auc"] is None and one["balanced_accuracy"] is None and one["macro_f1"] is None
    assert one["undefined"] and one["n_positive"] == 2
    empty = probing.binary_metrics([], [])
    assert empty["n"] == 0 and empty["undefined"]
    const = probing.binary_metrics([0, 1], [0.5, 0.5])
    assert const["roc_auc"] is None and "roc_auc: constant score" in const["undefined"]


def test_calibration_is_computed_as_documented():
    c = probing.calibration([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert c["ece"] == pytest.approx(0.25) and c["brier"] == pytest.approx(0.085)
    assert sum(b["n"] for b in c["reliability"]) == 4
    assert probing.calibration([0, 1], [0.0, 1.0])["ece"] == 0.0


def _linear_data(seed=0, n=300, noise=0.1):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = y[:, None] * 2.0 + rng.normal(0, noise, (n, 3))
    return X, y


def test_probe_selection_uses_the_validation_split_only():
    X, y = _linear_data(1)
    Xv, yv = _linear_data(2, 80)
    Xte, yte = _linear_data(3, 80)
    probe, info = probing.fit_linear_probe(X, y, Xv, yv)
    assert info["C"] in probing.C_GRID and len(info["table"]) == len(probing.C_GRID)
    assert all("val_balanced_accuracy" in row for row in info["table"])
    m = probing.evaluate(probe, Xte, yte, info["threshold"])
    assert m["balanced_accuracy"] > 0.9
    _, info2 = probing.fit_linear_probe(X, y, Xv[:10], np.ones(10, dtype=int))   # one-class val
    assert info2["C"] == 1.0 and "one class" in info2["selection"]
    with pytest.raises(ValueError):
        probing.fit_linear_probe(X, np.ones(len(y), dtype=int), Xv, yv)
    thr = probing.select_threshold([0, 1, 0, 1], [0.2, 0.3, 0.7, 0.8])
    assert thr in (0.2, 0.3, 0.7, 0.8)


def test_controls_majority_prior_shuffled_and_oof():
    X, y = _linear_data(4)
    Xte, yte = _linear_data(5, 100)
    b = probing.baselines(y, yte)
    assert b["majority_class"]["balanced_accuracy"] == 0.5 and b["class_prior"]["roc_auc"] is None
    assert b["train_class_prior"] == round(float(y.mean()), 4)
    noise_X = np.random.default_rng(6).normal(size=(300, 5))
    s = probing.shuffled_label_probe(noise_X, y, noise_X[:100], y[:100], C=1.0, n_permutations=5)
    assert abs(s["balanced_accuracy"]["mean"] - 0.5) < 0.15
    groups = np.array([f"p{i // 3}" for i in range(len(y))])
    oof = probing.out_of_fold(None, X, y, groups, C=1.0)
    assert oof["available"] and oof["patient_grouped"]
    assert probing.out_of_fold(None, X, y, np.array(["p1"] * len(y)), C=1.0)["available"] is False


def test_probe_report_masks_ineligible_rows_and_flags_single_class():
    X, y = _linear_data(7)
    y = y.astype(int)
    y_mixed = y.copy()
    y_mixed[:20] = -9                                             # masked markers are dropped
    rep = probing.probe_report(X, y_mixed, X[:50], y[:50], X[50:100], y[50:100],
                               groups_tr=np.array([f"p{i}" for i in range(len(y))]),
                               n_permutations=2)
    assert rep["status"] == "OK" and rep["n_eligible"]["train"] == len(y) - 20
    assert rep["probe"]["kind"].startswith("logistic") and rep["feature_dimension"] == 3
    assert "shuffled_label_probe" in rep and rep["train_out_of_fold"]["patient_grouped"]
    single = probing.probe_report(X, np.ones(len(y), dtype=int), X[:5], y[:5], X[50:], y[50:])
    assert single["status"].startswith("NOT_TRAINABLE")


def test_fact_answer_and_report_statement_abstain_instead_of_guessing():
    probs = np.array([[0.1, 0.8, 0.1], [0.7, 0.1, 0.2], [0.2, 0.2, 0.6], [0.05, 0.05, 0.9]])
    m = probing.factqa_metrics(probs, [0, 1, 0, 1])
    assert m["abstention_rate"] == 0.5 and m["n"] == 4 and m["accuracy"] == 1.0
    r = probing.report_fact_metrics([1, 0, -1, -9], [1, 1, 0, 0])
    assert r["abstention_rate"] == 0.5 and r["accuracy"] == 0.5
    assert probing.hard_metrics([1, 1], [1, 1])["undefined"]


# ------------------------------------------------------- candidate states
def test_candidate_states_follow_the_definitions_and_never_force():
    S = FS.candidate_state
    assert S(False, False, False)["state"] == "acquisition_failure_candidate"
    assert S(False, False, True)["state"] == "acquisition_failure_candidate"   # downstream is moot
    assert S(True, False, True)["state"] == "utilization_failure_candidate"
    assert S(True, True, False)["state"] == "expression_failure_candidate"
    assert S(True, True, True)["state"] == "mastered_candidate"
    unknown = S(False, True, True)
    assert unknown["state"] == "unknown" and "conflicting" in unknown["reason"]
    assert S(True, None, True)["reason"] == "instrument_missing:decision"
    assert S(True, True, True, label_reliable=False)["reason"] == "unreliable_label"
    assert S(False, False, False, probe_reliable=False)["reason"] == "unreliable_probe"
    with pytest.raises(ValueError):
        S("yes", True, True)


def test_soft_assignment_and_aggregate_counts():
    s = FS.soft_assignment(0.9, 0.9, 0.9)
    assert sum(s["strengths"].values()) == pytest.approx(1.0)
    assert s["leading_state"] == "mastered_candidate" and s["uncertain"] is False
    u = FS.soft_assignment(0.5, 0.5, 0.5)
    assert u["leading_state"] == "unknown" and u["uncertain"] is True
    with pytest.raises(ValueError):
        FS.soft_assignment(1.2, 0.5, 0.5)
    rows = [{"probe": p, "decision": d, "report": r}
            for p, d, r in [(True, True, True), (True, False, True), (False, False, False),
                            (True, True, None), (False, True, True)]]
    c = FS.classify(rows)
    assert c["n"] == 5 and set(c["by_state"]) == set(FS.STATES)
    assert c["by_state"]["mastered_candidate"] == 1 and c["by_state"]["unknown"] == 2
    assert c["instrument_missing"] == {"report": 1}


def test_sklearn_balanced_accuracy_matches_the_old_probe_metric():
    """The old probe_metrics (kept for the legacy path) and the new hard metrics agree."""
    from factroute.models.visual_probe import probe_metrics
    y, p = np.array([0, 1, 1, 0, 1, 0]), np.array([0, 1, 0, 0, 1, 1])
    assert probe_metrics(y, p)["balanced_accuracy"] == round(balanced_accuracy_score(y, p), 4)
    assert probing.hard_metrics(y, p)["balanced_accuracy"] == round(balanced_accuracy_score(y, p), 4)


# ------------------------------------------------------- Phase 3A probe protocol
def _toy(n_pos=30, n_neg=30, seed=0, sep=1.5):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(size=(n_pos, 5)) + sep, rng.normal(size=(n_neg, 5)) - sep])
    y = np.array([1] * n_pos + [0] * n_neg)
    g = np.array([f"p{i // 2:03d}" for i in range(len(y))])          # two studies per patient
    return X, y, g


def test_select_c_by_cv_needs_both_classes_and_keeps_the_smaller_c_on_ties():
    X, y, g = _toy()
    best, table = probing.select_C_by_cv(X, y, g, n_folds=5)
    assert best in probing.C_GRID and len(table) == len(probing.C_GRID)
    assert all(row["cv_n"] == len(y) for row in table)               # every row scored out of fold
    assert table[0]["folds"] == 5
    # no signal -> identical scores -> the smallest C of the grid is kept
    X0, y0, g0 = _toy(sep=0.0, seed=3)
    best0, _ = probing.select_C_by_cv(X0, y0, g0, n_folds=5)
    scores = {row["C"]: row["cv_balanced_accuracy"] for row in probing.select_C_by_cv(X0, y0, g0)[1]}
    assert scores[best0] == max(scores.values())
    # one class only -> nothing selectable
    assert probing.select_C_by_cv(X0, np.ones(len(y0), dtype=int), g0)[0] is None


def test_probe_report_cv_selection_leaves_validation_untouched_and_skips_weak_support():
    X, y, g = _toy(n_pos=40, n_neg=40)
    Xv, yv, _ = _toy(n_pos=12, n_neg=12, seed=1)
    rep = probing.probe_report(X, y, Xv, yv, np.zeros((0, 5)), np.zeros((0,), dtype=int), groups_tr=g,
                               selection="cv", n_permutations=5, control_split="val", min_support={"val": 10})
    assert rep["status"] == "OK" and rep["selection"] == "cv"
    assert rep["fit"]["C"] in probing.C_GRID and "cross-validation" in rep["fit"]["selection"]
    assert "val_balanced_accuracy" not in rep["fit"]["table"][0]               # validation never ranked C
    assert rep["test"]["status"].startswith("NOT_AVAILABLE")
    assert rep["shuffled_label_probe"]["split"] == "val" and rep["shuffled_label_probe"]["n_permutations"] == 5
    assert rep["support_val"] == {"positive": 12, "negative": 12}
    weak = probing.probe_report(X, y, Xv, yv, np.zeros((0, 5)), np.zeros((0,), dtype=int), groups_tr=g,
                                selection="cv", control_split="val", min_support={"val": 20})
    assert weak["status"].startswith("NOT_TRAINABLE: val support") and "probe" not in weak


def test_cross_fitted_threshold_moves_off_half_under_class_imbalance():
    X, y, g = _toy(n_pos=160, n_neg=40, sep=0.8)           # 80 % positive, overlapping classes
    thr, info = probing.cross_fitted_threshold(X, y, g, C=1.0)
    assert info["status"] == "OK" and info["n_oof"] == len(y)
    assert thr > 0.5                                        # the fixed 0.5 rule favours the majority class
    assert info["at_threshold"]["balanced_accuracy"] >= info["at_0.5"]["balanced_accuracy"]
    # reported next to the preregistered fixed rule, which stays the primary one
    Xv, yv, _ = _toy(n_pos=20, n_neg=20, seed=1)
    rep = probing.probe_report(X, y, Xv, yv, np.zeros((0, 5)), np.zeros((0,), dtype=int), groups_tr=g,
                               selection="cv", n_permutations=2, control_split="val")
    cf = rep["cross_fitted_threshold"]
    assert cf["status"] == "OK" and cf["threshold"] > 0.5 and cf["val"]["threshold"] == cf["threshold"]
    assert rep["val"]["probe"]["threshold"] == 0.5 and "Youden" in cf["rule"]
    assert sum(sum(r) for r in cf["val"]["confusion_matrix"]["counts_true_x_pred"]) == len(yv)
