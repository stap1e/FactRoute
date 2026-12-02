"""M0 visual dependency (task B): sequence scoring, interventions, matched pairs,
metrics — all without a model (fake scorers, tiny images).

What is pinned down: candidates are scored as whole token sequences; every
condition records which image it used; swaps never come from the same patient or
another split; a negative side is always an EXPLICIT negative; non-target
disturbance counts only observations whose truth is known and equal; the text
snapshots used for training dynamics are not resumable.
"""
import json
import math
import os

import pytest
import torch
from PIL import Image

from conftest import make_entry, SimpleNamespace
from factroute.models.candidate_scoring import (continuation_ids, sequence_log_probs,
                                                normalise_scores, candidate_probabilities)
from factroute.data import label_semantics as LS
from factroute.data import matched_pairs as MP
from factroute.evaluation import visual_dependency as VD
from factroute.training.checkpoint import load_checkpoint
from factroute.training.trainer import Trainer

RED, BLUE, GREEN = (255, 0, 0), (0, 0, 255), (0, 255, 0)


# ------------------------------------------------------------ sequence scoring
class CharTokenizer:
    """One token per character: 'UNCERTAIN' is nine tokens, not one."""

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(c) % 1000 + 10 for c in text])


class MergingTokenizer:
    """Tokenisation of prompt + candidate changes the prompt's own tokens."""

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[len(text)])


def test_continuation_ids_cover_the_whole_candidate():
    tok = CharTokenizer()
    assert continuation_ids(tok, "Q?", "UNCERTAIN") == [ord(c) % 1000 + 10 for c in "UNCERTAIN"]
    assert continuation_ids(tok, "Q?", "NO") == [ord(c) % 1000 + 10 for c in "NO"]
    with pytest.raises(ValueError, match="continuation"):
        continuation_ids(MergingTokenizer(), "Q?", "NO")


def test_sequence_log_probs_match_the_definition():
    V = 5
    ids = torch.tensor([[1, 2, 3, 4, 0], [1, 2, 3, 0, 0]])
    uniform = torch.zeros(2, 5, V)
    out = sequence_log_probs(uniform, ids, [2, 2], [4, 3])
    assert out[0] == pytest.approx(2 * -math.log(V))          # tokens 3 and 4 of row 0
    assert out[1] == pytest.approx(1 * -math.log(V))          # token 3 of row 1
    peaked = torch.full((2, 5, V), -40.0)
    peaked[0, 1, 3] = peaked[0, 2, 4] = 40.0                  # predicts 3 then 4 with certainty
    peaked[1, 1, 3] = 40.0
    out = sequence_log_probs(peaked, ids, [2, 2], [4, 3])
    assert out[0] == pytest.approx(0.0, abs=1e-6) and out[1] == pytest.approx(0.0, abs=1e-6)
    # pads are never scored, a wrong prefix is refused
    with pytest.raises(ValueError):
        sequence_log_probs(uniform, ids, [0, 2])
    with pytest.raises(ValueError):
        sequence_log_probs(uniform, ids, [2, 2], [2, 3])      # empty continuation
    with pytest.raises(ValueError):
        sequence_log_probs(uniform, ids[:, :4], [2, 2])


def test_score_normalisation_and_probabilities():
    s, n = [-1.0, -3.0, -6.0], [1, 1, 3]
    assert normalise_scores(s, n, "sum") == s
    assert normalise_scores(s, n, "mean") == [-1.0, -3.0, -2.0]
    with pytest.raises(ValueError):
        normalise_scores(s, n, "max")
    p = candidate_probabilities(s)
    assert sum(p) == pytest.approx(1.0) and p[0] > p[1] > p[2]
    assert candidate_probabilities([0.0, 0.0]) == [0.5, 0.5]


# ---------------------------------------------------------------- matched pairs
def study(sid, patient, explicit, split="train", views=("PA",)):
    """explicit: {cond: 1.0 | 0.0 | None}; the stored labels are the official
    convention with blanks folded into 0.0."""
    stored = {c: (0.0 if v is None else v) for c, v in explicit.items()}
    return make_entry(split=split, patient=patient, study=sid, labels=stored,
                      explicit_labels=dict(explicit), views=list(views))


PNEU, EFF, EDE = "pneumonia", "pleural_effusion", "edema"


def pool():
    merged = make_entry(split="train", patient="pe", study="merged", labels={PNEU: 0.0})
    return [
        study("pos", "pa", {PNEU: 1.0, EFF: 1.0, EDE: None}),            # target positive
        study("neg_far", "pb", {PNEU: 0.0, EFF: None, EDE: None}),        # explicit negative, far profile
        study("neg_near", "pc", {PNEU: 0.0, EFF: 1.0, EDE: None}),        # explicit negative, close profile
        study("neg_ap", "pd", {PNEU: 0.0, EFF: 1.0}, views=("AP",)),      # other view
        merged,                                                           # unresolved zero: never negative
        study("same_patient", "pa", {PNEU: 0.0}),                         # same patient as pos
    ]


def test_pairs_use_explicit_negatives_other_patients_and_one_split():
    entries = pool()
    pairs = MP.build_pairs(entries, PNEU, seed=1)
    assert pairs and all(p["negative_study_id"] != "merged" for p in pairs)
    assert all(p["negative_study_id"] != "same_patient" for p in pairs)
    assert all(p["split"] == "train" for p in pairs)
    assert MP.validate_pairs(pairs, {e.study_id: e for e in entries})
    forged = [dict(pairs[0], positive_study_id=pairs[0]["negative_study_id"],
                   negative_study_id=pairs[0]["positive_study_id"])]
    with pytest.raises(ValueError, match="expected"):
        MP.validate_pairs(forged, {e.study_id: e for e in entries})
    with pytest.raises(ValueError, match="ONE split"):
        MP.build_pairs(entries + [study("x", "px", {PNEU: 1.0}, split="test")], PNEU)


def test_pairs_match_view_then_profile_and_are_deterministic():
    entries = pool()
    pairs = MP.build_pairs(entries, PNEU, seed=1)
    pair = next(p for p in pairs if p["positive_study_id"] == "pos")
    assert pair["negative_study_id"] == "neg_near"            # same view, closest non-target profile
    assert pair["non_target_distance"] == 0 and pair["n_known_unchanged"] == 1
    assert [p["pair_id"] for p in pairs] == [p["pair_id"] for p in MP.build_pairs(entries, PNEU, seed=1)]
    relaxed = MP.build_pairs(entries, PNEU, seed=1, require_view=False)
    assert all(isinstance(p["same_view"], bool) for p in relaxed)
    iu_like = [study("a", "p1", {PNEU: 1.0}),
               make_entry(patient="p2", study="b", labels={PNEU: 0.0})]      # stored zero, no source
    assert MP.build_pairs(iu_like, PNEU) == []                 # no explicit negative: no pair
    assert MP.pair_quality([])["n_pairs"] == 0


def test_unknown_labels_are_never_known_unchanged():
    a = MP.label_profile(study("a", "p1", {PNEU: 1.0, EFF: 1.0, EDE: None}))
    b = MP.label_profile(study("b", "p2", {PNEU: 0.0, EFF: 1.0, EDE: None}))
    c = MP.label_profile(study("c", "p3", {PNEU: 0.0, EFF: 0.0, EDE: 1.0}))
    assert MP.known_unchanged(a, b, exclude=PNEU) == [EFF]     # edema unknown in both: excluded
    assert MP.known_unchanged(a, c, exclude=PNEU) == []
    assert MP.profile_distance(a, b, exclude=PNEU) == 0        # unknown == unknown counts as a match ...
    assert MP.profile_distance(a, c, exclude=PNEU) == 2        # ... only for the similarity ranking


# -------------------------------------------------------------- interventions
COLORS = {"s": RED, "other1": BLUE, "other2": GREEN}


def tiny_loader(entry):
    return [Image.new("RGB", (8, 8), COLORS.get(entry.study_id, (9, 9, 9)))]


def small_pool(n_others=2):
    e = study("s", "p0", {PNEU: 1.0, EFF: 0.0, EDE: None})
    e.image_paths = ["s.png"]
    out = [e]
    for sid, pat, expl, color in (("other1", "p1", {PNEU: 0.0, EFF: 0.0, EDE: None}, BLUE),
                                  ("other2", "p2", {PNEU: 1.0, EFF: 0.0}, GREEN))[:n_others]:
        o = study(sid, pat, expl)
        o.image_paths = [f"{sid}.png"]
        out.append(o)
    return e, out


def test_conditions_track_the_image_they_use():
    e, pool = small_pool()
    conds, skipped = VD.build_conditions(e, pool, pairs={}, seed=3, loader=tiny_loader)
    by = {c["name"]: c for c in conds}
    assert skipped == {}
    assert by[VD.CORRECT]["image_study_id"] == "s"
    assert by[VD.CORRECT]["image_fingerprints"] == by[VD.CORRECT]["study_fingerprints"]
    assert by[VD.NO_IMAGE]["images"] == [] and by[VD.NO_IMAGE]["image_study_id"] is None
    assert by[VD.NEUTRAL_IMAGE]["image_study_id"] is None and by[VD.NEUTRAL_IMAGE]["image_fingerprints"]
    for name in (VD.RANDOM_IMAGE, VD.SIMILAR_IMAGE):
        assert by[name]["image_patient_id"] != e.patient_id and by[name]["split"] == "train"
    assert by[VD.SIMILAR_IMAGE]["image_study_id"] == "other2"  # closest label profile (any polarity)
    again = {c["name"]: c for c in VD.build_conditions(e, pool, {}, seed=3, loader=tiny_loader)[0]}
    assert again[VD.RANDOM_IMAGE]["image_study_id"] == by[VD.RANDOM_IMAGE]["image_study_id"]
    pairs = MP.pairs_by_study(MP.build_pairs(pool, PNEU, seed=1))
    e1, pool1 = small_pool(n_others=1)                             # s is the only pneumonia positive
    pairs = MP.pairs_by_study(MP.build_pairs(pool1, PNEU, seed=1))
    matched = [c for c in VD.build_conditions(e1, pool1, pairs["s"], seed=3, loader=tiny_loader)[0]
               if c["name"] == VD.MATCHED_OPPOSITE]
    assert len(matched) == 1 and matched[0]["image_study_id"] == "other1"   # the explicit negative
    assert matched[0]["target"] == PNEU and matched[0]["non_target_eligible"] == [EFF]
    assert by[VD.MISLEADING_CONTEXT]["target"] == PNEU
    assert by[VD.MISLEADING_CONTEXT]["context"] == "Clinical history: no pneumonia."
    assert by[VD.NEUTRAL_CONTEXT]["context"] == VD.NEUTRAL_CONTEXT_TEXT
    assert "non_target_eligible" not in by[VD.CORRECT]            # the reference condition keeps everything
    with pytest.raises(ValueError, match="one split"):
        VD.build_conditions(e, pool + [study("t", "p9", {PNEU: 1.0}, split="test")], {}, loader=tiny_loader)
    with pytest.raises(ValueError, match="unknown conditions"):
        VD.build_conditions(e, pool, {}, conditions=("shuffled_image",), loader=tiny_loader)


def test_misleading_context_asserts_the_opposite_polarity():
    assert VD.misleading_context(EFF, LS.NEGATIVE) == "Clinical history: known pleural effusion."
    with pytest.raises(ValueError):
        VD.misleading_context(EFF, LS.UNCERTAIN)
    assert VD.question_for(EFF) == ("Based only on the supplied radiograph, is a pleural effusion "
                                    "visible? Answer with exactly one word: YES, NO, or UNCERTAIN.")


# ------------------------------------------------------- evaluation + metrics
IMAGE_ANSWER = {RED: {"pneumonia": "YES", "pleural_effusion": "NO"}}   # a "correct" image for study s


def red_yes_scorer(questions, images, context=None):
    """The red image answers study s's labels; any other or no image answers NO
    for everything; a context that denies / asserts a finding forces NO / YES."""
    out = []
    for q in questions:
        obs = "pneumonia" if "pneumonia" in q else "pleural_effusion"
        answer = (IMAGE_ANSWER.get(images[0].getpixel((0, 0)), {}) or {}).get(obs, "NO") if images else "NO"
        if context and context.startswith("Clinical history: no"):
            answer = "NO"
        elif context and context.startswith("Clinical history: known"):
            answer = "YES"
        lp = {"YES": [-0.1, -6.0, -6.0], "NO": [-6.0, -0.1, -6.0]}[answer]
        out.append({"candidates": ["YES", "NO", "UNCERTAIN"], "n_tokens": [1, 1, 9],
                    "log_prob": lp, "log_prob_per_token": lp,
                    "probabilities": candidate_probabilities(lp),
                    "argmax": max(range(3), key=lambda k: lp[k])})
    return out


def test_evaluate_records_identity_and_derives_the_metrics():
    e, pool = small_pool(n_others=1)                            # s is the only pneumonia positive
    res = VD.evaluate(red_yes_scorer, [e], pool, seed=3, loader=tiny_loader)
    recs = res["records"]
    assert {(r["study_id"], r["condition"]) for r in recs if r["condition"] == VD.CORRECT} == {("s", VD.CORRECT)}
    for r in recs:
        if r["condition"] in VD.IMAGE_SWAPS:
            assert r["image_patient_id"] != r["patient_id"]
        if r["condition"] == VD.NO_IMAGE:
            assert r["image_study_id"] is None
    s = VD.summarize(res)
    acc = s["conditions"][VD.CORRECT]["fact_accuracy"]
    assert acc["n"] == 2 and acc["accuracy"] == 1.0            # pneumonia YES, effusion NO
    g = s["conditions"][VD.NO_IMAGE]["visual_contribution_vs_correct_image"]
    assert g["n"] == 2 and g["mean"] > 0                        # the reference answer loses without the image
    assert s["conditions"][VD.NO_IMAGE]["fact_accuracy"]["accuracy"] == 0.5
    # target sensitivity: the positive study's image says YES, its matched negative's says NO
    sens = s["target_sensitivity"]
    assert sens["n_pairs"] == 1 and sens["sensitivity"] > 0.9
    # non-target disturbance: only observations with KNOWN and equal truth are counted
    d = s["conditions"][VD.MATCHED_OPPOSITE]["non_target_disturbance"]
    assert d["n_observations"] == 1                             # effusion is explicit negative in both
    # the misleading context turns every correct answer into the context's claim
    ce = s["context_effect"]
    assert ce["n"] == 2 and ce["follows_misleading_context_rate"] == 1.0
    # target-specific conditions: accuracy / G on the target only, disturbance on the rest
    mis = s["conditions"][VD.MISLEADING_CONTEXT]
    assert mis["n_records"] == 4 and mis["n_target_records"] == 2
    assert mis["fact_accuracy"]["n"] == 2 and mis["fact_accuracy"]["accuracy"] == 0.0
    assert mis["visual_contribution_vs_correct_image"]["n"] == 2
    assert mis["non_target_disturbance"]["n_observations"] == 2
    assert "report" not in s                                  # no generator was given
    assert res["pool_pairs"] and res["pool_pairs"][0]["split"] == "train"


def test_report_metrics_flag_abstention_and_shortening():
    text = "There is a focal consolidation."                     # 5 words: not an abstention
    gens = [{"study_id": "s", "condition": VD.CORRECT, "prediction": text,
             "reference": text, "n_images": 1},
            {"study_id": "s", "condition": VD.NO_IMAGE, "prediction": "None.",
             "reference": text, "n_images": 0}]
    m = VD.report_metrics(gens)
    assert m[VD.NO_IMAGE]["abstention_rate"] == 1.0 and m[VD.CORRECT]["abstention_rate"] == 0.0
    assert m[VD.CORRECT]["unsupported_positive_rate"] == 0.0
    assert m[VD.CORRECT]["positive_omission_rate"] == 0.0
    assert VD.is_abstention("No acute cardiopulmonary abnormality is seen.") is False   # a stated finding
    assert VD.is_abstention("")


def test_report_loss_increase_is_signed_condition_minus_correct():
    res = {"records": [], "pairs": [], "generations": [], "n_studies": 2,
           "report_losses": [{"study_id": "a", "condition": VD.CORRECT, "loss": 2.0},
                             {"study_id": "b", "condition": VD.CORRECT, "loss": 2.0},
                             {"study_id": "a", "condition": VD.NO_IMAGE, "loss": 2.5},
                             {"study_id": "b", "condition": VD.NO_IMAGE, "loss": 1.5},
                             {"study_id": "a", "condition": VD.RANDOM_IMAGE, "loss": 3.0}]}
    rl = VD.summarize(res)["report_loss"]
    assert rl[VD.NO_IMAGE]["mean_loss_increase_vs_correct_image"] == 0.0    # (+0.5 - 0.5) / 2
    assert rl[VD.RANDOM_IMAGE]["mean_loss_increase_vs_correct_image"] is None  # study sets differ
    assert "report_note" in VD.summarize({**res, "generations": [{"study_id": "a", "condition": VD.CORRECT,
                                                                   "prediction": "There is a pneumonia.",
                                                                   "reference": "There is a pneumonia."}]})


# ------------------------------------------------------ training-dynamics snapshots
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


def _data(n):
    g = torch.Generator().manual_seed(1)
    xs, ys = torch.randn(n, 3, generator=g), torch.randn(n, generator=g)
    items = [{"x": xs[i], "y": ys[i]} for i in range(n)]
    return items, lambda b: {"x": torch.stack([i["x"] for i in b]), "y": torch.stack([i["y"] for i in b])}


def test_trainer_snapshots_are_adapter_only_and_not_resumable(tmp_path):
    items, collate = _data(8)
    cfg = {"learning_rate": 0.05, "epochs": 2, "per_device_batch_size": 2,
           "gradient_accumulation_steps": 2, "warmup_ratio": 0.1, "num_workers": 0,
           "save_every_steps": 0, "snapshot_every_steps": 2}
    out = str(tmp_path / "run")
    steps = Trainer(_Tiny(), collate, items, out, cfg, seed=2026).fit()
    snap = os.path.join(out, "ckpt_step2")
    assert os.path.isdir(snap) and os.path.exists(os.path.join(snap, "w.pt"))
    meta = json.load(open(os.path.join(snap, "snapshot.json")))
    assert meta == {"step": 2, "resumable": False, "created": meta["created"]}
    assert not os.path.exists(os.path.join(snap, "trainer_state.pt"))
    with pytest.raises(FileNotFoundError):
        load_checkpoint(snap, _Tiny(), None, None)
    plain = str(tmp_path / "plain")
    Trainer(_Tiny(), collate, items, plain, dict(cfg, snapshot_every_steps=0), seed=2026).fit()
    assert not os.path.exists(os.path.join(plain, f"ckpt_step{steps}"))    # off by default
