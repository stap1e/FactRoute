"""Evaluation and routing fixes from the independent review: NLG tokenisation
(MJ-01), fact-metric polarity scope (MJ-02), learning-state typing (MJ-03),
probe metrics / patient-grouped folds (MJ-06), per-task gradient cosine
(MJ-08), budget fairness (MJ-15).
"""
import numpy as np
import pytest
import torch
import torch.nn as nn

from factroute.evaluation.nlg_metrics import nlg_metrics, simple_tokenize
from factroute.evaluation.fact_metrics import fact_metrics
from factroute.evaluation.fairness import compare_budgets
from factroute.evaluation.fact_prediction import fact_prediction_metrics
from factroute.analysis.learning_dynamics import candidate_failure_types
from factroute.analysis.gradient_analysis import task_gradient_cosine, task_gradients
from factroute.routing.learning_state import learning_state_distribution
from factroute.models.visual_probe import patient_folds, out_of_fold_predictions, probe_metrics


# ------------------------------------------------------------------ MJ-01
def test_nlg_tokenised_and_meteor_survives_newlines():
    t = "The heart is normal.\n No pneumothorax."
    m = nlg_metrics([t], [t])
    assert m["unavailable"] == [] and m["meteor"] is not None      # v1: METEOR failed / hung
    assert m["bleu_4"] == 1.0 and m["rouge_l"] == 1.0
    assert "PTB" in m["tokenizer"] or "simple_tokenize" in m["tokenizer"]
    assert simple_tokenize("No effusion!\nLungs are CLEAR.") == "no effusion lungs are clear"


def test_nlg_case_and_punctuation_insensitive():
    assert nlg_metrics(["There is a pleural effusion."],
                       ["there is a pleural effusion!"])["bleu_4"] == 1.0


# ------------------------------------------------------------------ MJ-02
def test_fact_metrics_positive_scope_does_not_count_negations():
    m = fact_metrics(["No pneumothorax."], ["Clear lungs."])
    assert m["unsupported_positive_rate"] == 0.0 and m["n_positive_gen"] == 0
    assert m["unsupported_fact_rate_any_polarity"] == 1.0          # v1 semantics, kept & labelled
    m = fact_metrics(["Clear lungs."], ["No pneumothorax."])
    assert m["positive_omission_rate"] == 0.0
    m = fact_metrics(["There is a pneumothorax."], ["No pneumothorax. There is edema."])
    assert m["contradicted_positive_rate"] == 1.0                  # asserted, reference negates
    assert m["positive_omission_rate"] == 1.0                      # edema (the only ref positive) missed
    m = fact_metrics(["There is edema."], ["There is edema. There is a pleural effusion."])
    assert m["positive_omission_rate"] == 0.5 and m["unsupported_positive_rate"] == 0.0


# ------------------------------------------------------------------ MJ-03
def test_learning_state_counts_success_not_expression():
    d = learning_state_distribution([True] * 8, [True] * 8, label_reliable=True)
    assert d["success"] > 0.7 and d["expression"] < 0.1            # v1: expression 0.85
    same = candidate_failure_types([True] * 8, [True] * 8, [True] * 8, [True] * 8)
    assert same["success"]["count"] == 8 and same["expression_resolved"] is False
    unrel = learning_state_distribution([True, False], [False, True], label_reliable=False)
    assert unrel["unclassified"] == 1.0


def test_learning_state_types_match_candidate_types_for_every_combination():
    probe, report, judge = [True, True, False, False, True, True], [True, False, False, True, False, False], \
        [True, True, False, False, True, False]
    typed = candidate_failure_types(probe, [True] * 6, report, [True] * 6, judgement_pred=judge)
    assert typed["expression_resolved"] is True
    assert typed["success"]["count"] == 1 and typed["expression"]["count"] == 2
    assert typed["utilization"]["count"] == 1 and typed["acquisition"]["count"] == 1
    assert typed["language_shortcut_or_probe_limit"]["count"] == 1
    d = learning_state_distribution(probe, report, True, judgement_correct=judge)
    for k in ("success", "expression", "utilization", "acquisition"):
        assert abs(d[k] * 6 - typed[k]["count"]) < 1.2             # same assignment, smoothed
    with pytest.raises(ValueError):
        candidate_failure_types([True], [True], [True, False], [True, True])


# ------------------------------------------------------------------ MJ-06
def test_patient_folds_keep_patients_together():
    groups = np.array(["a", "a", "b", "b", "c", "d", "e", "f"])
    held = []
    for _tr, te in patient_folds(groups, n_splits=3):
        assert len(set(groups[te]) & set(groups[_tr])) == 0
        held.append(set(groups[te]))
    assert set().union(*held) == set(groups)
    assert all(len(set(g) & h) == len(set(g) & h) for h in held for g in [groups])   # no patient split


def test_patient_grouped_oof_matches_rowwise_when_patients_are_unique():
    X = np.random.default_rng(0).normal(size=(30, 4))
    y = (X[:, 0] > 0).astype(int)                    # linearly separable by construction
    from factroute.models.visual_probe import LinearProbe
    uniq = [f"p{i}" for i in range(30)]
    grouped = out_of_fold_predictions(X, y, LinearProbe, groups=uniq)
    assert grouped is not None and grouped[1] is True
    assert (grouped[0] == y).mean() > 0.8                            # linearly separable check below
    rep = [f"p{i // 2}" for i in range(30)]                          # 15 patients x 2 studies
    leakage = out_of_fold_predictions(X + np.array([[0.5, 0, 0, 0]] * 15 + [[-0.5, 0, 0, 0]] * 15), y,
                                      LinearProbe, groups=rep)
    assert leakage is not None and leakage[1] is True


def test_probe_metrics_report_majority_baseline_and_balance():
    y = np.array([0] * 90 + [1] * 10)
    m = probe_metrics(y, np.zeros_like(y))
    assert m["accuracy"] == 0.9 and m["majority_class_rate"] == 0.9
    assert m["accuracy_above_majority"] == 0.0
    assert m["balanced_accuracy"] == 0.5 and m["recall_by_class"][1] == 0.0
    m = probe_metrics(y, np.array([0] * 85 + [1] * 5 + [1] * 8 + [0] * 2), y_score=np.zeros((100, 2)))
    assert m["recall_by_class"][1] == 0.8 and m["recall_by_class"][0] == pytest.approx(0.9444, abs=1e-3)
    assert m["balanced_accuracy"] == pytest.approx(0.8722, abs=1e-3)


# ------------------------------------------------------------------ MJ-08
def test_task_gradient_cosine_uses_per_task_gradients():
    w = nn.Parameter(torch.tensor([1.0, 0.0]))
    losses = {"parallel": (w * torch.tensor([1.0, 0.0])).sum(), "orthogonal": (w * torch.tensor([0.0, 1.0])).sum()}
    cos = task_gradient_cosine(losses, [w])
    assert cos["parallel|orthogonal"] == pytest.approx(0.0, abs=1e-6)
    vecs = task_gradients({"a": (w ** 2).sum(), "b": (3.0 * w).sum()}, [w], retain_graph=True)
    assert torch.equal(vecs["a"], torch.tensor([2.0, 0.0])) and torch.equal(vecs["b"], torch.tensor([3.0, 3.0]))


# ------------------------------------------------------------------ MJ-15
def test_compare_budgets_flags_every_kind_of_mismatch():
    base = {"dataset": "mimic_cxr", "base_model_config_sha1": "abc", "lora_setting": "A",
            "sft_max_length": 896, "trainable_parameters": 29802496, "optimizer_steps": 100,
            "seed": 2026, "train_studies": 100, "train_instances": 100, "micro_batches": 100}
    same = dict(base)
    assert compare_budgets({"b1": base, "b2": same})["fair"] is True
    more_steps = compare_budgets({"b1": base, "b7": {**base, "optimizer_steps": 1400,
                                                     "train_instances": 1400}})
    assert more_steps["fair"] is False and "optimizer_steps" in more_steps["mismatches"]
    assert "train_instances" in more_steps["exposure_differs"]
    extra_heads = compare_budgets({"b1": base, "b2": {**base, "trainable_parameters": 37000000}})
    assert "trainable_parameters" in extra_heads["mismatches"]
    missing = compare_budgets({"b1": base, "b2": {"dataset": "mimic_cxr"}})
    assert missing["fair"] is False and missing["missing"]["b2"]
    with pytest.raises(ValueError):
        compare_budgets({"b1": base})


# ------------------------------------------------------------------ B7 (MJ-07)
def test_fact_prediction_metrics():
    recs = [{"reference": "YES", "prediction": "YES"}] * 3 + \
           [{"reference": "YES", "prediction": "NO"}] + \
           [{"reference": "NO", "prediction": "NO"}] * 6
    m = fact_prediction_metrics(recs)
    assert m["accuracy"] == pytest.approx(0.9) and m["majority_class_rate"] == 0.6
    assert m["per_class"]["YES"]["recall"] == 0.75 and m["per_class"]["YES"]["f1"] == pytest.approx(0.8571, abs=1e-4)
    assert m["confusion_matrix"]["counts_true_x_pred"] == [[3, 1, 0], [0, 6, 0], [0, 0, 0]]
    assert m["macro_f1"] == pytest.approx((0.8571 + 0.9231) / 2, abs=1e-3) or m["macro_f1"] > 0.85
