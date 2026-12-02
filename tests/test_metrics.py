"""Metrics correctness (spec §16) on toy data."""
import numpy as np

from factroute.evaluation.nlg_metrics import nlg_metrics
from factroute.evaluation.fact_metrics import fact_metrics
from factroute.evaluation.clinical_metrics import binarised_prf
from factroute.evaluation.bootstrap import cluster_bootstrap
from factroute.data.report_parser import (split_sentences, parse_report,
                                          sentence_polarity)
from factroute.analysis.learning_dynamics import candidate_failure_types
from factroute.analysis.image_intervention import (blank_image, noise_image,
                                                   visual_dependency_gap)


def test_nlg_identical_texts():
    m = nlg_metrics(["the heart is normal"], ["the heart is normal"])
    assert m["bleu_4"] > 0.9 and m["rouge_l"] > 0.9


def test_nlg_disjoint_texts_score_low():
    m = nlg_metrics(["alpha beta"], ["gamma delta epsilon"])
    assert m["bleu_4"] == 0.0


def test_fact_metrics_counts():
    ref = "There is a pleural effusion. No pneumothorax."
    hyp_missing = "No pneumothorax."                      # omitted effusion
    hyp_extra = "There is a pleural effusion. No pneumothorax. Fracture seen."
    m1 = fact_metrics([hyp_missing], [ref])
    assert m1["omission_rate"] > 0
    m2 = fact_metrics([hyp_extra], [ref])
    assert m2["unsupported_fact_rate"] > 0


def test_binarised_prf_perfect():
    st = np.zeros((4, 14), dtype=int)
    st[:, C().index("pleural_effusion")] = 1
    assert binarised_prf(st, st.copy())["micro_f1"] == 1.0


def C():
    from factroute import constants
    return constants.CONDITIONS


def test_binarised_prf_partial():
    pred = np.zeros((2, 14), dtype=int)
    ref = np.zeros((2, 14), dtype=int)
    from factroute import constants as C
    j = C.CONDITIONS.index("cardiomegaly")
    pred[0, j] = 1; ref[1, j] = 1               # one FP + one FN
    r = binarised_prf(pred, ref)
    assert r["macro_f1"] == 0.0 and r["micro_precision"] == 0.0


def test_cluster_bootstrap_ci():
    rng = np.random.default_rng(0)
    recs = [{"v": float(rng.normal(1, 0.1))} for _ in range(50)]
    out = cluster_bootstrap(recs, lambda rs: np.mean([r["v"] for r in rs]),
                            n_boot=200)
    assert out["ci95_low"] < out["point"] < out["ci95_high"]


def test_parser_negation_and_uncertainty():
    assert sentence_polarity("There is no effusion.")[0] == "absent"
    assert sentence_polarity("Effusion cannot be excluded")[0] == "uncertain"
    sents = split_sentences("A. B")
    assert len(sents) == 2


def test_parser_mentions():
    text = "Small right pleural effusion. No pneumothorax."
    mentions, flags = parse_report(text)
    conds = {m["cond"]: m for m in mentions}
    assert conds["pleural_effusion"]["polarity"] == "present"
    assert conds["pleural_effusion"]["laterality"] == "right"
    assert conds["pneumothorax"]["polarity"] == "absent"


def test_candidate_failure_types():
    c = candidate_failure_types(
        probe_pred=[True, True, False, False],
        probe_ok_mask=[True] * 4,
        report_pred=[True, False, False, True],
        report_ok_mask=[True] * 4)
    assert c["success"]["count"] == 1
    assert c["utilization"]["count"] == 1
    assert c["acquisition"]["count"] == 1
    assert c["language_shortcut_or_probe_limit"]["count"] == 1


def test_intervention_images():
    b = blank_image()
    assert b.size == (896, 896)
    n = noise_image(seed=1)
    assert n.size == (896, 896)
    assert visual_dependency_gap(0.8, 0.5) == 0.3


def test_chexbert_labeler_chunks_the_forward(monkeypatch):
    """The vendored model runs one padded batch per call; the labeler chunks it."""
    import torch
    import zlib
    from factroute.evaluation import clinical_metrics as CM

    class _FakeCheXbert:
        def __init__(self):
            self.batches = []

        def to(self, device):
            return self

        def __call__(self, reports):
            self.batches.append(len(reports))
            reports[:] = [r.strip() for r in reports]     # the real model mutates its input
            return torch.tensor([[zlib.crc32(r.encode()) % 4] * 14 for r in reports])

    monkeypatch.setattr(CM, "CheXbert", lambda *a, **k: _FakeCheXbert())
    reports = [f"report {i} " for i in range(70)]
    lab = CM.CheXbertLabeler("ckpt", device="cpu", batch_size=32)
    out = lab.label(reports)
    assert lab.model.batches == [32, 32, 6]
    assert out.shape == (70, 14) and reports[0] == "report 0 "
    lab.batch_size = 70
    assert (lab.label(reports) == out).all()
    assert lab.provenance["label_batch_size"] == 32
    assert lab.label([]).shape == (0, 14)
