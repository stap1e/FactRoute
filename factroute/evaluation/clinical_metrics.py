"""Clinical metrics (spec §16.2): CheXbert binarised micro/macro F1/P/R.

Binarisation: CheXbert status 1 (positive) -> positive; 2/3/0 (negative,
uncertain, blank) -> not-positive. Reported over the 5 classic observations
(enlarged_cardiomediastinum, cardiomegaly, edema, consolidation,
pneumonia... we use the 5 CheXpert-main set: ec, cardiomegaly, edema,
consolidation, pleural_effusion) by default — configurable.

Honesty rules: every metric record names the extractor, its checkpoint and
config; if the checkpoint is missing the metric is 'unavailable' (raised),
never approximated by a custom proxy.
"""
import numpy as np
import torch

from .. import constants as C
from .vendor.chexbert_tool import CheXbert

DEFAULT_CHEXBERT_PATH = "stanford/chexbert/chexbert.pth"
BERT_PATH = "bert-base-uncased"
MAIN_OBSERVATIONS = ["enlarged_cardiomediastinum", "cardiomegaly", "edema",
                     "consolidation", "pleural_effusion"]
# CheXbert head order == C.CONDITIONS order for heads 0..12; no_finding separate.
POSITIVE_STATUS = 1


class CheXbertLabeler:
    def __init__(self, ckpt_zoo_dir, device="cuda", batch_size=32):
        self.model = CheXbert(ckpt_zoo_dir, BERT_PATH, DEFAULT_CHEXBERT_PATH,
                              device=device)
        self.model.to(device)
        self.batch_size = batch_size
        self.provenance = {"extractor_name": "chexbert",
                           "checkpoint": DEFAULT_CHEXBERT_PATH,
                           "bert_path": BERT_PATH,
                           "configuration_hash": "vendored-unchanged",
                           "label_batch_size": batch_size}

    def label(self, reports):
        """reports: list[str] -> np.ndarray (n, 14) of CheXbert statuses.

        The vendored model pads every report of one call to the longest one
        and runs them in a single forward; a whole evaluation set (1,131
        generated reports of up to 256 new tokens) does not fit next to the
        evaluated model on one card, so the forward is chunked. Padding is
        masked, so the statuses do not depend on the chunking (checked on
        real reports by tests/test_clinical_metrics_gpu.py).
        """
        reports = list(reports)
        with torch.no_grad():
            preds = np.concatenate([self.model(reports[i:i + self.batch_size]).cpu().numpy()
                                    for i in range(0, len(reports), self.batch_size)]) \
                if reports else np.zeros((0, 14), dtype=np.int64)
        full = np.zeros((len(reports), len(C.CONDITIONS)), dtype=int)
        full[:, :13] = preds[:, :13]
        full[:, 13] = preds[:, 13]       # no_finding: 2-way head (0/1)
        return full


def binarised_prf(pred_statuses, ref_statuses, conditions=None):
    """Per-condition + micro/macro P/R/F1 on the binarised positive class."""
    conditions = conditions or MAIN_OBSERVATIONS
    idx = [C.CONDITIONS.index(c) for c in conditions]
    p_, r_, f1s = [], [], []
    tp = fp = fn = 0
    for j in idx:
        pred = pred_statuses[:, j] == POSITIVE_STATUS
        ref = ref_statuses[:, j] == POSITIVE_STATUS
        tp_c = int((pred & ref).sum()); fp_c = int((pred & ~ref).sum())
        fn_c = int((~pred & ref).sum())
        tp += tp_c; fp += fp_c; fn += fn_c
        prec = tp_c / (tp_c + fp_c) if tp_c + fp_c else 0.0
        rec = tp_c / (tp_c + fn_c) if tp_c + fn_c else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        p_.append(prec); r_.append(rec); f1s.append(f1)
    micro_p = tp / (tp + fp) if tp + fp else 0.0
    micro_r = tp / (tp + fn) if tp + fn else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0
    return {
        "conditions": conditions,
        "per_condition_f1": dict(zip(conditions, [round(x, 4) for x in f1s])),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_precision": round(float(np.mean(p_)), 4),
        "macro_recall": round(float(np.mean(r_)), 4),
        "micro_f1": round(micro_f1, 4),
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
    }
