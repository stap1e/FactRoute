"""Independent visual probes (spec §12.1): frozen features -> linear/MLP head.

The probe NEVER touches the backbone (frozen by construction — we only read
cached features), trains on train-split features only, selects on val, and
supports out-of-fold predictions on the train set so learning-state estimates
(§14.1) are not inflated by probe overfitting.

Review MJ-06: out-of-fold folds are split by PATIENT, not by row. MIMIC-CXR
has 25,326 patients with several studies; with row-wise KFold a study's
same-patient sibling images can sit in the training fold of the probe that
predicts it, inflating the OOF estimate. Requires `groups` (patient ids).

What a probe measures: linear separability of the STORED LABEL of the
reference report in a frozen image representation. It is not image truth, and
on MIMIC-CXR the backbone saw the corpus in pre-training.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


class LinearProbe:
    sklearn = True

    def __init__(self, C_=1.0, max_iter=1000, seed=2026):
        self.clf = LogisticRegression(C=C_, max_iter=max_iter, random_state=seed)

    def fit(self, X, y):
        self.clf.fit(np.asarray(X), np.asarray(y))
        return self

    def predict(self, X):
        return self.clf.predict(np.asarray(X))

    def predict_proba(self, X):
        return self.clf.predict_proba(np.asarray(X))


class MLPProbe(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=256, lr=1e-3, epochs=50, seed=2026):
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, n_classes))
        self.lr, self.epochs = lr, epochs

    def fit(self, X, y, verbose=False):
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        y = torch.as_tensor(np.asarray(y), dtype=torch.long)
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr)
        self.train()
        for _ep in range(self.epochs):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(self.net(X), y)
            loss.backward()
            opt.step()
            if verbose:
                print(f"probe loss {loss.item():.4f}")
        self.eval()
        return self

    def predict(self, X):
        with torch.no_grad():
            X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
            return self.net(X).argmax(-1).numpy()


def patient_folds(groups, n_splits=5, seed=2026):
    """Yield (train_idx, held_out_idx) with PATIENT-disjoint folds: every
    group (patient) appears in exactly one held-out fold."""
    groups = np.asarray(groups)
    unique = np.unique(groups)
    n_splits = int(min(n_splits, len(unique)))
    if n_splits < 2:
        return []
    order = np.random.default_rng(seed).permutation(unique)
    for k in range(n_splits):
        held = set(order[k::n_splits].tolist())
        test_mask = np.isin(groups, list(held))
        yield np.flatnonzero(~test_mask), np.flatnonzero(test_mask)


def out_of_fold_predictions(X, y, make_probe, n_splits=5, seed=2026, groups=None):
    """Out-of-fold predictions on the TRAIN set (probe-overfit guard, §12.1).

    Without `groups` (patient ids) the folds are ROW-wise — allowed only for
    sources with one study per patient; the result then carries
    patient_grouped=False. Returns None when there are not two classes or
    fewer than 4 rows (caller must handle).
    """
    X, y = np.asarray(X), np.asarray(y)
    n = len(y)
    if len(np.unique(y)) < 2 or n < 4:
        return None
    oof = np.full(n, -1)
    if groups is None:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(n)
        folds = [idx[k::n_splits] for k in range(min(n_splits, n))]
        patient_grouped = False
    else:
        folds = None
        patient_grouped = True

    def _fit_predict(tr, te):
        ytr = y[tr]
        if len(np.unique(ytr)) < 2:                # fold without both classes
            return np.full(len(te), np.bincount(ytr).argmax())
        return make_probe().fit(X[tr], ytr).predict(X[te])

    if groups is None:
        for te in folds:
            tr = np.setdiff1d(idx, te)
            oof[te] = _fit_predict(tr, te)
    else:
        for tr, te in patient_folds(groups, n_splits=n_splits, seed=seed):
            oof[te] = _fit_predict(tr, te)
    if (oof < 0).any():
        return None                                 # a group-fold left rows out
    return oof, patient_grouped


def probe_metrics(y_true, y_pred, y_score=None):
    """Accuracy, balanced accuracy, per-class recall, majority-class rate and
    (binary, with scores) ROC-AUC. Accuracy alone is uninformative for
    conditions with a strong class imbalance."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes = np.unique(y_true)
    n = len(y_true)
    rec = {int(c): round(float((y_pred[y_true == c] == c).mean()), 4) for c in classes if (y_true == c).any()}
    out = {"n": int(n), "accuracy": round(float((y_pred == y_true).mean()), 4),
           "balanced_accuracy": round(float(np.mean(list(rec.values()))), 4) if rec else None,
           "recall_by_class": rec,
           "majority_class_rate": round(float(np.bincount(y_true.astype(int)).max() / n), 4)}
    out["accuracy_above_majority"] = round(out["accuracy"] - out["majority_class_rate"], 4)
    if y_score is not None and len(classes) == 2:
        try:
            out["roc_auc"] = round(float(roc_auc_score(y_true, np.asarray(y_score)[:, 1])), 4)
        except ValueError:
            out["roc_auc"] = None
    return out
