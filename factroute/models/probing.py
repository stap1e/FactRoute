"""Probe fitting and evaluation (task C).

A probe is a measurement instrument, not an oracle. Everything here works on
CACHED features, so the backbone cannot change while a probe is fitted.

Protocol
  * labels come from supervision-ELIGIBLE cells only (data.label_semantics):
    1 = positive, 0 = explicit negative, anything else = masked and dropped;
  * the probe is FIT on the train split; the regularisation C and (optionally)
    the decision threshold are chosen on the VALIDATION split only; the test
    split is scored once;
  * primary instrument: a linear (logistic) probe with mean-pooled features;
    the `max` pooling and the MLP probe exist for sensitivity analyses and are
    never the primary result;
  * reported per split: per-class AUROC (one value for a binary task), AUPRC,
    balanced accuracy, macro-F1, calibration (ECE, Brier, reliability table)
    and the valid sample counts;
  * a metric whose class support is missing is None and listed under
    `undefined` — never 0 and never silently dropped;
  * comparisons: majority-class predictor, class-prior predictor, a probe fit
    on shuffled labels (what the same pipeline scores without any signal), the
    model's direct fact answer and report-derived statements.
"""
import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, roc_auc_score)

from .visual_probe import LinearProbe, out_of_fold_predictions

C_GRID = (0.01, 0.1, 1.0, 10.0)
N_BINS = 10
OPTIONS = ("YES", "NO", "UNCERTAIN")


def eligible_rows(y):
    """Rows whose label marker is a binary supervision target (1 / 0)."""
    y = np.asarray(y)
    return (y == 1) | (y == 0)


def calibration(y_true, y_score, n_bins=N_BINS):
    """Equal-width reliability table, expected calibration error and Brier score."""
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_score, edges[1:-1]), 0, n_bins - 1)
    ece, table = 0.0, []
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        conf, frac = float(y_score[m].mean()), float(y_true[m].mean())
        ece += m.sum() / len(y_true) * abs(conf - frac)
        table.append({"bin": b, "range": [float(edges[b]), float(edges[b + 1])], "n": int(m.sum()),
                      "mean_score": round(conf, 4), "fraction_positive": round(frac, 4)})
    return {"ece": round(float(ece), 4), "n_bins": n_bins,
            "brier": round(float(brier_score_loss(y_true, np.clip(y_score, 0, 1))), 4),
            "reliability": table}


def binary_metrics(y_true, y_score, threshold=0.5):
    """Metrics of scores P(positive) against labels in {0, 1}.

    AUROC, AUPRC, balanced accuracy and macro-F1 are None (undefined) when the
    evaluated rows contain a single class; the names are listed under
    `undefined` with the reason.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if len(y_true) == 0:
        return {"n": 0, "undefined": ["all metrics: no eligible row"]}
    pred = (y_score >= threshold).astype(int)
    classes = np.unique(y_true)
    both = len(classes) == 2
    undefined = []
    out = {"n": int(len(y_true)), "n_positive": int((y_true == 1).sum()),
           "n_negative": int((y_true == 0).sum()), "threshold": float(threshold),
           "accuracy": round(float((pred == y_true).mean()), 4),
           "majority_class_rate": round(float(np.bincount(y_true, minlength=2).max() / len(y_true)), 4),
           # metrics that need class support: None (undefined) unless stated below
           "roc_auc": None, "auprc": None, "balanced_accuracy": None, "macro_f1": None,
           "recall_by_class": None}
    if both:
        out["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 4)
        out["auprc"] = round(float(average_precision_score(y_true, y_score)), 4)
        out["balanced_accuracy"] = round(float(balanced_accuracy_score(y_true, pred)), 4)
        out["macro_f1"] = round(float(f1_score(y_true, pred, average="macro", zero_division=0)), 4)
        out["recall_by_class"] = {int(c): round(float((pred[y_true == c] == c).mean()), 4)
                                  for c in classes}
    else:
        undefined.append("roc_auc, auprc, balanced_accuracy, macro_f1, recall_by_class: "
                         f"only class {int(classes[0])} present")
    if np.all(y_score == y_score[0]):
        undefined.append("roc_auc: constant score")
        out["roc_auc"] = None
    out["calibration"] = calibration(y_true, y_score)
    out["undefined"] = undefined
    return out


def select_threshold(y_val, score_val):
    """Decision threshold maximising balanced accuracy on the validation split."""
    y_val = np.asarray(y_val).astype(int)
    cands = np.unique(np.round(np.asarray(score_val), 4))
    best_t, best = 0.5, -1.0
    for t in cands:
        acc = balanced_accuracy_score(y_val, (np.asarray(score_val) >= t).astype(int))
        if acc > best:
            best_t, best = float(t), float(acc)
    return best_t


def fit_linear_probe(X_tr, y_tr, X_val, y_val, seed=2026, grid=C_GRID, tune_threshold=False):
    """Fit on train; choose C (and optionally the threshold) on validation only.

    Returns (probe, info). When the validation split holds one class the grid
    cannot be ranked: the default C = 1.0 is used and `selection` says so.
    """
    X_tr, y_tr = np.asarray(X_tr), np.asarray(y_tr).astype(int)
    if len(np.unique(y_tr)) < 2:
        raise ValueError("probe training needs both classes in the training rows")
    info = {"grid": list(grid), "tune_threshold": bool(tune_threshold), "table": [], "threshold": 0.5}
    selectable = len(np.unique(np.asarray(y_val))) == 2
    best = None
    for C_ in grid:
        p = LinearProbe(C_=C_, seed=seed).fit(X_tr, y_tr)
        if not selectable:
            info["table"].append({"C": C_, "val_balanced_accuracy": None, "val_roc_auc": None})
            continue
        s = p.predict_proba(np.asarray(X_val))[:, 1]
        m = binary_metrics(y_val, s)
        info["table"].append({"C": C_, "val_balanced_accuracy": m.get("balanced_accuracy"),
                              "val_roc_auc": m.get("roc_auc")})
        key = m.get("balanced_accuracy") or -1.0
        if best is None or key > best[0]:
            best = (key, C_)
    if best is None:
        info["selection"] = "validation split has one class: default C = 1.0, threshold 0.5"
        chosen = 1.0 if 1.0 in grid else grid[len(grid) // 2]
    else:
        chosen = best[1]
        info["selection"] = "C ranked by validation balanced accuracy"
        if tune_threshold:
            probe = LinearProbe(C_=chosen, seed=seed).fit(X_tr, y_tr)
            info["threshold"] = select_threshold(y_val, probe.predict_proba(np.asarray(X_val))[:, 1])
    info["C"] = chosen
    return LinearProbe(C_=chosen, seed=seed).fit(X_tr, y_tr), info


def evaluate(probe, X, y, threshold=0.5):
    X, y = np.asarray(X), np.asarray(y).astype(int)
    score = probe.predict_proba(X)[:, 1]
    m = binary_metrics(y, score, threshold)
    pred = (score >= threshold).astype(int)                 # the same decision rule as the metrics
    m["confusion_matrix"] = {"order": [0, 1], "counts_true_x_pred": [
        [int(((y == 0) & (pred == 0)).sum()), int(((y == 0) & (pred == 1)).sum())],
        [int(((y == 1) & (pred == 0)).sum()), int(((y == 1) & (pred == 1)).sum())]]}
    return m


def hard_metrics(y_true, y_pred):
    """Metrics of a hard predictor in {0, 1} (baselines, abstention-free)."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    if len(y_true) == 0:
        return {"n": 0, "undefined": ["all metrics: no eligible row"]}
    both = len(np.unique(y_true)) == 2
    out = {"n": int(len(y_true)), "accuracy": round(float((y_pred == y_true).mean()), 4),
           "undefined": [] if both else ["balanced_accuracy, macro_f1: single class"]}
    if both:
        out["balanced_accuracy"] = round(float(balanced_accuracy_score(y_true, y_pred)), 4)
        out["macro_f1"] = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)
    return out


def baselines(y_tr, y_eval):
    """Majority-class predictor and class-prior predictor of the training rows."""
    y_tr, y_eval = np.asarray(y_tr).astype(int), np.asarray(y_eval).astype(int)
    if len(y_tr) == 0:
        return {"majority_class": {"n": 0}, "class_prior": {"n": 0}, "note": "no training rows"}
    prior = float(y_tr.mean())
    majority = hard_metrics(y_eval, np.full(len(y_eval), int(prior >= 0.5)))
    majority["predicted_class"] = int(prior >= 0.5)
    return {"majority_class": majority,
            "class_prior": binary_metrics(y_eval, np.full(len(y_eval), prior)),
            "train_class_prior": round(prior, 4)}


def shuffled_label_probe(X_tr, y_tr, X_eval, y_eval, C, seed=2026, n_permutations=5):
    """The same pipeline fit on permuted training labels: what it scores without
    signal (mean / std of balanced accuracy and AUROC over permutations)."""
    rng = np.random.default_rng(seed)
    y_tr = np.asarray(y_tr).astype(int)
    rows = []
    for _ in range(int(n_permutations)):
        p = LinearProbe(C_=C, seed=seed).fit(np.asarray(X_tr), rng.permutation(y_tr))
        m = binary_metrics(y_eval, p.predict_proba(np.asarray(X_eval))[:, 1])
        rows.append((m.get("balanced_accuracy"), m.get("roc_auc")))
    out = {"n_permutations": int(n_permutations)}
    for j, name in ((0, "balanced_accuracy"), (1, "roc_auc")):
        vals = [r[j] for r in rows if r[j] is not None]
        out[name] = ({"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
                     if vals else None)
    out["undefined"] = [name for j, name in ((0, "balanced_accuracy"), (1, "roc_auc"))
                        if all(r[j] is None for r in rows)]
    return out


def select_C_by_cv(X_tr, y_tr, groups, seed=2026, grid=C_GRID, n_folds=5):
    """Regularisation chosen INSIDE the training rows: patient-grouped K-fold
    cross-validation, mean balanced accuracy of the out-of-fold predictions
    per C. Ties keep the smaller C (first in the ascending grid). Returns
    (chosen C or None when no fold is trainable, the per-C table with the
    cross-fitted training metrics)."""
    from sklearn.model_selection import GroupKFold
    X, y, g = np.asarray(X_tr), np.asarray(y_tr).astype(int), np.asarray(groups)
    n_folds = max(2, min(int(n_folds), len(np.unique(g))))
    table, score = [], {}
    for C_ in grid:
        oof = np.full(len(y), -1)
        for tr, te in GroupKFold(n_splits=n_folds).split(X, y, g):
            if len(np.unique(y[tr])) < 2:
                continue
            oof[te] = LinearProbe(C_=C_, seed=seed).fit(X[tr], y[tr]).predict(X[te])
        m = hard_metrics(y[oof >= 0], oof[oof >= 0])
        table.append({"C": C_, "cv_balanced_accuracy": m.get("balanced_accuracy"),
                      "cv_accuracy": m.get("accuracy"), "cv_macro_f1": m.get("macro_f1"),
                      "cv_n": m.get("n"), "folds": n_folds, "undefined": m.get("undefined", [])})
        score[C_] = m.get("balanced_accuracy")
    best = None
    for C_ in grid:                                    # ascending: the first maximum wins
        if score[C_] is not None and (best is None or score[C_] > score[best]):
            best = C_
    return best, table


def cross_fitted_threshold(X_tr, y_tr, groups, C, seed=2026, n_folds=5):
    """Decision threshold chosen INSIDE the training rows (supplementary to the
    fixed 0.5 of the preregistered protocol): patient-grouped K-fold
    out-of-fold scores of a probe with regularisation C, threshold = the
    midpoint between the two adjacent distinct scores that maximises Youden's
    J (sensitivity + specificity - 1); a plateau of equal J is cut at its middle.
    Returns (threshold or None, info with the out-of-fold balanced accuracy
    at 0.5 and at the chosen threshold)."""
    from sklearn.model_selection import GroupKFold
    X, y, g = np.asarray(X_tr), np.asarray(y_tr).astype(int), np.asarray(groups)
    n_folds = max(2, min(int(n_folds), len(np.unique(g))))
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=n_folds).split(X, y, g):
        if len(np.unique(y[tr])) < 2:
            continue
        oof[te] = LinearProbe(C_=C, seed=seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    m = np.isfinite(oof)
    if m.sum() == 0 or len(np.unique(y[m])) < 2:
        return None, {"status": "NOT_AVAILABLE: no out-of-fold scores with both classes"}
    s, yy = oof[m], y[m]
    at_half = hard_metrics(yy, (s >= 0.5).astype(int))
    cand = np.unique(s)
    if len(cand) < 2:
        return None, {"status": "NOT_AVAILABLE: all out-of-fold scores are equal", "at_0.5": at_half}
    th = (cand[:-1] + cand[1:]) / 2                      # predict positive iff score >= threshold
    order = np.argsort(s, kind="stable")
    s_sorted, y_sorted = s[order], yy[order]
    n_pos, n_neg = int((yy == 1).sum()), int((yy == 0).sum())
    cum_pos = np.concatenate([[0], np.cumsum(y_sorted == 1)])   # cum_pos[k]: positives among the first k
    k = np.searchsorted(s_sorted, th, side="right")              # 1 <= k <= n - 1: scores <= threshold
    tp = n_pos - cum_pos[k]
    fp = (len(s_sorted) - k) - tp
    j = tp / n_pos + (1.0 - fp / n_neg) - 1.0
    best = np.flatnonzero(np.isclose(j, j.max()))
    i = int(best[len(best) // 2])
    return float(th[i]), {"status": "OK", "n_folds": n_folds, "n_oof": int(m.sum()),
                          "youden_j": round(float(j[i]), 4), "at_0.5": at_half,
                          "at_threshold": hard_metrics(yy, (s >= th[i]).astype(int))}


def out_of_fold(probe, X_tr, y_tr, groups, C, seed=2026):
    """PATIENT-grouped out-of-fold metrics on the training rows."""
    make = lambda: LinearProbe(C_=C, seed=seed)  # noqa: E731
    oof = out_of_fold_predictions(np.asarray(X_tr), np.asarray(y_tr).astype(int), make,
                                  groups=np.asarray(groups))
    if oof is None:
        return {"available": False, "reason": "not enough patients or classes for 2 folds"}
    pred, grouped = oof
    return {"available": True, "patient_grouped": bool(grouped),
            "hard": hard_metrics(y_tr, pred),
            "note": "hard out-of-fold predictions (no scores): AUROC / calibration not available"}


def factqa_metrics(probs, y):
    """The model's direct fact answer as a binary predictor.

    probs: (n, 3) over (YES, NO, UNCERTAIN). An UNCERTAIN answer is an
    ABSTENTION: it is counted, never mapped to a class.
    """
    probs, y = np.asarray(probs, dtype=float), np.asarray(y).astype(int)
    arg = probs.argmax(1)
    keep = arg < 2
    out = {"n": int(len(y)), "abstention_rate": round(float(1.0 - keep.mean()), 4) if len(y) else None,
           "decision": "argmax of sequence log-likelihood over YES / NO / UNCERTAIN"}
    abst = hard_metrics(y[~keep], np.zeros(int((~keep).sum()), dtype=int))
    out["abstaining"] = {**abst, "note": "an abstention scored as the majority class: a lower bound"}
    decided = hard_metrics(y[keep], (1 - arg[keep]).astype(int))   # YES -> 1, NO -> 0
    out["n_evaluated"] = decided.pop("n")
    out.update(decided)
    return out


def report_fact_metrics(codes, y):
    """Report-derived statement as a binary predictor.

    codes: 1 asserted present, 0 explicitly negated, -1 not stated, -9 no report.
    Not stated / missing is an ABSTENTION.
    """
    codes, y = np.asarray(codes), np.asarray(y).astype(int)
    keep = (codes == 1) | (codes == 0)
    out = {"n": int(len(y)), "abstention_rate": round(float(1.0 - keep.mean()), 4) if len(y) else None,
           "decision": "rule parser on the generated report (unaudited instrument)"}
    decided = hard_metrics(y[keep], codes[keep].astype(int))
    out["n_evaluated"] = decided.pop("n")
    out.update(decided)
    return out


def probe_report(X_tr, y_tr, X_val, y_val, X_te, y_te, groups_tr=None, seed=2026,
                 tune_threshold=False, n_permutations=5, selection="val", cv_folds=5,
                 min_support=None, control_split="test"):
    """Full probe evaluation on cached features (labels: 1 / 0, others masked).

    selection = "val": C chosen on the validation split (Phase-2 protocol; the
    validation numbers are then selection-fit). selection = "cv": C chosen by
    patient-grouped cross-validation inside the TRAINING rows, so the
    validation split is scored once, untouched by any choice.
    min_support = {"train": n, "val": n}: an observation with fewer than n rows
    of either class is NOT probed (status NOT_TRAINABLE with its counts).
    control_split: split on which the shuffled-label control is scored. Without
    test rows (Phase 3A: no test-split access) pass "val"; `test` is then
    reported as NOT_AVAILABLE instead of being computed.
    """
    parts = {"train": (X_tr, y_tr), "val": (X_val, y_val), "test": (X_te, y_te)}
    keep = {s: eligible_rows(y) for s, (X, y) in parts.items()}
    for s in parts:
        if keep[s].sum() != len(keep[s]):
            parts[s] = (np.asarray(parts[s][0])[keep[s]], np.asarray(parts[s][1])[keep[s]])
    X_tr, y_tr = parts["train"]
    out = {"n_eligible": {s: int(k.sum()) for s, k in keep.items()}, "seed": seed,
           "selection": selection}
    for s in parts:
        yy = parts[s][1]
        out[f"support_{s}"] = {"positive": int((yy == 1).sum()), "negative": int((yy == 0).sum())}
    if min_support:
        for s, n in min_support.items():
            sup = out[f"support_{s}"]
            if min(sup["positive"], sup["negative"]) < int(n):
                out["status"] = (f"NOT_TRAINABLE: {s} support {sup} below the minimum {n} per class")
                return out
    if len(np.unique(y_tr)) < 2:
        out["status"] = "NOT_TRAINABLE: the training rows hold one class"
        return out
    if selection == "cv":
        groups = np.asarray(groups_tr)[keep["train"]] if groups_tr is not None else np.arange(len(y_tr))
        chosen, table = select_C_by_cv(X_tr, y_tr, groups, seed=seed, n_folds=cv_folds)
        if chosen is None:
            out["status"] = "NOT_TRAINABLE: no cross-validation fold holds both classes"
            return out
        probe = LinearProbe(C_=chosen, seed=seed).fit(X_tr, y_tr)
        info = {"grid": list(C_GRID), "tune_threshold": False, "threshold": 0.5, "table": table, "C": chosen,
                "selection": f"C by patient-grouped {cv_folds}-fold cross-validation inside the training "
                             "rows; validation untouched by the choice"}
    else:
        probe, info = fit_linear_probe(X_tr, y_tr, parts["val"][0], parts["val"][1], seed,
                                       tune_threshold=tune_threshold)
    out["status"] = "OK"
    out["fit"] = info
    out["feature_dimension"] = int(np.asarray(X_tr).shape[1])
    out["probe"] = {"kind": "logistic regression (linear)", "n_parameters": int(np.asarray(X_tr).shape[1] + 1)}
    for s in ("val", "test"):
        X, y = parts[s]
        out[s] = ({"probe": evaluate(probe, X, y, info["threshold"]), **baselines(y_tr, y)}
                  if len(y) else {"status": "NOT_AVAILABLE: no rows of this split in the cache"})
    if selection == "cv":
        # supplementary decision rule: threshold cross-fitted inside the training rows
        thr, cf = cross_fitted_threshold(X_tr, y_tr, groups, info["C"], seed, n_folds=cv_folds)
        out["cross_fitted_threshold"] = {
            "threshold": thr, **cf, "rule": "Youden's J on patient-grouped out-of-fold training scores",
            "val": (evaluate(probe, parts["val"][0], parts["val"][1], thr)
                    if thr is not None and len(parts["val"][1]) else None)}
    Xc, yc = parts[control_split]
    out["shuffled_label_probe"] = shuffled_label_probe(X_tr, y_tr, Xc, yc, info["C"], seed, n_permutations)
    out["shuffled_label_probe"]["split"] = control_split
    if groups_tr is not None:
        out["train_out_of_fold"] = out_of_fold(probe, X_tr, y_tr, np.asarray(groups_tr)[keep["train"]],
                                               info["C"], seed)
    return out


__all__ = ["C_GRID", "N_BINS", "eligible_rows", "calibration", "binary_metrics",
           "select_threshold", "fit_linear_probe", "evaluate", "hard_metrics", "baselines",
           "shuffled_label_probe", "select_C_by_cv", "cross_fitted_threshold", "out_of_fold", "factqa_metrics",
           "report_fact_metrics",
           "probe_report"]
