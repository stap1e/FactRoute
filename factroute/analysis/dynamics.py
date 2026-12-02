"""Training-dynamics analysis of fixed-sheet fact records (Phase 3A, task G).

For a checkpoint t and a control condition c, over ONE fixed population of
definite facts (reference answer YES or NO):

    A_t    = mean_f log p_t(reference | correct image, question)
    B_t^c  = mean_f log p_t(reference | control c, question)
    V_t^c  = A_t - B_t^c
    ΔA = ΔB^c + ΔV^c          (exact on the same facts, by definition)

`log p` is the log-softmax of the three candidate totals (YES / NO /
UNCERTAIN), so A, B and V live on a common scale; the raw sequence
log-likelihood is reported alongside. Differences between checkpoints are
PAIRED by fact and resampled by PATIENT (cluster bootstrap; the same patient
weights are applied to both checkpoints). The decomposition is algebraic
bookkeeping: it is not a causal mediation analysis and not a mutual
information estimate, and a larger V does not by itself mean more correct
answers.

Matched-pair discrimination (exploratory unless preregistered):
    D_t = mean_pairs [log p_t(YES | I^+, q) - log p_t(YES | I^-, q)]
    S_t = mean_pairs [p_t(YES | I^+, q) - p_t(YES | I^-, q)]
    D_non-target = mean_{unchanged c} |score_t(c | I) - score_t(c | I_ctrl)|
"""
import numpy as np

from .. import constants as C

CORRECT = "correct_image"
CONTROLS = ("no_image", "neutral_image", "random_image")
MATCHED_OPPOSITE = "matched_opposite_image"
ALL_CONTROLS = CONTROLS + (MATCHED_OPPOSITE,)
KINDS = ("logp_norm", "logp_raw", "p_ref", "p_yes", "correct")


def log_softmax(xs):
    m = max(xs)
    z = np.exp([x - m for x in xs])
    return [float(x - m - np.log(z.sum())) for x in xs]


def fact_vector(record, kind):
    """Scalar of one record for a definite-reference fact."""
    i = record["candidates"].index(record["reference"])
    if kind == "logp_norm":
        return log_softmax(record["log_prob"])[i]
    if kind == "logp_raw":
        return float(record["log_prob"][i])
    if kind == "p_ref":
        return float(record["probabilities"][i])
    if kind == "p_yes":
        return float(record["probabilities"][record["candidates"].index("YES")])
    if kind == "correct":
        return float(record["answer"] == record["reference"])
    raise ValueError(kind)


def _yes_score(record, kind):
    yes = record["candidates"].index("YES")
    if kind == "p_yes":
        return float(record["probabilities"][yes])
    if kind == "logp_yes_norm":
        return float(log_softmax(record["log_prob"])[yes])
    if kind == "logp_yes_raw":
        return float(record["log_prob"][yes])
    raise ValueError(f"unknown score kind {kind!r}")


def _cluster_weights(pidx, n_patients, n_boot, seed):
    rng = np.random.default_rng(int(seed))
    return rng.multinomial(n_patients, np.full(n_patients, 1.0 / n_patients), size=int(n_boot)).astype(float)


def cluster_mean_ci(values, pidx, n_patients, n_boot=2000, seed=2026, weights=None):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return {"mean": None, "ci95": None, "n": 0, "n_patients": 0}
    P = int(n_patients)
    sums = np.bincount(pidx, weights=values, minlength=P)
    cnts = np.bincount(pidx, minlength=P).astype(float)
    W = weights if weights is not None else _cluster_weights(pidx, P, n_boot, seed)
    boot = (W @ sums) / np.maximum(W @ cnts, 1e-12)
    return {"mean": float(values.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "n": int(len(values)), "n_patients": int(len(set(pidx.tolist()))), "n_boot": int(len(boot))}


class FactSet:
    """One fixed population of definite facts and its per-checkpoint vectors.

    records_by_label: {checkpoint label: records of one evaluation}. A fact is
    kept only if it is scored under every condition at every checkpoint with
    the same reference answer; dropped facts are counted.
    """

    def __init__(self, records_by_label, conditions, references=("YES", "NO")):
        self.labels = list(records_by_label)
        if not self.labels:
            raise ValueError("no checkpoints")
        self.conditions = list(conditions)
        self.references = tuple(references)
        info = {}
        for r in records_by_label[self.labels[0]]:
            if r["reference"] in self.references:
                info[(r["study_id"], r["observation"])] = (r["patient_id"], r["reference"])
        keys = sorted(info)
        n = len(keys)
        self.vec = {}
        for label in self.labels:
            by = {}
            for r in records_by_label[label]:
                if r["reference"] not in self.references:
                    continue
                k = (r["study_id"], r["observation"])
                if k in info and info[k][1] != r["reference"]:
                    raise ValueError(f"fact {k}: reference differs between checkpoints")
                by[(k[0], k[1], r["condition"])] = r
            for cond in self.conditions:
                for kind in KINDS:
                    v = np.full(n, np.nan)
                    for i, k in enumerate(keys):
                        r = by.get((k[0], k[1], cond))
                        if r is not None:
                            v[i] = fact_vector(r, kind)
                    self.vec[(label, cond, kind)] = v
        complete = np.ones(n, dtype=bool)
        for v in self.vec.values():
            complete &= ~np.isnan(v)
        self.n_dropped = int((~complete).sum())
        for key in list(self.vec):
            self.vec[key] = self.vec[key][complete]
        self.patient = np.array([info[k][0] for k in keys], dtype=object)[complete]
        self.observation = np.array([k[1] for k in keys], dtype=object)[complete]
        self.study = np.array([k[0] for k in keys], dtype=object)[complete]
        self.reference = np.array([info[k][1] for k in keys], dtype=object)[complete]
        self.n = int(complete.sum())
        self.patients = sorted(set(self.patient.tolist()))
        self.pidx = np.array([self.patients.index(p) for p in self.patient], dtype=int)
        self.observations = [o for o in C.CONDITIONS if o in set(self.observation.tolist())]
        self._W = None

    def _weights(self, n_boot, seed):
        if self._W is None or self._W.shape != (int(n_boot), len(self.patients)):
            self._W = _cluster_weights(self.pidx, len(self.patients), n_boot, seed)
        return self._W

    def mask(self, observation=None, reference=None):
        m = np.ones(self.n, dtype=bool)
        if observation is not None:
            m &= self.observation == observation
        if reference is not None:
            m &= self.reference == reference
        return m

    def ci(self, values, mask=None, n_boot=2000, seed=2026):
        m = self.mask() if mask is None else mask
        v = np.asarray(values)[m]
        if len(v) == 0:
            return {"mean": None, "ci95": None, "n": 0, "n_patients": 0}
        remap = np.full(len(self.patients), -1, dtype=int)
        used = sorted(set(self.pidx[m].tolist()))
        remap[used] = np.arange(len(used))
        pidx = remap[self.pidx[m]]
        return cluster_mean_ci(v, pidx, len(used), n_boot, seed, weights=self._weights(n_boot, seed)[:, used])

    def macro(self, values, mask=None, n_boot=2000, seed=2026):
        """Mean over observations of the per-observation means (cluster bootstrap)."""
        m = self.mask() if mask is None else mask
        v = np.asarray(values, dtype=float)[m]
        if len(v) == 0:
            return {"macro": None, "ci95": None, "n": 0, "n_observations": 0}
        obs = self.observation[m]
        present = [o for o in self.observations if (obs == o).any()]
        per_obs_boot, per_obs_point = [], []
        for o in present:
            r = self.ci(values, mask=(m & (self.observation == o)), n_boot=n_boot, seed=seed)
            om = m & (self.observation == o)
            vo = np.asarray(values, dtype=float)[om]
            used = sorted(set(self.pidx[om].tolist()))
            remap = np.full(len(self.patients), -1, dtype=int)
            remap[used] = np.arange(len(used))
            sums = np.bincount(remap[self.pidx[om]], weights=vo, minlength=len(used))
            cnts = np.bincount(remap[self.pidx[om]], minlength=len(used)).astype(float)
            W = self._weights(n_boot, seed)[:, used]
            with np.errstate(invalid="ignore", divide="ignore"):
                per_obs_boot.append((W @ sums) / (W @ cnts))
            per_obs_point.append(r["mean"])
        boot = np.nanmean(np.vstack(per_obs_boot), axis=1)
        return {"macro": float(np.mean(per_obs_point)),
                "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "n": int(len(v)), "n_observations": len(present)}

    # ------------------------------------------------------ decomposition
    def level(self, label, control, kind="logp_norm", mask=None, n_boot=2000, seed=2026):
        m = self.mask() if mask is None else mask
        A = self.vec[(label, CORRECT, kind)]
        B = self.vec[(label, control, kind)]
        V = A - B
        return {"label": label, "control": control, "kind": kind,
                "A": self.ci(A, m, n_boot, seed), "B": self.ci(B, m, n_boot, seed),
                "V": self.ci(V, m, n_boot, seed),
                "A_macro": self.macro(A, m, n_boot, seed), "B_macro": self.macro(B, m, n_boot, seed),
                "V_macro": self.macro(V, m, n_boot, seed)}

    def contrast(self, label0, label1, control, kind="logp_norm", mask=None, n_boot=2000, seed=2026):
        """ΔA = ΔB + ΔV between two checkpoints on the same facts."""
        m = self.mask() if mask is None else mask
        A0, A1 = (self.vec[(l, CORRECT, kind)] for l in (label0, label1))
        B0, B1 = (self.vec[(l, control, kind)] for l in (label0, label1))
        dA, dB = A1 - A0, B1 - B0
        dV = (A1 - B1) - (A0 - B0)
        resid = float(np.abs(dA - dB - dV)[m].max()) if m.any() else None
        return {"label0": label0, "label1": label1, "control": control, "kind": kind,
                "dA": self.ci(dA, m, n_boot, seed), "dB": self.ci(dB, m, n_boot, seed),
                "dV": self.ci(dV, m, n_boot, seed),
                "dA_macro": self.macro(dA, m, n_boot, seed), "dB_macro": self.macro(dB, m, n_boot, seed),
                "dV_macro": self.macro(dV, m, n_boot, seed),
                "identity_max_abs_residual": resid}

    def accuracy(self, label, condition, mask=None, n_boot=2000, seed=2026):
        return self.ci(self.vec[(label, condition, "correct")], mask, n_boot, seed)

    def strata(self, fn):
        return {r: fn(self.mask(reference=r)) for r in self.references if (self.reference == r).any()}

    def per_observation(self, fn):
        return {o: fn(self.mask(observation=o)) for o in self.observations}


# --------------------------------------------------------- matched pairs
def clusters_of_pairs(records):
    """Connected components over the PATIENTS of the matched pairs (a patient
    can sit in several pairs, even via different studies): {pair_id: cluster id}.
    Falls back to study_id only when patient_id fields are absent (synthetic tests)."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def node(r, side):
        if side == "own":
            return f"patient:{r['patient_id']}" if r.get("patient_id") else f"study:{r['study_id']}"
        return f"patient:{r['image_patient_id']}" if r.get("image_patient_id") else f"study:{r['image_study_id']}"

    for r in records:
        if r["condition"] == MATCHED_OPPOSITE and r.get("pair_id"):
            a, b = node(r, "own"), node(r, "img")
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    return {r["pair_id"]: find(node(r, "own"))
            for r in records if r["condition"] == MATCHED_OPPOSITE and r.get("pair_id")}


def pair_records(records):
    """Build rich per-pair discrimination records directly from scored records.

    For each matched pair (I^+, I^-) of target observation q:
      S_prob      = p(YES | I^+, q) - p(YES | I^-, q)
      D_logp_norm = log p_norm(YES | I^+, q) - log p_norm(YES | I^-, q)
      D_logp_raw  = log p_raw(YES | I^+, q)  - log p_raw(YES | I^-, q)
      discrim_strict   = 1 if D_logp_norm > 0 else 0
      discrim_tie_half = 1 if D_logp_norm > 0 else (0.5 if == 0 else 0)
    """
    own = {(r["study_id"], r["observation"]): r for r in records if r["condition"] == CORRECT}
    # Deterministic preference: positive side first, then sorted pair_id
    candidates = [r for r in records
                  if r["condition"] == MATCHED_OPPOSITE and r.get("pair_id")
                  and r["observation"] == r.get("target")]
    candidates.sort(key=lambda r: (r["pair_id"], 0 if r.get("study_role") == "positive" else 1))
    rows, seen = [], set()
    for r in candidates:
        pid = r["pair_id"]
        if pid in seen:
            continue
        me = own.get((r["study_id"], r["observation"]))
        if me is None:
            continue
        is_pos = r.get("study_role") == "positive"
        pos_r, neg_r = (me, r) if is_pos else (r, me)
        p_pos, p_neg = _yes_score(pos_r, "p_yes"), _yes_score(neg_r, "p_yes")
        ln_pos, ln_neg = _yes_score(pos_r, "logp_yes_norm"), _yes_score(neg_r, "logp_yes_norm")
        lr_pos, lr_neg = _yes_score(pos_r, "logp_yes_raw"), _yes_score(neg_r, "logp_yes_raw")
        d_ln = ln_pos - ln_neg
        rows.append({
            "pair_id": pid,
            "observation": r["observation"],
            "positive_study_id": r["study_id"] if is_pos else r.get("image_study_id"),
            "negative_study_id": r.get("image_study_id") if is_pos else r["study_id"],
            "positive_patient_id": r.get("patient_id") if is_pos else r.get("image_patient_id"),
            "negative_patient_id": r.get("image_patient_id") if is_pos else r.get("patient_id"),
            "p_yes_positive_image": p_pos,
            "p_yes_negative_image": p_neg,
            "sensitivity": p_pos - p_neg,
            "logp_yes_norm_positive_image": ln_pos,
            "logp_yes_norm_negative_image": ln_neg,
            "D_logp_norm": d_ln,
            "logp_yes_raw_positive_image": lr_pos,
            "logp_yes_raw_negative_image": lr_neg,
            "D_logp_raw": lr_pos - lr_neg,
            "discrim_strict": 1.0 if d_ln > 0.0 else 0.0,
            "discrim_tie_half": 1.0 if d_ln > 0.0 else (0.5 if d_ln == 0.0 else 0.0),
            "is_tie": bool(d_ln == 0.0),
        })
        seen.add(pid)
    return rows


def sensitivity(pairs, cluster_of, n_boot=2000, seed=2026):
    """Mean over matched pairs of p(YES | positive image) - p(YES | negative image)."""
    vals = np.array([p["sensitivity"] for p in pairs], dtype=float)
    if len(vals) == 0:
        return {"mean": None, "ci95": None, "n_pairs": 0, "n_clusters": 0}
    names = sorted({cluster_of[p["pair_id"]] for p in pairs})
    cidx = np.array([names.index(cluster_of[p["pair_id"]]) for p in pairs], dtype=int)
    out = cluster_mean_ci(vals, cidx, len(names), n_boot, seed)
    out["n_clusters"] = len(names)
    out["n_pairs"] = out.pop("n")
    return out


def _summarise_pairs(prows, cluster_of, n_boot=2000, seed=2026):
    if not prows:
        return {"n_pairs": 0, "n_clusters": 0, "n_unique_patients": 0}
    names = sorted({cluster_of[p["pair_id"]] for p in prows})
    cidx = np.array([names.index(cluster_of[p["pair_id"]]) for p in prows], dtype=int)
    W = _cluster_weights(cidx, len(names), n_boot, seed)

    def _agg(field):
        r = cluster_mean_ci([p[field] for p in prows], cidx, len(names), n_boot, seed, weights=W)
        r["n_clusters"] = len(names)
        r["n_pairs"] = r.pop("n")
        return r

    pos_pats = {p["positive_patient_id"] for p in prows if p.get("positive_patient_id")}
    neg_pats = {p["negative_patient_id"] for p in prows if p.get("negative_patient_id")}
    pos_studies = {p["positive_study_id"] for p in prows if p.get("positive_study_id")}
    neg_studies = {p["negative_study_id"] for p in prows if p.get("negative_study_id")}
    return {
        "n_pairs": len(prows),
        "n_clusters": len(names),
        "n_positive_images": len(pos_studies) or len(prows),
        "n_negative_images": len(neg_studies) or len(prows),
        "n_unique_patients_positive": len(pos_pats),
        "n_unique_patients_negative": len(neg_pats),
        "n_unique_patients": len(pos_pats | neg_pats),
        "n_ties": int(sum(1 for p in prows if p["is_tie"])),
        "D_logp_norm": _agg("D_logp_norm"),
        "D_logp_raw": _agg("D_logp_raw"),
        "S_prob": _agg("sensitivity"),
        "pairwise_accuracy_strict": _agg("discrim_strict"),
        "pairwise_accuracy_tie_half": _agg("discrim_tie_half"),
    }


def pair_discrimination(records, n_boot=2000, seed=2026):
    """Target-specific visual discrimination D_t, S_t and pairwise accuracy
    on matched positive-negative image pairs, overall and per observation."""
    prows = pair_records(records)
    cl = clusters_of_pairs(records)
    by_obs = {}
    for p in prows:
        by_obs.setdefault(p["observation"], []).append(p)
    return {
        "overall": _summarise_pairs(prows, cl, n_boot, seed),
        "per_observation": {o: _summarise_pairs(ps, cl, n_boot, seed) for o, ps in sorted(by_obs.items())},
        "note": "observational matched pairs (not causal counterfactuals); clustered by connected patient components",
    }


def pair_discrimination_contrast(records0, records1, n_boot=2000, seed=2026):
    """Paired checkpoint contrast on the exact same matched pairs."""
    p0 = {p["pair_id"]: p for p in pair_records(records0)}
    p1 = {p["pair_id"]: p for p in pair_records(records1)}
    common = sorted(set(p0) & set(p1))
    cl = clusters_of_pairs(records0)

    def _block(ids):
        if not ids:
            return {"n_pairs": 0, "n_clusters": 0}
        names = sorted({cl[pid] for pid in ids})
        cidx = np.array([names.index(cl[pid]) for pid in ids], dtype=int)
        W = _cluster_weights(cidx, len(names), n_boot, seed)

        def _diff(field):
            vals = [p1[pid][field] - p0[pid][field] for pid in ids]
            r = cluster_mean_ci(vals, cidx, len(names), n_boot, seed, weights=W)
            r["n_clusters"] = len(names)
            r["n_pairs"] = r.pop("n")
            return r

        return {
            "n_pairs": len(ids),
            "n_clusters": len(names),
            "dD_logp_norm": _diff("D_logp_norm"),
            "dD_logp_raw": _diff("D_logp_raw"),
            "dS_prob": _diff("sensitivity"),
            "d_pairwise_accuracy_strict": _diff("discrim_strict"),
            "d_pairwise_accuracy_tie_half": _diff("discrim_tie_half"),
        }

    by_obs = {}
    for pid in common:
        by_obs.setdefault(p0[pid]["observation"], []).append(pid)
    return {
        "overall": _block(common),
        "per_observation": {o: _block(ids) for o, ids in sorted(by_obs.items())},
    }


# --------------------------------------------------------- non-target disturbance
def _disturbance_items(records, control, kind="p_yes"):
    """Extract per-(study, pair_id, observation) non-target disturbance values."""
    own = {(r["study_id"], r["observation"]): r for r in records if r["condition"] == CORRECT}
    cl = clusters_of_pairs(records) if control == MATCHED_OPPOSITE else {}
    items = []
    for r in records:
        if r["condition"] != control or r["observation"] not in (r.get("non_target_eligible") or []):
            continue
        me = own.get((r["study_id"], r["observation"]))
        if me is None:
            continue
        diff = abs(_yes_score(me, kind) - _yes_score(r, kind))
        key = (r["study_id"], r.get("pair_id") or "", r["observation"])
        cluster = cl[r["pair_id"]] if (control == MATCHED_OPPOSITE and r.get("pair_id") in cl) else r["patient_id"]
        items.append({"key": key, "val": diff, "patient_id": r["patient_id"],
                      "image_patient_id": r.get("image_patient_id"), "pair_id": r.get("pair_id"),
                      "target": r.get("target"), "observation": r["observation"], "cluster": cluster})
    return items


def disturbance(records, control, n_boot=2000, seed=2026, kind="p_yes"):
    """Mean |score(YES | correct) - score(YES | control)| over the non-target
    observations whose truth the control keeps unchanged, cluster-bootstrapped."""
    items = _disturbance_items(records, control, kind=kind)
    if not items:
        return {"mean": None, "ci95": None, "n_observations": 0, "n_patients": 0, "kind": kind}
    names = sorted({it["cluster"] for it in items})
    cidx = np.array([names.index(it["cluster"]) for it in items], dtype=int)
    out = cluster_mean_ci([it["val"] for it in items], cidx, len(names), n_boot, seed)
    out["n_observations"] = out.pop("n")
    out["kind"] = kind
    pats = {it["patient_id"] for it in items if it.get("patient_id")}
    if control == MATCHED_OPPOSITE:
        pats |= {it["image_patient_id"] for it in items if it.get("image_patient_id")}
        out["n_pairs"] = len({it["pair_id"] for it in items if it.get("pair_id")})
        out["n_clusters"] = len(names)
    out["n_patients"] = len(pats)
    return out


def disturbance_per_group(records, control, group_by="target", n_boot=2000, seed=2026, kind="p_yes"):
    """Breakdown of non-target disturbance by target observation or non-target observation."""
    items = _disturbance_items(records, control, kind=kind)
    groups = {}
    for it in items:
        g = it.get(group_by)
        if g is not None:
            groups.setdefault(g, []).append(it)
    out = {}
    for g, sub in sorted(groups.items()):
        names = sorted({it["cluster"] for it in sub})
        cidx = np.array([names.index(it["cluster"]) for it in sub], dtype=int)
        r = cluster_mean_ci([it["val"] for it in sub], cidx, len(names), n_boot, seed)
        r["n_observations"] = r.pop("n")
        r["n_clusters"] = len(names)
        if control == MATCHED_OPPOSITE:
            r["n_pairs"] = len({it["pair_id"] for it in sub if it.get("pair_id")})
        out[g] = r
    return out


def disturbance_contrast(records0, records1, control, n_boot=2000, seed=2026, kind="p_yes"):
    """Paired checkpoint contrast of non-target disturbance on identical tuples."""
    i0 = {it["key"]: it for it in _disturbance_items(records0, control, kind=kind)}
    i1 = {it["key"]: it for it in _disturbance_items(records1, control, kind=kind)}
    common = sorted(set(i0) & set(i1))
    if not common:
        return {"mean": None, "ci95": None, "n_observations": 0, "n_clusters": 0, "kind": kind}
    names = sorted({i0[k]["cluster"] for k in common})
    cidx = np.array([names.index(i0[k]["cluster"]) for k in common], dtype=int)
    diffs = [i1[k]["val"] - i0[k]["val"] for k in common]
    out = cluster_mean_ci(diffs, cidx, len(names), n_boot, seed)
    out["n_observations"] = out.pop("n")
    out["n_clusters"] = len(names)
    out["kind"] = kind
    return out


__all__ = ["CORRECT", "CONTROLS", "MATCHED_OPPOSITE", "ALL_CONTROLS", "KINDS", "FactSet",
           "fact_vector", "log_softmax", "cluster_mean_ci", "clusters_of_pairs",
           "pair_records", "sensitivity", "pair_discrimination", "pair_discrimination_contrast",
           "disturbance", "disturbance_per_group", "disturbance_contrast"]
