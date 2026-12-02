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
"""
import numpy as np

from .. import constants as C

CORRECT = "correct_image"
CONTROLS = ("no_image", "neutral_image", "random_image")
KINDS = ("logp_norm", "logp_raw", "p_ref", "p_yes", "correct")


def log_softmax(xs):
    m = max(xs)
    z = np.exp([x - m for x in xs])
    return [x - m - np.log(z.sum()) for x in xs]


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
            # the bootstrap vector of this observation under the shared patient weights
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


def clusters_of_pairs(records):
    """Connected components over the patients of the matched pairs (a patient can
    sit in several pairs): {pair_id: cluster id}."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in records:
        if r["condition"] == "matched_opposite_image" and r.get("pair_id"):
            a, b = f"study:{r['study_id']}", f"study:{r['image_study_id']}"
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    return {r["pair_id"]: find(f"study:{r['study_id']}")
            for r in records if r["condition"] == "matched_opposite_image" and r.get("pair_id")}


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


def disturbance(records, control, n_boot=2000, seed=2026):
    """Mean |p(YES | correct) - p(YES | control)| over the non-target observations
    whose truth the control keeps unchanged, patient-clustered interval."""
    own = {(r["study_id"], r["observation"]): r for r in records if r["condition"] == CORRECT}
    vals, pats = [], []
    for r in records:
        if r["condition"] != control or r["observation"] not in (r.get("non_target_eligible") or []):
            continue
        me = own.get((r["study_id"], r["observation"]))
        if me is not None:
            yes = r["candidates"].index("YES")
            vals.append(abs(me["probabilities"][yes] - r["probabilities"][yes]))
            pats.append(r["patient_id"])
    names = sorted(set(pats))
    cidx = np.array([names.index(p) for p in pats], dtype=int)
    out = cluster_mean_ci(vals, cidx, max(len(names), 1), n_boot, seed) if vals else \
        {"mean": None, "ci95": None, "n": 0, "n_patients": 0}
    out["n_observations"] = out.pop("n")
    return out


__all__ = ["CORRECT", "CONTROLS", "KINDS", "FactSet", "fact_vector", "log_softmax", "cluster_mean_ci",
           "clusters_of_pairs", "sensitivity", "disturbance"]
