"""Cluster bootstrap (spec §13): resample STUDIES (not facts/reports), so
multiple facts of one study are never treated as independent samples."""
import numpy as np


def cluster_bootstrap(records, metric_fn, n_boot=2000, seed=2026, alpha=0.05):
    """records: list (one per study); metric_fn(subset) -> float.
    Returns {point, ci95_low, ci95_high}."""
    rng = np.random.default_rng(seed)
    point = metric_fn(records)
    n = len(records)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[b] = metric_fn([records[i] for i in idx])
    return {
        "point": round(float(point), 5),
        "ci95_low": round(float(np.percentile(stats, 100 * alpha / 2)), 5),
        "ci95_high": round(float(np.percentile(stats, 100 * (1 - alpha / 2))), 5),
        "n_boot": n_boot, "seed": seed, "cluster": "study",
    }
