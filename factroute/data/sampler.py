"""Study-level grouping + seeded shuffling.

Facts are study-level: all images of one study share labels, so any sampling
that splits images of a study across folds would leak. Group first, shuffle
studies, then flatten.
"""
import random


def group_study_indices(instances):
    """instance index -> study_id mapping."""
    g = {}
    for i, inst in enumerate(instances):
        g.setdefault(inst["study_id"], []).append(i)
    return g


def seeded_study_split(instances, fractions, seed=2026):
    """Split instances by STUDY (never by image); returns one list per fraction."""
    g = group_study_indices(instances)
    studies = sorted(g)
    rnd = random.Random(seed)
    rnd.shuffle(studies)
    out, at = [], 0
    n = len(studies)
    for i, frac in enumerate(fractions):
        if i == len(fractions) - 1:
            take = studies[at:]
        else:
            k = int(round(frac * n))
            take = studies[at:at + k]
            at += k
        out.append([idx for s in take for idx in g[s]])
    return out
