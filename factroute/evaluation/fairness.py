"""Budget fairness check for baseline comparisons (spec §8 fairness contract).

B1–B5 must share: the split, the evaluation entry, the model revision, the
trainable-parameter scope and the optimizer-update budget. v1 stated this in
prose only (review MJ-15): nothing compared arms, B7 has 14 instances per
study (14x the optimizer updates of B1 at equal epochs) and the auxiliary heads
of B2/B3 add trainable parameters.

`compare_budgets` is a pure function over the run_meta.json dicts of the arms.
"""
REQUIRED_EQUAL = ("dataset", "base_model_config_sha1", "lora_setting", "sft_max_length",
                  "trainable_parameters", "optimizer_steps", "seed")
EXPOSURE = ("train_studies", "train_instances", "micro_batches")


def compare_budgets(run_metas, required_equal=REQUIRED_EQUAL, exposure=EXPOSURE):
    """run_metas: {arm: run_meta dict} -> audit record.

    fair=True only if every key in `required_equal` is present in all arms and
    equal across arms. Data-exposure keys are tabulated and listed under
    `exposure_differs` when they differ: equal optimizer updates with 14x the
    supervised instances is not a matched comparison either.
    """
    if len(run_metas) < 2:
        raise ValueError("compare_budgets needs at least two arms")
    arms = sorted(run_metas)
    missing = {a: [k for k in tuple(required_equal) + tuple(exposure) if k not in run_metas[a]]
               for a in arms}
    mismatches = {}
    for key in required_equal:
        vals = {a: run_metas[a].get(key) for a in arms}
        if len({repr(v) for v in vals.values()}) > 1:
            mismatches[key] = vals
    exposure_differs = {key: {a: run_metas[a].get(key) for a in arms}
                        for key in exposure
                        if len({repr(run_metas[a].get(key)) for a in arms}) > 1}
    complete = not any(missing.values())
    return {
        "fair": bool(complete and not mismatches and not exposure_differs),
        "budget_matched": bool(complete and not mismatches),
        "mismatches": mismatches,
        "missing": {a: k for a, k in missing.items() if k},
        "exposure_differs": exposure_differs,
        "required_equal": list(required_equal),
    }
