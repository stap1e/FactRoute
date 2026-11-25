"""Reproducibility: one call seeds python/numpy/torch (CPU+CUDA).

Checkpoint resume additionally restores RNG states — see
factroute/training/checkpoint.py.
"""
import random
import warnings

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_states():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def load_rng_states(state, strict=True):
    """Restore the RNG states saved by rng_states().

    Uses numpy's `set_state`: v1 called the removed alias `np.random.setstate`,
    so every resume raised AttributeError (review CR-02). A CUDA RNG state that
    cannot be restored is reported (strict: raised) instead of swallowed — a
    silently non-deterministic resume is worse than a failed one.
    """
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch_cpu = state["torch"].cpu() if hasattr(state["torch"], "cpu") else state["torch"]
    torch.set_rng_state(torch_cpu)
    cuda = state.get("cuda")
    if cuda is None:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("checkpoint holds CUDA RNG state but CUDA is unavailable; "
                           "a resumed run would not be bit-exact")
    try:
        torch.cuda.set_rng_state_all([s.cpu() for s in cuda])
    except Exception as err:                           # noqa: BLE001 — reported below
        msg = (f"CUDA RNG state not restored ({err!r}); a resumed run would not "
               "be bit-exact")
        if strict:
            raise RuntimeError(msg) from err
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
