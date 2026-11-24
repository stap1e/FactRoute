"""Checkpoint save/resume with FULL state: adapter + optimizer + scheduler +
RNG states + step. Resume correctness can be verified with
logits_fingerprint() (same input -> same logits before/after resume)."""
import os

import torch

from ..utils.reproducibility import rng_states, load_rng_states


def save_checkpoint(out_dir, backbone, optimizer, scheduler, step, tag="latest"):
    d = os.path.join(out_dir, f"ckpt_{tag}")
    os.makedirs(d, exist_ok=True)
    backbone.save_adapter(d)
    torch.save({
        "step": step,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler else None,
        "rng": rng_states(),
    }, os.path.join(d, "trainer_state.pt"))
    return d


def load_checkpoint(ckpt_dir, backbone, optimizer, scheduler):
    state = torch.load(os.path.join(ckpt_dir, "trainer_state.pt"),
                       map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    if scheduler and state.get("scheduler"):
        scheduler.load_state_dict(state["scheduler"])
    load_rng_states(state["rng"])
    return state["step"]


@torch.no_grad()
def logits_fingerprint(backbone, batch):
    """Deterministic fingerprint of model outputs for resume verification."""
    backbone.model.eval()
    keys = ("input_ids", "attention_mask", "pixel_values", "token_type_ids")
    out = backbone.model(**{k: batch[k] for k in keys if k in batch}, use_cache=False)
    h = out.logits.detach().float().cpu()
    return {"sum": float(h.double().sum()), "shape": list(h.shape),
            "norm": float(h.norm())}
