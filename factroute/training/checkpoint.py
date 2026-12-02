"""Checkpoint save/resume with FULL state: adapter (+ heads) + optimizer +
scheduler + RNG states + step + DATA POSITION.

Resume contract (review CR-02 — v1 crashed on `np.random.setstate`, never
restored the adapter weights and restarted from epoch 0):

  * `load_checkpoint` restores, in this order, adapter weights, head weights,
    optimizer, scheduler, RNG — the restored moments match the restored weights;
  * the data position (epoch, batches consumed in that epoch, global
    micro-batches) is part of the state, so a resumed run re-walks the SAME
    sample order and continues the SAME LR schedule;
  * checkpoints are written to a temp directory and swapped in atomically, so a
    crash mid-save never corrupts the previous checkpoint;
  * `logits_tensor` / `resume_identity` verify a resume on real logits.
"""
import os
import shutil

import torch

from ..utils.reproducibility import rng_states, load_rng_states

STATE_FILE = "trainer_state.pt"
HEADS_FILE = "heads.pt"
FORWARD_KEYS = ("input_ids", "attention_mask", "pixel_values", "token_type_ids")


def ckpt_dir(out_dir, tag="latest"):
    return os.path.join(out_dir, f"ckpt_{tag}")


def save_snapshot(out_dir, backbone, step):
    """Adapter-only snapshot for evaluation along training: `ckpt_step<N>/`.

    NOT resumable (no optimizer / scheduler / RNG / data position): resume from
    ckpt_latest / ckpt_final. Re-saving an existing step is a no-op, so a resumed
    run cannot overwrite an earlier snapshot of the same step. Disk cost is the
    adapter only (no optimizer state).
    """
    import json
    import time
    d = ckpt_dir(out_dir, f"step{int(step)}")
    if os.path.isdir(d):
        return d
    backbone.save_adapter(d)
    with open(os.path.join(d, "snapshot.json"), "w") as f:
        json.dump({"step": int(step), "resumable": False,
                   "created": time.strftime("%F %T")}, f, indent=1)
    return d


def save_checkpoint(out_dir, backbone, optimizer, scheduler, step, tag="latest",
                    heads=None, position=None):
    """`heads`: optional mapping name -> nn.Module (saved to heads.pt).
    `position`: dict describing where in the data stream the run stopped."""
    d = ckpt_dir(out_dir, tag)
    tmp = d + ".tmp"
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    backbone.save_adapter(tmp)
    if heads:
        torch.save({name: h.state_dict() for name, h in heads.items()},
                   os.path.join(tmp, HEADS_FILE))
    torch.save({
        "step": int(step),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng": rng_states(),
        "position": dict(position or {}),
        "format": 2,
    }, os.path.join(tmp, STATE_FILE))
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.replace(tmp, d)
    return d


def load_checkpoint(ckpt_dir, backbone, optimizer, scheduler, heads=None, strict=True):
    """Restore a checkpoint saved by save_checkpoint. Returns (step, position).

    Weights come FIRST, then optimizer/scheduler/RNG. `position` is empty for
    v1 checkpoints (which hold no data position): such a resume restarts the
    data stream at epoch 0 with the restored weights and schedule — callers
    should treat that as a warning, not as an exact resume.
    """
    state_path = os.path.join(ckpt_dir, STATE_FILE)
    if not os.path.exists(state_path):
        raise FileNotFoundError(f"{state_path}: not a checkpoint directory")
    backbone.load_adapter(ckpt_dir)                          # 1. model weights
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    if heads is not None:                                    # 2. auxiliary heads
        heads_path = os.path.join(ckpt_dir, HEADS_FILE)
        if os.path.exists(heads_path):
            saved = torch.load(heads_path, map_location="cpu")
            missing = [n for n in heads if n not in saved]
            if missing:
                raise RuntimeError(f"checkpoint lacks heads {missing}")
            for name, h in heads.items():
                h.load_state_dict(saved[name])
    optimizer.load_state_dict(state["optimizer"])            # 3. optimizer
    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])        # 4. scheduler
    load_rng_states(state["rng"], strict=strict)             # 5. RNG
    return int(state["step"]), dict(state.get("position") or {})


@torch.no_grad()
def logits_tensor(backbone, batch):
    """Float32 CPU logits of one training-style batch, computed in eval mode
    (dropout off). `token_type_ids` is forwarded exactly as in training."""
    was_training = backbone.model.training
    backbone.model.eval()
    try:
        out = backbone.model(**{k: batch[k] for k in FORWARD_KEYS if k in batch},
                             use_cache=False)
    finally:
        backbone.model.train(was_training)
    return out.logits.detach().float().cpu()


def logits_fingerprint(backbone, batch):
    """Deterministic fingerprint of model outputs for resume verification."""
    h = logits_tensor(backbone, batch)
    return {"sum": float(h.double().sum()), "shape": list(h.shape), "norm": float(h.norm())}


def resume_identity(before, after):
    """Compare two logits tensors from `logits_tensor`."""
    if before.shape != after.shape:
        return {"identical": False, "reason": f"shapes {tuple(before.shape)} vs {tuple(after.shape)}"}
    diff = float((before - after).abs().max())
    return {"identical": diff == 0.0, "max_abs_diff": diff,
            "allclose_atol_1e-3": bool(torch.allclose(before, after, atol=1e-3, rtol=0.0))}
