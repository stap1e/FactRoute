"""Masked multi-label BCE loss for direct visual semantic supervision (Phase 3B Algorithm A).

Contract:
  * supervises ONLY explicit binary cells (mask == 1: explicit positive -> 1.0,
    explicit negative -> 0.0 from audited `label_semantics`);
  * uncertain, unknown, blank, merged-zero, and conflicting cells carry mask == 0;
  * single-class training observations (e.g. `no_finding`, which has 0 explicit
    negatives in MIMIC-CXR) are excluded via `active_class_mask`;
  * normalises strictly by `max(sum(m_k), 1)` (Section 4 formula);
  * an all-zero mask returns a finite graph-connected 0.0 scalar (never NaN);
  * computes in float32 for bf16 numerical stability.
"""
import torch
import torch.nn.functional as F


def masked_multilabel_bce(logits, targets, mask, pos_weight=None, active_class_mask=None):
    """Compute masked multi-label BCEWithLogits loss.

    Args:
        logits: (B, K) raw logits from a visual head (any floating dtype).
        targets: (B, K) binary targets in {0, 1} on unmasked positions.
        mask: (B, K) boolean or {0, 1} mask indicating supervision-eligible cells.
        pos_weight: optional (K,) positive-class weights computed from TRAIN split only.
        active_class_mask: optional (K,) bool mask disabling degenerate single-class channels.

    Returns:
        (loss_tensor, stats_dict) where stats_dict reports n_valid, n_pos, n_neg.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D (B, K), got shape {tuple(logits.shape)}")
    if targets.shape != logits.shape or mask.shape != logits.shape:
        raise ValueError(
            f"shape mismatch: logits {tuple(logits.shape)}, targets {tuple(targets.shape)}, "
            f"mask {tuple(mask.shape)}"
        )

    logits_f = logits.float()
    targets_f = targets.to(device=logits.device, dtype=torch.float32)
    eff_mask = mask.to(device=logits.device, dtype=torch.bool)
    if active_class_mask is not None:
        acm = torch.as_tensor(active_class_mask, device=logits.device, dtype=torch.bool)
        if acm.shape != (logits.shape[1],):
            raise ValueError(
                f"active_class_mask must have shape ({logits.shape[1]},), got {tuple(acm.shape)}"
            )
        eff_mask = eff_mask & acm.unsqueeze(0)

    n_valid = int(eff_mask.sum().item())
    if n_valid == 0:
        zero = logits_f.sum() * 0.0
        return zero, {"n_valid": 0, "n_pos": 0, "n_neg": 0}

    valid_targets = targets_f[eff_mask]
    if not bool(((valid_targets == 0.0) | (valid_targets == 1.0)).all().item()):
        raise ValueError("unmasked targets for masked_multilabel_bce must be strictly binary {0, 1}")

    pw = None
    if pos_weight is not None:
        pw = torch.as_tensor(pos_weight, device=logits.device, dtype=torch.float32)
        if pw.shape != (logits.shape[1],):
            raise ValueError(
                f"pos_weight must have shape ({logits.shape[1]},), got {tuple(pw.shape)}"
            )
        if not bool((torch.isfinite(pw) & (pw > 0)).all().item()):
            raise ValueError("pos_weight entries must be finite and > 0")

    per_elem = F.binary_cross_entropy_with_logits(
        logits_f, targets_f, pos_weight=pw, reduction="none"
    )
    eff_mask_f = eff_mask.to(dtype=torch.float32)
    denom = eff_mask_f.sum().clamp_min(1.0)
    loss = (per_elem * eff_mask_f).sum() / denom
    n_pos = int((valid_targets == 1.0).sum().item())
    n_neg = int((valid_targets == 0.0).sum().item())
    return loss, {"n_valid": n_valid, "n_pos": n_pos, "n_neg": n_neg}


__all__ = ["masked_multilabel_bce"]
