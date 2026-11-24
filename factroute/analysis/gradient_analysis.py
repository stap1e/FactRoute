"""Gradient analysis (spec §13 outputs): per-module grad norms and pairwise
cosine similarity between task gradients (conflict detection for H3/H4)."""
import torch


@torch.no_grad()
def _flatten_grads(model, params):
    vecs = []
    for p in params:
        vecs.append(p.grad.detach().float().flatten() if p.grad is not None
                    else torch.zeros(p.numel(), device=next(iter(
                        [q.device for q in params if q.grad is not None] or
                        [torch.device("cpu")])))
        )
    if not vecs:
        return None
    return torch.cat(vecs)


def task_gradient_cosine(model, param_lists):
    """param_lists: {task: [params]} — gradients must ALREADY be accumulated
    per task (run backward separately). Returns pairwise cosine dict."""
    vecs = {t: _flatten_grads(model, ps) for t, ps in param_lists.items()}
    out = {}
    tasks = [t for t, v in vecs.items() if v is not None]
    for i, a in enumerate(tasks):
        for b in tasks[i + 1:]:
            va, vb = vecs[a], vecs[b]
            cos = float(torch.nn.functional.cosine_similarity(
                va, vb, dim=0)) if va.numel() == vb.numel() else float("nan")
            out[f"{a}|{b}"] = round(cos, 5)
    return out


def gradient_norms(model):
    out = {}
    for n, p in model.named_parameters():
        if p.grad is not None:
            out[n] = round(float(p.grad.norm()), 6)
    return out
