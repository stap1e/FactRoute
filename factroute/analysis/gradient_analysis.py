"""Gradient analysis (spec §13 outputs): per-parameter grad norms and pairwise
cosine similarity between TASK gradients (conflict detection for H3/H4).

A parameter carries ONE `.grad`, so per-task gradients of tasks that share
parameters must be obtained with `torch.autograd.grad` per task. v1's
`task_gradient_cosine(model, param_lists)` read `.grad` for every task, i.e.
compared each task with the accumulated total (review MJ-08).
"""
import torch


def task_gradients(losses, params, retain_graph=False):
    """losses: {task: scalar tensor on a live graph}; params: list of tensors.

    -> {task: 1-D float32 tensor}, the flattened gradient of that task's loss
    w.r.t. `params` (zeros where a parameter is unused by the task).
    """
    if not losses or not params:
        raise ValueError("task_gradients needs at least one loss and one parameter")
    vecs = {}
    items = list(losses.items())
    for i, (task, loss) in enumerate(items):
        grads = torch.autograd.grad(loss, params, retain_graph=retain_graph or i < len(items) - 1,
                                    allow_unused=True)
        vecs[task] = torch.cat([(g if g is not None else torch.zeros_like(p)).detach().float().reshape(-1)
                                for g, p in zip(grads, params)])
    return vecs


def gradient_cosine(vecs):
    """Pairwise cosine between flat per-task gradient vectors -> {"a|b": cos}."""
    out = {}
    tasks = list(vecs)
    for i, a in enumerate(tasks):
        for b in tasks[i + 1:]:
            va, vb = vecs[a][None], vecs[b][None]
            out[f"{a}|{b}"] = round(float(torch.nn.functional.cosine_similarity(va, vb, dim=1)), 5)
    return out


def task_gradient_cosine(losses, params):
    """losses: {task: scalar loss tensor} on a live graph -> pairwise cosine dict."""
    return gradient_cosine(task_gradients(losses, params, retain_graph=False))


def gradient_norms(model):
    out = {}
    for n, p in model.named_parameters():
        if p.grad is not None:
            out[n] = round(float(p.grad.float().norm()), 6)
    return out
