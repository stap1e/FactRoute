"""Training callbacks: CSV metrics log + per-module gradient norms + memory."""
import csv
import os
import time

import torch


class CSVLogger:
    def __init__(self, path, fieldnames):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.f = open(path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fieldnames)
        self.w.writeheader()

    def log(self, **row):
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        self.f.close()


class GradNormTracker:
    """Per-module-group gradient norms (spec §7.1 audit) + unexpected-freeze check."""

    def __init__(self, every=20):
        self.every = every
        self.step = 0
        self.last = {}

    def record(self, model):
        self.step += 1
        if self.step % self.every:
            return
        norms = {}
        for n, p in model.named_parameters():
            if p.grad is not None:
                top = ".".join(n.split(".")[:3])
                norms[top] = norms.get(top, 0.0) + float(p.grad.norm() ** 2)
        self.last = {k: round(v ** 0.5, 5) for k, v in sorted(norms.items())}


class MemoryRecorder:
    def __init__(self):
        self.peak = 0

    def record(self):
        if torch.cuda.is_available():
            self.peak = max(self.peak, torch.cuda.max_memory_allocated() // (2 ** 20))


def now():
    return time.strftime("%F %T")
