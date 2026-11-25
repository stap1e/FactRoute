"""Training callbacks: CSV metrics log + per-module gradient norms + memory."""
import csv
import os
import time

import torch


class CSVLogger:
    def __init__(self, path, fieldnames, append=False):
        """append=True continues an existing file (resume) instead of
        truncating the pre-interruption rows."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        resume = append and os.path.exists(path) and os.path.getsize(path) > 0
        self.f = open(path, "a" if resume else "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fieldnames)
        if not resume:
            self.w.writeheader()

    def log(self, **row):
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        self.f.close()


class GradNormTracker:
    """Per-step total grad norm + per-module norms every `every` steps.

    Must be fed BEFORE the gradients are cleared: v1 recorded after
    `optimizer.zero_grad(set_to_none=True)`, so every logged value was `{}`
    (review MJ-05).
    """

    def __init__(self, every=20):
        self.every = max(1, int(every))
        self.step = 0
        self.last = {}

    def record(self, total_norm=None, by_module_fn=None):
        self.step += 1
        self.last = {"total": round(float(total_norm), 5)} if total_norm is not None else {}
        if by_module_fn is not None and self.step % self.every == 1:
            self.last["by_module"] = by_module_fn()
        return self.last


class MemoryRecorder:
    def __init__(self):
        self.peak = 0

    def record(self):
        if torch.cuda.is_available():
            self.peak = max(self.peak, torch.cuda.max_memory_allocated() // (2 ** 20))


def now():
    return time.strftime("%F %T")
