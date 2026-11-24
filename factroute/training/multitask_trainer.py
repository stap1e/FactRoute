"""Multitask trainer (B2-B5): report + fact + align + verify in one loop.

Each optimisation step draws one batch per ACTIVE task; task losses are
computed by the corresponding loss module and combined by
losses.multitask_loss (per-task normalised, report always present). This is a
FIXED multi-task objective — supervision ROUTING (per-sample weights) is the
Phase-4 FactRoute trainer and is deliberately NOT implemented here.
"""
import os

import torch

from ..losses.multitask_loss import multitask_loss
from ..utils.logging import get_logger
from .trainer import build_optimizer, build_scheduler
from .callbacks import CSVLogger, GradNormTracker, MemoryRecorder, now
from .checkpoint import save_checkpoint


class MultitaskTrainer:
    def __init__(self, backbone, loaders, out_dir, training_cfg, loss_weights,
                 heads=None, seed=2026):
        """loaders: dict task -> DataLoader (must include 'report').
        heads: {'fact': FactHead, 'align': ProjectionHead} trained jointly."""
        self.backbone = backbone
        self.loaders = loaders
        self.out_dir = out_dir
        self.cfg = training_cfg
        self.weights = loss_weights
        self.heads = heads or {}
        os.makedirs(out_dir, exist_ok=True)
        self.logger = get_logger("factroute.multitask", os.path.join(out_dir, "train.log"))

        accum = training_cfg["gradient_accumulation_steps"]
        n_steps = min(len(ld) for ld in loaders.values())
        total = n_steps * training_cfg["epochs"]
        params = list(backbone.trainable_parameters()) + list(self.heads.parameters())
        self.optimizer = torch.optim.AdamW(
            [{"params": params, "lr": training_cfg["learning_rate"]}],
            lr=training_cfg["learning_rate"], weight_decay=training_cfg.get("weight_decay", 0.01))
        self.scheduler = build_scheduler(self.optimizer,
                                         training_cfg.get("warmup_ratio", 0.05), total)
        self.accum = accum
        self.csv = CSVLogger(os.path.join(out_dir, "training_log.csv"),
                             ["time", "epoch", "step", "total_loss",
                              "task_losses", "peak_gpu_mb"])
        self.gradnorm = GradNormTracker()
        self.mem = MemoryRecorder()
        self.global_step = 0

    def _batch_to_device(self, batch):
        return {k: (v.to(self.backbone.device_name) if torch.is_tensor(v) else v)
                for k, v in batch.items()}

    def fit(self):
        self.backbone.model.train()
        for h in self.heads.values():
            h.train()
        iters = {t: iter(ld) for t, ld in self.loaders.items()}
        n_steps = min(len(ld) for ld in self.loaders.values())
        for epoch in range(self.cfg["epochs"]):
            for _ in range(n_steps):
                task_losses, ns = {}, {}
                self.optimizer.zero_grad(set_to_none=True)
                for task, it in iters.items():
                    try:
                        batch = self._batch_to_device(next(it))
                    except StopIteration:
                        iters[task] = iter(self.loaders[task])
                        batch = self._batch_to_device(next(iters[task]))
                    if task == "report":
                        out = self.backbone.forward_report(batch)
                        task_losses["report"] = (out.loss, batch["input_ids"].shape[0])
                    elif task == "fact":
                        feats = self.backbone.extract_projected_features(
                            batch["pixel_values"], pooled=True).float()
                        logits = self.heads["fact"](feats)
                        from ..losses.fact_loss import fact_loss
                        loss, n = fact_loss(logits, batch["fact_labels"], batch["fact_mask"])
                        task_losses["fact"] = (loss, n)
                    elif task == "verify":
                        raise NotImplementedError(
                            "verify head training joins Phase 3 (needs the "
                            "generative readout in the training graph); B4 runs "
                            "report+verify via its own config in Phase 3")
                    elif task == "align":
                        feats = self.backbone.extract_projected_features(
                            batch["pixel_values"], pooled=True).float()
                        img = self.heads["align"](feats)
                        txt = self.heads["align"](batch["txt_emb"])
                        from ..losses.alignment_loss import info_nce_loss
                        loss, stats = info_nce_loss(
                            img, txt,
                            forbid_mask=batch.get("same_study_mask"),
                            positive_mask=batch.get("positive_mask"))
                        ns.setdefault("align_negatives", stats.get(
                            "effective_negative_count", 0))
                        task_losses["align"] = (loss, batch["pixel_values"].shape[0])
                total, report = multitask_loss(task_losses, self.weights)
                (total / self.accum).backward()
                if (self.global_step + 1) % self.accum == 0:
                    torch.nn.utils.clip_grad_norm_(
                        params, self.cfg.get("max_grad_norm", 1.0))
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    self.gradnorm.record(self.backbone.model)
                    self.mem.record()
                    self.csv.log(time=now(), epoch=epoch, step=self.global_step,
                                 total_loss=round(float(total.detach()), 5),
                                 task_losses=str(report), peak_gpu_mb=self.mem.peak)
        save_checkpoint(self.out_dir, self.backbone, self.optimizer,
                        self.scheduler, self.global_step, tag="final")
        self.csv.close()
        return self.global_step
