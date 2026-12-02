"""Multitask loop with CLASSIFICATION heads on pooled projected features.

Roles after task D (what this class is and is not):
  * B2 "report + fact" is the GENERATIVE fact-QA stream (data.fact_qa +
    scripts/train.py), not this trainer's classification head;
  * the `fact` head here reads pooled projected features. Under LoRA setting A
    no parameter upstream of it is trainable, so its loss cannot change the
    report model and this trainer REFUSES that setting. The head remains a
    trainable auxiliary OBJECTIVE under settings B/C (a mechanism ablation,
    never a default) or a DIAGNOSTIC PROBE (models.probing); it must never be
    reported as the B2 baseline;
  * B3 / B4 / B5 have no run path through this trainer yet
    (docs/supervision_baseline_implementation.md).

Each micro-step draws one batch per ACTIVE task; task losses are computed by
the corresponding loss module and combined by losses.multitask_loss (per-task
normalised, report always present). Every `gradient_accumulation_steps`
micro-steps make ONE optimizer step. This is a FIXED multi-task objective —
supervision ROUTING (per-sample weights) is the Phase-4 FactRoute trainer and
is deliberately NOT implemented here.

v1 could not complete a single optimizer step under any configuration (review
CR-06): it crashed at construction with the documented `heads` dict, raised
NameError on its first step (accum=1) or never stepped at all (accum>1), and
neither saved the heads nor kept accumulated gradients. Guards added here:

  * a fact / align loss is only accepted when a trainable parameter exists
    upstream of the projected features — under LoRA setting A there is none, so
    B2/B3 would silently equal B1 (review CR-07);
  * an align loader with batch size < 2 is rejected: InfoNCE then has no
    in-batch negative and its loss is identically 0 (review CR-09);
  * verify-head training is NOT implemented and fails at construction.
"""
import json
import math
import os

import torch

from ..losses.multitask_loss import multitask_loss
from ..utils.logging import get_logger, JsonlLogger
from .trainer import build_optimizer, build_scheduler
from .callbacks import CSVLogger, GradNormTracker, MemoryRecorder, now
from .checkpoint import save_checkpoint

AUX_TASKS = ("fact", "align")
KNOWN_TASKS = ("report", "fact", "align", "verify")
ZERO_NEGATIVES_STREAK = 50


def _batch_size(loader):
    """Per-device batch size of a DataLoader, or None when it uses a batch_sampler."""
    return getattr(loader, "batch_size", None)


class MultitaskTrainer:
    def __init__(self, backbone, loaders, out_dir, training_cfg, loss_weights,
                 heads=None, seed=2026):
        """loaders: dict task -> DataLoader (must include 'report').
        heads: mapping task -> nn.Module, e.g. {'fact': FactHead, 'align':
        ProjectionHead}; a plain dict or a ModuleDict (v1 required a non-empty
        ModuleDict without saying so)."""
        if "report" not in loaders:
            raise ValueError("multitask training needs a 'report' loader")
        unknown = sorted(set(loaders) - set(KNOWN_TASKS))
        if unknown:
            raise ValueError(f"unknown task loader(s) {unknown}; known: {KNOWN_TASKS}")
        if "verify" in loaders:
            raise NotImplementedError(
                "verify-head training joins Phase 3 (needs the generative verdict "
                "readout in the training graph); B4 is CONFIG ONLY")
        self.backbone = backbone
        self.loaders = loaders
        self.out_dir = out_dir
        self.cfg = training_cfg
        self.weights = dict(loss_weights)
        self.seed = seed
        self.heads = torch.nn.ModuleDict(dict(heads or {})).to(backbone.device_name)
        for task in AUX_TASKS:
            if task in loaders and task not in self.heads:
                raise ValueError(f"task '{task}' needs heads['{task}']")
        if "align" in loaders:
            bs = _batch_size(loaders["align"])
            if bs is not None and bs < 2:
                raise ValueError(
                    f"the align loader has batch size {bs}: InfoNCE has no in-batch "
                    "negative, so the alignment loss is identically 0 (review CR-09). "
                    "Use an align-specific batch size >= 2.")
        if any(t in loaders for t in AUX_TASKS) and not backbone.feature_path_trainable():
            raise RuntimeError(
                "the fact/align heads read projected image features, but no vision-tower "
                "or projector parameter is trainable (LoRA setting A): their loss cannot "
                "change the report model, so B2/B3 would equal B1 (review CR-07). Use "
                "LoRA setting B/C, or read the heads from inside the language model.")
        self.params = list(backbone.trainable_parameters()) + list(self.heads.parameters())
        if not self.params:
            raise ValueError("nothing is trainable")

        os.makedirs(out_dir, exist_ok=True)
        self.logger = get_logger("factroute.multitask", os.path.join(out_dir, "train.log"))
        self.jlog = JsonlLogger(os.path.join(out_dir, "training_log.jsonl"))
        accum = int(training_cfg["gradient_accumulation_steps"])
        if accum < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1")
        self.accum = accum
        self.micro_per_epoch = min(len(ld) for ld in loaders.values())
        self.steps_per_epoch = max(1, math.ceil(self.micro_per_epoch / accum))
        total_steps = self.steps_per_epoch * int(training_cfg["epochs"])
        self.optimizer = build_optimizer(_ParamSource(backbone.model, self.heads), training_cfg)
        self.scheduler = build_scheduler(self.optimizer, training_cfg.get("warmup_ratio", 0.05),
                                         total_steps)
        self.csv = CSVLogger(os.path.join(out_dir, "training_log.csv"),
                             ["time", "epoch", "step", "total_loss", "task_losses",
                              "peak_gpu_mb"])
        self.gradnorm = GradNormTracker(training_cfg.get("grad_norm_log_every", 20))
        self.mem = MemoryRecorder()
        self.global_step = 0
        self.pending = 0
        self.align_negatives_total = 0
        self.zero_negatives_streak = 0

    def _batch_to_device(self, batch):
        return {k: (v.to(self.backbone.device_name) if torch.is_tensor(v) else v)
                for k, v in batch.items()}

    def _compute_losses(self, iters):
        """One micro-step: every active task contributes (loss, n)."""
        from ..losses.fact_loss import fact_loss
        from ..losses.alignment_loss import info_nce_loss
        task_losses, stats = {}, {}
        for task, it in iters.items():
            try:
                batch = self._batch_to_device(next(it))
            except StopIteration:
                iters[task] = it = iter(self.loaders[task])
                batch = self._batch_to_device(next(it))
            if task == "report":
                out = self.backbone.forward_report(batch)
                task_losses["report"] = (out.loss, batch["input_ids"].shape[0])
            elif task == "fact":
                feats = self.backbone.projected_features(batch["pixel_values"], pooled=True).float()
                loss, n = fact_loss(self.heads["fact"](feats), batch["fact_labels"],
                                    batch["fact_mask"])
                task_losses["fact"] = (loss, n)
            else:                                             # align
                feats = self.backbone.projected_features(batch["pixel_values"], pooled=True).float()
                txt_emb = batch["txt_emb"]
                if txt_emb.shape[-1] != feats.shape[-1]:
                    raise ValueError(
                        f"txt_emb has dim {txt_emb.shape[-1]} but the shared projection head "
                        f"takes {feats.shape[-1]} (image feature dim)")
                img = self.heads["align"](feats)
                txt = self.heads["align"](txt_emb.float())
                loss, st = info_nce_loss(img, txt, forbid_mask=batch.get("same_study_mask"),
                                         positive_mask=batch.get("positive_mask"))
                stats["align_effective_negatives"] = st["effective_negative_count"]
                task_losses["align"] = (loss, batch["pixel_values"].shape[0])
        return task_losses, stats

    def fit(self):
        self.backbone.model.train()
        self.heads.train()
        for epoch in range(int(self.cfg["epochs"])):
            iters = {t: iter(ld) for t, ld in self.loaders.items()}
            for _ in range(self.micro_per_epoch):
                task_losses, stats = self._compute_losses(iters)
                total, report = multitask_loss(task_losses, self.weights)
                if not torch.isfinite(total):
                    raise FloatingPointError(f"non-finite multitask loss at step {self.global_step}")
                (total / self.accum).backward()
                self.pending += 1
                if "align" in task_losses:
                    n_neg = stats["align_effective_negatives"]
                    self.align_negatives_total += n_neg
                    self.zero_negatives_streak = self.zero_negatives_streak + 1 if n_neg == 0 else 0
                    if self.zero_negatives_streak >= ZERO_NEGATIVES_STREAK:
                        raise RuntimeError(
                            f"the alignment loss had no effective negative for "
                            f"{self.zero_negatives_streak} consecutive micro-steps: it "
                            "contributed zero gradient (review CR-09)")
                if self.pending < self.accum:
                    continue
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.params,
                                                                 self.cfg.get("max_grad_norm", 1.0)))
                self.gradnorm.record(grad_norm, self.backbone.gradient_norm_by_module)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1
                self.pending = 0
                self.mem.record()
                lr = self.scheduler.get_last_lr()[0]
                self.csv.log(time=now(), epoch=epoch, step=self.global_step,
                             total_loss=round(float(total.detach()), 5),
                             task_losses=json.dumps({k: v["loss"] for k, v in report.items()}),
                             peak_gpu_mb=self.mem.peak)
                self.jlog.log("train_step", epoch=epoch, step=self.global_step, lr=lr,
                              total_loss=round(float(total.detach()), 5),
                              grad_norm=round(grad_norm, 5), grad_norms=self.gradnorm.last,
                              tasks=report, **stats)
        save_checkpoint(self.out_dir, self.backbone, self.optimizer, self.scheduler,
                        self.global_step, tag="final", heads=dict(self.heads),
                        position={"epoch": int(self.cfg["epochs"]), "batch_in_epoch": 0,
                                  "pending_micro": self.pending})
        self.csv.close()
        summary = {"optimizer_steps": self.global_step,
                   "align_effective_negatives_total": self.align_negatives_total,
                   "seed": self.seed}
        with open(os.path.join(self.out_dir, "training_summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        return self.global_step


class _ParamSource:
    """Lets build_optimizer see backbone + heads as one named-parameter tree."""

    def __init__(self, model, heads):
        self._model, self._heads = model, heads

    def named_parameters(self):
        yield from self._model.named_parameters()
        for n, p in self._heads.named_parameters():
            yield f"heads.{n}", p
