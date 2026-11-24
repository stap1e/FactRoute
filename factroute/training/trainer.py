"""Trainer: LoRA SFT loop (report / fact-generative / verify-generative tasks).

Bounded and explicit: AdamW with param-group learning rates (vision/projector
overrides for Settings B/C), cosine schedule with warmup, grad accumulation,
grad-norm clipping, CSV + JSONL logging, checkpoint save/resume, and an
overfit mode for the Phase-1 smoke test (16-32 studies MUST drive the loss
down if the pipeline is wired correctly — that is a plumbing test, NOT
evidence of research effect).
"""
import math
import os

import torch

from ..utils.logging import get_logger, JsonlLogger
from .callbacks import CSVLogger, GradNormTracker, MemoryRecorder, now
from .checkpoint import save_checkpoint, load_checkpoint


def build_optimizer(model, cfg):
    lr = cfg["learning_rate"]
    groups = [{"params": [], "name": "language_lora", "lr": lr}]
    vision_lr = cfg.get("vision_learning_rate")
    proj_lr = cfg.get("projector_learning_rate")
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "vision_tower" in n or "vision_model" in n:
            groups[0]["params"].append(p) if vision_lr is None else groups.append(
                {"params": [p], "name": "vision", "lr": vision_lr})
        elif "projector" in n:
            groups[0]["params"].append(p) if proj_lr is None else groups.append(
                {"params": [p], "name": "projector", "lr": proj_lr})
        else:
            groups[0]["params"].append(p)
    for g in groups:
        g.pop("name", None)
    return torch.optim.AdamW(groups, lr=lr, weight_decay=cfg.get("weight_decay", 0.01))


def build_scheduler(optimizer, warmup_ratio, total_steps):
    warmup = max(1, int(warmup_ratio * total_steps))

    def fn(step):
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


class Trainer:
    def __init__(self, backbone, collator, train_dataset, out_dir,
                 training_cfg, seed=2026, val_dataset=None, resume_dir=None,
                 loss_fn=None):
        self.backbone = backbone
        self.collator = collator
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.out_dir = out_dir
        self.cfg = training_cfg
        self.loss_fn = loss_fn            # default: report_loss on HF outputs
        os.makedirs(out_dir, exist_ok=True)
        self.logger = get_logger("factroute.train", os.path.join(out_dir, "train.log"))
        self.jlog = JsonlLogger(os.path.join(out_dir, "training_log.jsonl"))

        bs = training_cfg["per_device_batch_size"]
        accum = training_cfg["gradient_accumulation_steps"]
        self.loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=bs, shuffle=True,
            collate_fn=collator, num_workers=2, drop_last=False)
        steps_per_epoch = max(1, math.ceil(len(self.loader) / accum))
        total = steps_per_epoch * training_cfg["epochs"]
        self.optimizer = build_optimizer(backbone.model, training_cfg)
        self.scheduler = build_scheduler(optimizer=self.optimizer,
                                         warmup_ratio=training_cfg.get("warmup_ratio", 0.05),
                                         total_steps=total)
        self.accum = accum
        self.max_grad_norm = training_cfg.get("max_grad_norm", 1.0)
        self.csv = CSVLogger(os.path.join(out_dir, "training_log.csv"),
                             ["time", "epoch", "step", "loss", "lr",
                              "peak_gpu_mb"])
        self.gradnorm = GradNormTracker()
        self.mem = MemoryRecorder()
        self.global_step = 0
        if resume_dir:
            self.global_step = load_checkpoint(resume_dir, backbone, self.optimizer,
                                               self.scheduler)
            self.logger.info("resumed from %s at step %d", resume_dir, self.global_step)

    def _forward_loss(self, batch):
        out = self.backbone.forward_report(batch)
        if self.loss_fn is None:
            loss = out.loss
            if loss is None:
                raise ValueError("model returned no loss; supply loss_fn")
        else:
            loss = self.loss_fn(out.logits, batch["labels"])
        return loss

    def fit(self):
        self.backbone.model.train()
        running = 0.0
        micro = 0
        for epoch in range(self.cfg["epochs"]):
            for batch in self.loader:
                batch = {k: (v.to(self.backbone.device_name) if torch.is_tensor(v) else v)
                         for k, v in batch.items()}
                loss = self._forward_loss(batch)
                (loss / self.accum).backward()
                running += float(loss.detach())
                micro += 1
                if micro % self.accum:
                    continue
                torch.nn.utils.clip_grad_norm_(self.backbone.trainable_parameters(),
                                               self.max_grad_norm)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1
                self.gradnorm.record(self.backbone.model)
                self.mem.record()
                self.csv.log(time=now(), epoch=epoch, step=self.global_step,
                             loss=round(running / self.accum, 5),
                             lr=self.scheduler.get_last_lr()[0],
                             peak_gpu_mb=self.mem.peak)
                self.jlog.log("train_step", epoch=epoch, step=self.global_step,
                              loss=round(running / self.accum, 5),
                              grad_norms=self.gradnorm.last)
                running = 0.0
                if self.global_step % 50 == 0:
                    save_checkpoint(self.out_dir, self.backbone, self.optimizer,
                                    self.scheduler, self.global_step)
        save_checkpoint(self.out_dir, self.backbone, self.optimizer,
                        self.scheduler, self.global_step, tag="final")
        self.csv.close()
        return self.global_step
