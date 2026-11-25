"""Trainer: LoRA SFT loop (report / fact-generative / verify-generative tasks).

Bounded and explicit: AdamW with param-group learning rates (vision/projector
overrides for Settings B/C), cosine schedule with warmup, grad accumulation,
grad-norm clipping, CSV + JSONL logging, checkpoint save/resume, and an
overfit mode for the Phase-1 smoke test (16-32 studies MUST drive the loss
down if the pipeline is wired correctly — that is a plumbing test, NOT
evidence of research effect).

Determinism / resume contract (review CR-02):
  * the sample order of epoch e is a pure function of (seed, e), so a resumed
    run re-walks the same order and skips the already-consumed batches without
    loading them;
  * checkpoints are taken at accumulation boundaries and store the data
    position; `--resume` restores weights, optimizer, scheduler, RNG and that
    position. The result is bit-identical to an uninterrupted run up to GPU
    kernel nondeterminism (tests/test_training.py checks it on CPU).

Normalisation note: each micro-batch loss is the mean over its own supervised
tokens and accumulation averages `gradient_accumulation_steps` such means, so
every REPORT (not every token) carries equal weight. A partial window at the
very end of training is never stepped.
"""
import json
import math
import os

import torch

from ..utils.logging import get_logger, JsonlLogger
from .callbacks import CSVLogger, GradNormTracker, MemoryRecorder, now
from .checkpoint import save_checkpoint, load_checkpoint

CSV_FIELDS = ["time", "epoch", "step", "loss", "lr", "grad_norm", "peak_gpu_mb"]


def build_optimizer(model, cfg):
    lr = cfg["learning_rate"]
    groups = [{"params": [], "lr": lr}]
    vision_lr = cfg.get("vision_learning_rate")
    proj_lr = cfg.get("projector_learning_rate")
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "vision_tower" in n or "vision_model" in n:
            groups[0]["params"].append(p) if vision_lr is None else groups.append(
                {"params": [p], "lr": vision_lr})
        elif "projector" in n:
            groups[0]["params"].append(p) if proj_lr is None else groups.append(
                {"params": [p], "lr": proj_lr})
        else:
            groups[0]["params"].append(p)
    for g in groups:
        g.pop("name", None)
    return torch.optim.AdamW(groups, lr=lr, weight_decay=cfg.get("weight_decay", 0.01))


def build_scheduler(optimizer, warmup_ratio, total_steps):
    """Cosine schedule with linear warmup. As in HF Trainer, the multiplier of
    the FIRST step is 0 (that step does not move the weights)."""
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
        self.loss_fn = loss_fn            # default: HF loss on forward_report outputs
        self.seed = seed
        os.makedirs(out_dir, exist_ok=True)
        self.logger = get_logger("factroute.train", os.path.join(out_dir, "train.log"))
        self.jlog = JsonlLogger(os.path.join(out_dir, "training_log.jsonl"))

        bs = int(training_cfg["per_device_batch_size"])
        accum = int(training_cfg["gradient_accumulation_steps"])
        if bs < 1 or accum < 1:
            raise ValueError("per_device_batch_size and gradient_accumulation_steps must be >= 1")
        self.accum = accum
        self.num_batches = math.ceil(len(train_dataset) / bs)
        total = max(1, math.ceil(self.num_batches / accum)) * int(training_cfg["epochs"])
        self.optimizer = build_optimizer(backbone.model, training_cfg)
        self.scheduler = build_scheduler(optimizer=self.optimizer,
                                         warmup_ratio=training_cfg.get("warmup_ratio", 0.05),
                                         total_steps=total)
        self.max_grad_norm = training_cfg.get("max_grad_norm", 1.0)
        self.save_every = int(training_cfg.get("save_every_steps", 50))
        self.num_workers = int(training_cfg.get("num_workers", 2))
        self.csv = CSVLogger(os.path.join(out_dir, "training_log.csv"), CSV_FIELDS,
                             append=bool(resume_dir))
        self.gradnorm = GradNormTracker(training_cfg.get("grad_norm_log_every", 20))
        self.mem = MemoryRecorder()
        self.global_step = 0
        self.global_micro = 0           # micro-batches consumed since training start
        self.epoch = 0
        self.batch_in_epoch = 0         # batches of `self.epoch` already consumed
        self.n_truncated = 0
        self.resume_dir = None
        if resume_dir:
            self.resume_dir = resume_dir
            self.global_step, pos = load_checkpoint(resume_dir, backbone, self.optimizer,
                                                    self.scheduler)
            if int(pos.get("pending_micro", 0)):
                raise RuntimeError(
                    "this checkpoint holds an un-stepped partial accumulation window "
                    f"({pos['pending_micro']} micro-batches); resume from ckpt_latest")
            self.global_micro = int(pos.get("global_micro", 0))
            self.epoch = int(pos.get("epoch", 0))
            self.batch_in_epoch = int(pos.get("batch_in_epoch", 0))
            if not pos:
                self.logger.warning("checkpoint has no data position (v1 format): resuming "
                                    "the data stream from epoch 0")
            if self.batch_in_epoch >= self.num_batches:
                self.epoch, self.batch_in_epoch = self.epoch + 1, 0
            self.logger.info("resumed from %s at step %d (epoch %d, batch %d)",
                             resume_dir, self.global_step, self.epoch, self.batch_in_epoch)

    # ------------------------------------------------------------ data order
    def epoch_batches(self, epoch):
        """Index batches of one epoch: a pure function of (seed, epoch)."""
        g = torch.Generator()
        g.manual_seed(self.seed * 1_000_003 + int(epoch))
        order = torch.randperm(len(self.train_dataset), generator=g).tolist()
        bs = int(self.cfg["per_device_batch_size"])
        return [order[i:i + bs] for i in range(0, len(order), bs)]

    def _epoch_loader(self, epoch, skip=0):
        batches = self.epoch_batches(epoch)[skip:]
        return torch.utils.data.DataLoader(
            self.train_dataset, batch_sampler=batches, collate_fn=self.collator,
            num_workers=self.num_workers,
            generator=torch.Generator().manual_seed(self.seed * 1_000_003 + int(epoch)))

    # --------------------------------------------------------------- steps
    def _forward_loss(self, batch):
        out = self.backbone.forward_report(batch)
        if self.loss_fn is None:
            loss = out.loss
            if loss is None:
                raise ValueError("model returned no loss; supply loss_fn")
        else:
            loss = self.loss_fn(out.logits, batch["labels"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss {float(loss)} at micro-batch "
                                     f"{self.global_micro}")
        return loss

    def _optimizer_step(self):
        params = self.backbone.trainable_parameters()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm))
        self.gradnorm.record(grad_norm, self.backbone.gradient_norm_by_module)   # before zero_grad
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1
        self.mem.record()
        return grad_norm

    def _save(self, tag, epoch, pending_micro=0):
        return save_checkpoint(
            self.out_dir, self.backbone, self.optimizer, self.scheduler,
            self.global_step, tag=tag,
            position={"epoch": epoch, "batch_in_epoch": self.batch_in_epoch,
                      "global_micro": self.global_micro, "pending_micro": pending_micro})

    def fit(self):
        self.backbone.model.train()
        running, in_window = 0.0, self.global_micro % self.accum
        for epoch in range(self.epoch, int(self.cfg["epochs"])):
            skip = self.batch_in_epoch if epoch == self.epoch else 0
            self.epoch, self.batch_in_epoch = epoch, skip
            for batch in self._epoch_loader(epoch, skip):
                batch = {k: (v.to(self.backbone.device_name) if torch.is_tensor(v) else v)
                         for k, v in batch.items()}
                loss = self._forward_loss(batch)
                (loss / self.accum).backward()
                running += float(loss.detach())
                in_window += 1
                self.global_micro += 1
                self.batch_in_epoch += 1
                self.n_truncated += int(batch.get("n_truncated", 0))
                if in_window < self.accum:
                    continue
                grad_norm = self._optimizer_step()
                lr = self.scheduler.get_last_lr()[0]
                mean_loss = round(running / self.accum, 5)
                self.csv.log(time=now(), epoch=epoch, step=self.global_step,
                             loss=mean_loss, lr=lr, grad_norm=round(grad_norm, 5),
                             peak_gpu_mb=self.mem.peak)
                self.jlog.log("train_step", epoch=epoch, step=self.global_step, loss=mean_loss,
                              lr=lr, grad_norms=self.gradnorm.last)
                running, in_window = 0.0, 0.0
                if self.save_every and self.global_step % self.save_every == 0:
                    self._save("latest", epoch)
            # a partial window at an epoch boundary keeps accumulating into the next epoch
        self._save("final", self.epoch, pending_micro=in_window)
        self.csv.close()
        summary = {"optimizer_steps": self.global_step, "micro_batches": self.global_micro,
                   "epochs": int(self.cfg["epochs"]), "n_truncated": self.n_truncated,
                   "unstepped_partial_micro": in_window, "seed": self.seed,
                   "resumed_from": self.resume_dir}
        with open(os.path.join(self.out_dir, "training_summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        self.jlog.log("train_end", **summary)
        return self.global_step
