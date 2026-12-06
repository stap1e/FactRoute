"""Unified multi-objective trainer for FactRoute Phase 3B.

Implements the Section 7 unified objective with independent configuration switches:
    L = lambda_report * L_report
      + lambda_fact * L_fact
      + lambda_ctx * L_context_fact
      + lambda_visual * L_visual

Supports:
  * Report-only SFT (B1-Clean replication, B1-Extended with exact `max_steps` cap);
  * Ordinary Fact QA (`B2`: report + fact) and Context-Conditioned Fact QA
    (`B2-Ctx`: report + context_fact) with matched exposure;
  * Standalone frozen visual probing (Stage C A1/A2/A3 on frozen E_v(I)) AND
    Visual LoRA + Concept Query (Setting C-VisOnly);
  * Joint 2x2 factorial training (Stage D: Baseline / Visual / Context / Full)
    using single-pass visual feature hooks to avoid duplicate SigLIP passes;
  * Differential LR parameter groups (`language_model`, `projector`,
    `vision_tower`, `visual_head`), full checkpoint save/resume (adapter +
    visual_head + optimizer + scheduler + RNG + data position), periodic
    snapshots, per-objective loss logging, per-component grad norms, peak VRAM,
    and processed + supervised token accounting.

Guardrail: when `lambda_visual > 0` and `allow_frozen_visual_probe=False`,
refuses to train if zero upstream parameters are trainable along the selected
`feature_source` (prevents silent probing disguised as representation learning).
"""
import json
import math
import os
import shutil
import time
from collections import Counter

import torch

from ..constants import IGNORE_INDEX
from ..losses.visual_loss import masked_multilabel_bce
from ..models.medgemma import module_group
from ..utils.logging import get_logger, JsonlLogger
from ..utils.reproducibility import rng_states, load_rng_states
from .callbacks import CSVLogger, GradNormTracker, MemoryRecorder, now
from .checkpoint import HEADS_FILE, STATE_FILE, ckpt_dir
from .trainer import build_scheduler

PHASE3B_CSV_FIELDS = [
    "time", "epoch", "step", "loss_total", "loss_report", "loss_fact",
    "loss_context_fact", "loss_visual", "lr", "grad_norm", "peak_gpu_mb",
    "sup_tokens", "total_tokens", "images", "elapsed_s",
]


def _aggregate_study_logits(per_image_logits, images_per_study):
    """Aggregate (sum_M, K) image logits -> (B, K) study logits via mean per study."""
    if not images_per_study or all(m == 1 for m in images_per_study):
        return per_image_logits
    chunks = torch.split(per_image_logits, list(images_per_study), dim=0)
    return torch.stack([c.mean(dim=0) for c in chunks], dim=0)


def build_phase3b_optimizer(backbone, visual_head, cfg):
    """Build AdamW with named differential-LR parameter groups + audit summary."""
    base_lr = float(cfg["learning_rate"])
    vision_lr = float(cfg.get("vision_learning_rate", base_lr))
    proj_lr = float(cfg.get("projector_learning_rate", base_lr))
    head_lr = float(cfg.get("visual_head_learning_rate", base_lr))
    wd = float(cfg.get("weight_decay", 0.01))

    buckets = {
        "language_model": {"params": [], "lr": base_lr, "group_name": "language_model"},
        "vision_tower": {"params": [], "lr": vision_lr, "group_name": "vision_tower"},
        "projector": {"params": [], "lr": proj_lr, "group_name": "projector"},
        "visual_head": {"params": [], "lr": head_lr, "group_name": "visual_head"},
        "other": {"params": [], "lr": base_lr, "group_name": "other"},
    }

    if backbone is not None and backbone.model is not None:
        for n, p in backbone.model.named_parameters():
            if not p.requires_grad:
                continue
            g = module_group(n)
            buckets.get(g, buckets["other"])["params"].append(p)

    if visual_head is not None:
        for _n, p in visual_head.named_parameters():
            if p.requires_grad:
                buckets["visual_head"]["params"].append(p)

    groups = [b for b in buckets.values() if b["params"]]
    if not groups:
        raise ValueError("no trainable parameters found across backbone and visual_head")

    opt = torch.optim.AdamW(groups, lr=base_lr, weight_decay=wd)
    info = [
        {
            "group_name": g["group_name"],
            "lr": g["lr"],
            "weight_decay": wd,
            "n_tensors": len(g["params"]),
            "n_params": int(sum(p.numel() for p in g["params"])),
        }
        for g in groups
    ]
    return opt, info


def save_phase3b_checkpoint(out_dir, backbone, optimizer, scheduler, step,
                            tag="latest", visual_head=None, position=None,
                            extra_meta=None):
    """Atomic full-state save supporting BOTH PEFT backbones and frozen-backbone probes."""
    d = ckpt_dir(out_dir, tag)
    tmp = d + ".tmp"
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)

    has_adapter = False
    if backbone is not None and hasattr(backbone, "save_adapter"):
        is_peft = backbone.is_peft() if hasattr(backbone, "is_peft") else True
        if is_peft:
            backbone.save_adapter(tmp)
            has_adapter = True

    if visual_head is not None:
        torch.save(
            {"visual_head": visual_head.state_dict()},
            os.path.join(tmp, HEADS_FILE),
        )

    torch.save({
        "step": int(step),
        "has_adapter": has_adapter,
        "has_visual_head": visual_head is not None,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng": rng_states(),
        "position": dict(position or {}),
        "extra_meta": dict(extra_meta or {}),
        "format": 3,
    }, os.path.join(tmp, STATE_FILE))

    if os.path.isdir(d):
        shutil.rmtree(d)
    os.replace(tmp, d)
    return d


def save_phase3b_snapshot(out_dir, backbone, step, visual_head=None):
    """Lightweight inference-only snapshot (adapter + optional visual_head, no optimizer)."""
    d = ckpt_dir(out_dir, f"step{int(step)}")
    if os.path.isdir(d):
        return d
    os.makedirs(d, exist_ok=True)
    has_adapter = False
    if backbone is not None and hasattr(backbone, "save_adapter"):
        is_peft = backbone.is_peft() if hasattr(backbone, "is_peft") else True
        if is_peft:
            backbone.save_adapter(d)
            has_adapter = True
    if visual_head is not None:
        torch.save({"visual_head": visual_head.state_dict()}, os.path.join(d, HEADS_FILE))
    with open(os.path.join(d, "snapshot.json"), "w") as f:
        json.dump(
            {
                "step": int(step),
                "has_adapter": has_adapter,
                "has_visual_head": visual_head is not None,
                "resumable": False,
                "created": time.strftime("%F %T"),
            },
            f,
            indent=1,
        )
    return d


def load_phase3b_checkpoint(ckpt_path, backbone, optimizer, scheduler,
                            visual_head=None, strict=True):
    """Restore adapter (if present), visual_head (if present), optimizer, scheduler, RNG."""
    state_path = os.path.join(ckpt_path, STATE_FILE)
    if not os.path.exists(state_path):
        raise FileNotFoundError(f"{state_path}: not a checkpoint directory")
    state = torch.load(state_path, map_location="cpu", weights_only=False)

    if state.get("has_adapter", True) and backbone is not None and hasattr(backbone, "load_adapter"):
        is_peft = backbone.is_peft() if hasattr(backbone, "is_peft") else True
        if is_peft:
            backbone.load_adapter(ckpt_path)

    if visual_head is not None:
        heads_path = os.path.join(ckpt_path, HEADS_FILE)
        if not os.path.exists(heads_path):
            raise FileNotFoundError(f"{heads_path} missing in checkpoint {ckpt_path}")
        saved = torch.load(heads_path, map_location="cpu", weights_only=True)
        visual_head.load_state_dict(saved["visual_head"])

    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])
    if "rng" in state:
        load_rng_states(state["rng"], strict=strict)
    return int(state["step"]), dict(state.get("position") or {})


class Phase3BTrainer:
    """Unified multi-objective trainer for Phase 3B experiments."""

    def __init__(self, backbone, collator, train_dataset, out_dir, training_cfg,
                 objectives_cfg=None, visual_head=None, visual_cfg=None,
                 pos_weight=None, active_class_mask=None,
                 seed=2026, resume_dir=None):
        self.backbone = backbone
        self.collator = collator
        self.train_dataset = train_dataset
        self.out_dir = out_dir
        self.cfg = dict(training_cfg)
        self.seed = int(seed)

        obj = dict(objectives_cfg or {})
        self.lam_report = float(obj.get("report", 1.0))
        self.lam_fact = float(obj.get("fact", 0.0))
        self.lam_ctx = float(obj.get("context_fact", 0.0))
        self.lam_visual = float(obj.get("visual", 0.0))

        vcfg = dict(visual_cfg or {})
        self.feature_source = str(vcfg.get("feature_source", "vision"))
        self.allow_frozen_visual_probe = bool(vcfg.get("allow_frozen_visual_probe", False))
        self.visual_head = visual_head.to(backbone.device_name) if visual_head is not None else None
        self.pos_weight = (
            torch.as_tensor(pos_weight, dtype=torch.float32, device=backbone.device_name)
            if pos_weight is not None else None
        )
        self.active_class_mask = (
            torch.as_tensor(active_class_mask, dtype=torch.bool, device=backbone.device_name)
            if active_class_mask is not None else None
        )

        # Strict gradient-flow guard for Algorithm A
        if self.lam_visual > 0:
            if self.visual_head is None:
                raise ValueError("objectives.visual > 0 requires a visual_head")
            if not self.allow_frozen_visual_probe:
                upstream = (
                    backbone.visual_path_trainable(self.feature_source)
                    if hasattr(backbone, "visual_path_trainable")
                    else backbone.feature_path_trainable()
                )
                if not upstream:
                    raise RuntimeError(
                        f"objectives.visual={self.lam_visual} with feature_source={self.feature_source!r}, "
                        "but ZERO upstream visual/projector parameters are trainable. "
                        "Use Setting C (or Setting B with feature_source='projected'), "
                        "or explicitly set visual.allow_frozen_visual_probe=True for a frozen probe."
                    )

        bs = int(self.cfg["per_device_batch_size"])
        accum = int(self.cfg["gradient_accumulation_steps"])
        if bs < 1 or accum < 1:
            raise ValueError("per_device_batch_size and gradient_accumulation_steps must be >= 1")
        self.bs = bs
        self.accum = accum
        self.epochs = int(self.cfg["epochs"])
        self.num_batches = math.ceil(len(train_dataset) / bs)
        full_steps = max(1, (self.num_batches * self.epochs) // accum)
        max_steps_cfg = self.cfg.get("max_steps")
        self.max_steps = int(max_steps_cfg) if max_steps_cfg is not None else None
        self.total_steps = min(full_steps, self.max_steps) if self.max_steps else full_steps

        os.makedirs(out_dir, exist_ok=True)
        self.logger = get_logger("factroute.phase3b", os.path.join(out_dir, "train.log"))
        self.jlog = JsonlLogger(os.path.join(out_dir, "training_log.jsonl"))

        self.optimizer, self.param_groups_info = build_phase3b_optimizer(
            backbone, self.visual_head, self.cfg
        )
        self.scheduler = build_scheduler(
            self.optimizer,
            warmup_ratio=float(self.cfg.get("warmup_ratio", 0.05)),
            total_steps=max(1, self.total_steps),
        )
        self.max_grad_norm = float(self.cfg.get("max_grad_norm", 1.0))
        self.save_every = int(self.cfg.get("save_every_steps", 50))
        self.snapshot_every = int(self.cfg.get("snapshot_every_steps", 0))
        self.snapshot_steps = sorted({int(x) for x in self.cfg.get("snapshot_steps", [])})
        self.num_workers = int(self.cfg.get("num_workers", 2))

        self.csv = CSVLogger(
            os.path.join(out_dir, "training_log.csv"),
            PHASE3B_CSV_FIELDS,
            append=bool(resume_dir),
        )
        self.gradnorm = GradNormTracker(int(self.cfg.get("grad_norm_log_every", 20)))
        self.mem = MemoryRecorder()

        self.t_start = time.time()
        self.totals = Counter()
        self.instances_by_task = Counter()
        self.nonfinite_grad_norms = 0
        self.n_truncated = 0
        self.global_step = 0
        self.global_micro = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.resume_dir = None

        if resume_dir:
            self.resume_dir = resume_dir
            self.global_step, pos = load_phase3b_checkpoint(
                resume_dir, backbone, self.optimizer, self.scheduler,
                visual_head=self.visual_head,
            )
            if int(pos.get("pending_micro", 0)):
                raise RuntimeError(
                    "checkpoint holds an un-stepped partial accumulation window "
                    f"({pos['pending_micro']} micro-batches); resume from ckpt_latest"
                )
            self.global_micro = int(pos.get("global_micro", 0))
            self.epoch = int(pos.get("epoch", 0))
            self.batch_in_epoch = int(pos.get("batch_in_epoch", 0))
            if self.batch_in_epoch >= self.num_batches:
                self.epoch, self.batch_in_epoch = self.epoch + 1, 0
            self.logger.info(
                "resumed Phase 3B from %s at step %d (epoch %d, batch %d)",
                resume_dir, self.global_step, self.epoch, self.batch_in_epoch,
            )

    def trainable_parameters(self):
        params = list(self.backbone.trainable_parameters()) if self.backbone is not None else []
        if self.visual_head is not None:
            params.extend(p for p in self.visual_head.parameters() if p.requires_grad)
        return params

    def gradient_norm_by_module(self):
        norms = dict(self.backbone.gradient_norm_by_module()) if self.backbone is not None else {}
        if self.visual_head is not None:
            sq = sum(
                float(p.grad.float().norm() ** 2)
                for p in self.visual_head.parameters() if p.grad is not None
            )
            if sq > 0 or any(p.grad is not None for p in self.visual_head.parameters()):
                norms["visual_head"] = sq ** 0.5
        return {k: round(float(v), 6) for k, v in sorted(norms.items())}

    def epoch_batches(self, epoch):
        g = torch.Generator()
        g.manual_seed(self.seed * 1_000_003 + int(epoch))
        order = torch.randperm(len(self.train_dataset), generator=g).tolist()
        return [order[i:i + self.bs] for i in range(0, len(order), self.bs)]

    def _epoch_loader(self, epoch, skip=0):
        batches = self.epoch_batches(epoch)[skip:]
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_sampler=batches,
            collate_fn=self.collator,
            num_workers=self.num_workers,
            generator=torch.Generator().manual_seed(self.seed * 1_000_003 + int(epoch)),
        )

    def _compute_visual_loss(self, visual_tokens, batch):
        per_img_logits = self.visual_head(visual_tokens)
        study_logits = _aggregate_study_logits(per_img_logits, batch.get("images_per_study"))
        loss_vis, stats = masked_multilabel_bce(
            study_logits,
            batch["visual_labels"],
            batch["visual_mask"],
            pos_weight=self.pos_weight,
            active_class_mask=self.active_class_mask,
        )
        return loss_vis, stats

    def _forward_micro(self, batch):
        """Compute total weighted loss and unweighted per-objective components."""
        task = batch.get("kind") or batch.get("tasks", ["report_sft"])[0]
        parts = {}
        total = None

        if task == "visual_only":
            if self.lam_visual <= 0 or self.visual_head is None:
                raise RuntimeError("received visual_only batch with lam_visual == 0")
            if self.feature_source == "vision":
                z = self.backbone.vision_features(batch["pixel_values"], pooled=False)
            else:
                z = self.backbone.projected_features(batch["pixel_values"], pooled=False)
            l_vis, _st = self._compute_visual_loss(z, batch)
            parts["visual"] = float(l_vis.detach())
            total = self.lam_visual * l_vis

        elif task == "report_sft":
            if self.lam_visual > 0 and "visual_labels" in batch:
                out, z = self.backbone.forward_report_with_visual(
                    batch, feature_source=self.feature_source
                )
                l_rep = out.loss
                l_vis, _st = self._compute_visual_loss(z, batch)
                parts["report"] = float(l_rep.detach())
                parts["visual"] = float(l_vis.detach())
                total = self.lam_report * l_rep + self.lam_visual * l_vis
            else:
                out = self.backbone.forward_report(batch)
                l_rep = out.loss
                parts["report"] = float(l_rep.detach())
                total = self.lam_report * l_rep

        elif task == "fact_prediction":
            out = self.backbone.forward_report(batch)
            l_fact = out.loss
            parts["fact"] = float(l_fact.detach())
            total = self.lam_fact * l_fact

        elif task == "context_fact_qa":
            out = self.backbone.forward_report(batch)
            l_ctx = out.loss
            parts["context_fact"] = float(l_ctx.detach())
            total = self.lam_ctx * l_ctx

        else:
            out = self.backbone.forward_report(batch)
            l_rep = out.loss
            parts[task] = float(l_rep.detach())
            total = self.lam_report * l_rep

        if total is None or not torch.isfinite(total):
            raise FloatingPointError(
                f"non-finite loss {total} for task={task!r} at micro-batch {self.global_micro}"
            )
        return total, parts, task

    def _optimizer_step(self):
        params = self.trainable_parameters()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm))
        if not math.isfinite(grad_norm):
            self.nonfinite_grad_norms += 1
            self.logger.warning(
                "non-finite grad_norm %r at step %d", grad_norm, self.global_step + 1
            )
        self.gradnorm.record(grad_norm, self.gradient_norm_by_module)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1
        self.mem.record()
        return grad_norm

    def _save(self, tag, epoch, pending_micro=0):
        return save_phase3b_checkpoint(
            self.out_dir,
            self.backbone,
            self.optimizer,
            self.scheduler,
            self.global_step,
            tag=tag,
            visual_head=self.visual_head,
            position={
                "epoch": epoch,
                "batch_in_epoch": self.batch_in_epoch,
                "global_micro": self.global_micro,
                "pending_micro": pending_micro,
            },
        )

    def fit(self):
        if self.backbone is not None and self.backbone.model is not None:
            if self.backbone.trainable_parameters():
                self.backbone.model.train()
            else:
                self.backbone.model.eval()
        if self.visual_head is not None:
            self.visual_head.train()

        running_total = 0.0
        in_window = self.global_micro % self.accum
        obj_sums = {}
        step_sup = step_tot_tok = step_img = 0
        stopped_early = False

        for epoch in range(self.epoch, self.epochs):
            if self.max_steps is not None and self.global_step >= self.max_steps:
                stopped_early = True
                break
            skip = self.batch_in_epoch if epoch == self.epoch else 0
            self.epoch, self.batch_in_epoch = epoch, skip

            for batch in self._epoch_loader(epoch, skip):
                batch = {
                    k: (v.to(self.backbone.device_name) if torch.is_tensor(v) else v)
                    for k, v in batch.items()
                }
                loss, parts, task = self._forward_micro(batch)
                (loss / self.accum).backward()

                running_total += float(loss.detach())
                for k, v in parts.items():
                    rec = obj_sums.setdefault(k, [0.0, 0])
                    rec[0] += v
                    rec[1] += 1

                sup = int((batch["labels"] != IGNORE_INDEX).sum()) if torch.is_tensor(batch.get("labels")) else 0
                tot_tok = int(batch["attention_mask"].sum()) if torch.is_tensor(batch.get("attention_mask")) else 0
                n_img = int(batch["pixel_values"].shape[0]) if torch.is_tensor(batch.get("pixel_values")) else 0
                n_inst = len(batch.get("tasks", [task]))

                self.totals["sup_tokens"] += sup
                self.totals["total_tokens"] += tot_tok
                self.totals["images"] += n_img
                self.totals["instances"] += n_inst
                self.instances_by_task[task] += n_inst
                step_sup += sup
                step_tot_tok += tot_tok
                step_img += n_img
                in_window += 1
                self.global_micro += 1
                self.batch_in_epoch += 1
                self.n_truncated += int(batch.get("n_truncated", 0))

                if in_window < self.accum:
                    continue

                grad_norm = self._optimizer_step()
                lr = self.scheduler.get_last_lr()[0]
                mean_total = round(running_total / self.accum, 5)
                obj_means = {k: round(s / n, 5) for k, (s, n) in sorted(obj_sums.items())}
                elapsed = round(time.time() - self.t_start, 2)

                self.csv.log(
                    time=now(),
                    epoch=epoch,
                    step=self.global_step,
                    loss_total=mean_total,
                    loss_report=obj_means.get("report", ""),
                    loss_fact=obj_means.get("fact", ""),
                    loss_context_fact=obj_means.get("context_fact", ""),
                    loss_visual=obj_means.get("visual", ""),
                    lr=lr,
                    grad_norm=round(grad_norm, 5),
                    peak_gpu_mb=self.mem.peak,
                    sup_tokens=step_sup,
                    total_tokens=step_tot_tok,
                    images=step_img,
                    elapsed_s=elapsed,
                )
                self.jlog.log(
                    "train_step",
                    epoch=epoch,
                    step=self.global_step,
                    loss_total=mean_total,
                    losses=obj_means,
                    lr=lr,
                    grad_norms=self.gradnorm.last,
                    peak_gpu_mb=self.mem.peak,
                    sup_tokens=step_sup,
                    total_tokens=step_tot_tok,
                    images=step_img,
                    elapsed_s=elapsed,
                    instances_by_task=dict(self.instances_by_task),
                )

                running_total = 0.0
                in_window = 0
                obj_sums = {}
                step_sup = step_tot_tok = step_img = 0

                if self.save_every and self.global_step % self.save_every == 0:
                    self._save("latest", epoch)
                if self.snapshot_every and self.global_step % self.snapshot_every == 0:
                    save_phase3b_snapshot(self.out_dir, self.backbone, self.global_step, self.visual_head)
                if self.global_step in self.snapshot_steps:
                    save_phase3b_snapshot(self.out_dir, self.backbone, self.global_step, self.visual_head)

                if self.max_steps is not None and self.global_step >= self.max_steps:
                    stopped_early = True
                    break

        self._save("final", self.epoch, pending_micro=in_window)
        self.csv.close()
        wall_s = round(time.time() - self.t_start, 2)
        summary = {
            "optimizer_steps": self.global_step,
            "target_total_steps": self.total_steps,
            "max_steps": self.max_steps,
            "stopped_at_max_steps": stopped_early,
            "micro_batches": self.global_micro,
            "epochs": self.epochs,
            "n_truncated": self.n_truncated,
            "unstepped_partial_micro": in_window,
            "seed": self.seed,
            "resumed_from": self.resume_dir,
            "wall_seconds": wall_s,
            "gpu_hours": round(wall_s / 3600.0, 5),
            "peak_gpu_mb": self.mem.peak,
            "sup_tokens": self.totals["sup_tokens"],
            "total_tokens": self.totals["total_tokens"],
            "images": self.totals["images"],
            "instances": self.totals["instances"],
            "instances_by_task": dict(self.instances_by_task),
            "nonfinite_grad_norms": self.nonfinite_grad_norms,
            "param_groups": self.param_groups_info,
            "snapshots": sorted(self.snapshot_steps),
            "objectives": {
                "report": self.lam_report,
                "fact": self.lam_fact,
                "context_fact": self.lam_ctx,
                "visual": self.lam_visual,
            },
        }
        with open(os.path.join(self.out_dir, "training_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        self.jlog.log("train_end", **summary)
        return self.global_step


__all__ = [
    "PHASE3B_CSV_FIELDS",
    "build_phase3b_optimizer",
    "save_phase3b_checkpoint",
    "save_phase3b_snapshot",
    "load_phase3b_checkpoint",
    "Phase3BTrainer",
]
