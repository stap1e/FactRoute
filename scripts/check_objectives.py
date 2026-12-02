#!/usr/bin/env python3
"""Isolated real-model objective checks (tasks D / F; task document §18).

For every objective (stream) a config declares, ONE batch of that objective
ALONE goes through forward + backward, and the check reports the loss, its
finiteness, the gradient norm per module group (vision tower / projector /
language model), the trainable tensors with a non-zero gradient by LoRA side,
and whether any frozen parameter received one. A non-zero TOTAL gradient proves
nothing about an auxiliary objective, so nothing is combined here.

With --steps N, N optimizer steps of that objective alone are also taken on the
same batch and their losses recorded (non-finite fails the check). Bounded by
design: a few studies, one small batch per objective, no training run. Because
one backbone serves all configs, a check with --steps sees the weights updated
by the earlier objectives (fine for gradient flow; not a training result).

-> <outputs_root>/metrics/objective_checks_<timestamp>.json
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _gpu_pin import pin_gpu_from_argv  # noqa: E402

pin_gpu_from_argv()

import torch  # noqa: E402

from factroute.utils.config import load_config, resolve_paths, path_for, output_dir, processed_dir  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute.utils.reproducibility import set_seed  # noqa: E402
from factroute.data.manifests import load_manifest  # noqa: E402
from factroute.data.pair_builder import build_instances  # noqa: E402
from factroute.data import fact_qa as FQ  # noqa: E402
from factroute.data import streams as ST  # noqa: E402
from factroute.data.task_dataset import StreamDataset  # noqa: E402
from factroute.data.collator import TaskCollator, StreamCollator  # noqa: E402
from factroute.models.medgemma import MedGemmaBackbone  # noqa: E402
from factroute.training.trainer import build_optimizer  # noqa: E402
from factroute.training.objectives import align_objective, rank_objective  # noqa: E402


def _objectives_of(cfg, entries, seed):
    """{objective name: instances} that the config declares, each on its own,
    plus the exposure summary."""
    if cfg.get("streams") is not None:
        instances, summary = ST.compose_streams(entries, dict(cfg["streams"]), seed)
        objs = {}
        for inst in instances:
            objs.setdefault(inst.get("kind") or inst["task"], []).append(inst)
        for stream, on in cfg["streams"].items():           # a declared stream with no
            task = {"report": "report_sft", "fact_qa": "fact_prediction", "verify": "verification",
                    ST.RANK: ST.RANK, ST.ALIGN: ST.ALIGN}
            if on and stream in task:                       # instance is reported NOT_RUN
                objs.setdefault(task[stream], [])
        return objs, summary
    if cfg.get("tasks") is not None:
        reports = build_instances(entries, "report_sft")
        if [str(t).lower() for t in cfg["tasks"]] == ["report", "verify"]:       # B4
            from factroute.data.verification import label_verification_instances
            return {"report_sft": reports, "verification": label_verification_instances(entries)}, None
        qa = FQ.build_fact_qa_instances(entries)
        fcfg = dict(cfg.get("fact_qa") or {})
        _, summary = FQ.interleave(reports, qa, per_report=fcfg.get("per_report", 1.0),
                                   max_per_study=fcfg.get("max_per_study", 2), seed=seed)
        return {"report_sft": reports, "fact_prediction": qa}, summary
    task = cfg.get("task", "report_sft")
    return {task: build_instances(entries, task)}, None


def _kind(name):
    if "lora_A" in name:
        return "lora_A"
    if "lora_B" in name:
        return "lora_B"
    return "other"                                   # e.g. modules_to_save under setting B


def _grad_summary(backbone):
    groups = backbone.gradient_norm_by_module()
    by_kind = {"lora_A": [0, 0], "lora_B": [0, 0], "other": [0, 0]}
    frozen_with_grad = 0
    for n, p in backbone.model.named_parameters():
        if not p.requires_grad:
            frozen_with_grad += int(p.grad is not None)
            continue
        k = _kind(n)
        by_kind[k][1] += 1
        by_kind[k][0] += int(p.grad is not None and bool(p.grad.float().abs().sum() > 0))
    return {"grad_norm_by_module": {k: round(v, 6) for k, v in groups.items()},
            "trainable_tensors_with_nonzero_grad": {k: f"{a}/{b}" for k, (a, b) in by_kind.items()},
            "frozen_tensors_with_grad": int(frozen_with_grad)}


def _passes(res):
    """lora_B (and modules_to_save) must carry a gradient; lora_A is expected to
    carry none before the first optimizer step (B = 0 at initialisation)."""
    nz = res["trainable_tensors_with_nonzero_grad"]
    ok = True
    for kind in ("lora_B", "other"):
        a, b = (int(x) for x in nz[kind].split("/"))
        ok = ok and (b == 0 or a == b)
    return ok and res["frozen_tensors_with_grad"] == 0


def check_objective(backbone, collator, ds, idx, optimizer, steps, objective=None):
    """One isolated backward (+ optional optimizer steps) of one batch."""
    batch = {k: (v.to(backbone.device_name) if torch.is_tensor(v) else v)
             for k, v in collator([ds[i] for i in idx]).items()}

    def compute():
        if batch.get("kind") is not None:                   # a stream with its own objective
            if objective is None:
                raise ValueError(f"no objective given for a {batch['kind']} batch")
            return objective(batch)[0]
        return backbone.forward_report(batch).loss

    backbone.model.train()
    optimizer.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    loss = compute()
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite loss {float(loss)}")
    loss.backward()
    res = {"loss": round(float(loss.detach()), 5), "finite": True,
           "tasks_in_batch": batch["tasks"],
           "n_supervised_tokens": (int((batch["labels"] != -100).sum()) if "labels" in batch
                                   else None),
           "peak_gpu_mb": (int(torch.cuda.max_memory_allocated() / 2 ** 20)
                           if torch.cuda.is_available() else None),
           **_grad_summary(backbone)}
    losses = []
    for _ in range(int(steps)):
        torch.nn.utils.clip_grad_norm_(backbone.trainable_parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loss = compute()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss after an optimizer step: {float(loss)}")
        loss.backward()
        losses.append(round(float(loss.detach()), 5))
    res["step_losses"] = losses
    res["grad_after_steps"] = (_grad_summary(backbone)["trainable_tensors_with_nonzero_grad"]
                               if steps else None)
    optimizer.zero_grad(set_to_none=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True,
                    help="config to check (repeatable); all must share one LoRA setting")
    ap.add_argument("--limit", type=int, default=16, help="first N train studies")
    ap.add_argument("--batch", type=int, default=1, help="instances per isolated batch")
    ap.add_argument("--steps", type=int, default=0,
                    help="optimizer steps per objective on the same batch (0 = backward only)")
    args = ap.parse_args()

    cfgs = [resolve_paths(load_config(c)) for c in args.config]
    first = cfgs[0]
    lora_cfgs = [{k: v for k, v in (c.get("lora") or {}).items() if k != "enabled"} for c in cfgs]
    if any(l != lora_cfgs[0] for l in lora_cfgs):
        raise SystemExit("all configs must share one LoRA setting (one backbone is loaded)")
    set_seed(int(first.get("seed", 2026)))
    entries = load_manifest(processed_dir(first, first["dataset"]), "train")[:args.limit]
    lora_cfg = dict(lora_cfgs[0])
    backbone = MedGemmaBackbone(model_dir=path_for(first, first["model_cfg"]["name_key"]),
                                torch_dtype=first["model_cfg"].get("torch_dtype", "bfloat16"),
                                lora=lora_cfg, gradient_checkpointing=True)
    backbone.load(weight_mode="lora")
    collator = StreamCollator(TaskCollator(backbone.processor,
                                           first["training"].get("sft_max_length", 896)))
    tcfg = dict(first["training"])
    report = {"n_studies": len(entries), "batch": args.batch, "steps": args.steps,
              "lora_setting": lora_cfg.get("setting", "A"), "configs": [], "objectives": {},
              "started": time.strftime("%F %T"),
              **run_identity(args.config[0], first, first["repo_root"])}
    for cfg in cfgs:
        objs, sampling = _objectives_of(cfg, entries, seed=int(cfg.get("seed", 2026)))
        report["configs"].append({"method": cfg.get("method"), "dataset": cfg["dataset"],
                                  "exposure": sampling})
        margin = float(((cfg.get("streams") or {}).get("rank_cf") or {}).get("margin", 1.0))
        for name, insts in objs.items():
            key = f"{cfg.get('method')}:{name}"
            if not insts:
                report["objectives"][key] = {"status": "NOT_RUN: no eligible instance in the "
                                                 f"first {len(entries)} studies"}
                continue
            for inst in insts:                      # report text or answer word = the target
                inst["target_text"] = inst.get("reference") or inst.get("target")
            ds = StreamDataset(insts)
            optimizer = build_optimizer(backbone.model, tcfg)
            if name == ST.RANK:
                objective = lambda b: rank_objective(backbone, b, margin)  # noqa: E731
            elif name == ST.ALIGN:
                objective = lambda b: align_objective(backbone, b)         # noqa: E731
            else:
                objective = None
            t0 = time.time()
            res = check_objective(backbone, collator, ds,
                                  list(range(min(args.batch, len(ds)))), optimizer, args.steps,
                                  objective)
            res.update({"status": "OK", "n_instances_available": len(ds),
                        "seconds": round(time.time() - t0, 1)})
            report["objectives"][key] = res
            print(f"[objectives] {key} loss {res['loss']} peak {res['peak_gpu_mb']} MB | trainable "
                  f"with non-zero grad {res['trainable_tensors_with_nonzero_grad']} | by module "
                  f"{res['grad_norm_by_module']} | frozen with grad "
                  f"{res['frozen_tensors_with_grad']} | passes {_passes(res)}")
    report["finished"] = time.strftime("%F %T")
    out = os.path.join(output_dir(first, "metrics"),
                       f"objective_checks_{time.strftime('%Y%m%d-%H%M%S')}.json")
    write_json(out, report)
    print(f"[objectives] -> {out}")
    bad = [k for k, v in report["objectives"].items()
           if v.get("status") == "OK" and not _passes(v)]
    if bad:
        print(f"[objectives] FAILED for {bad}: no gradient on the output-side LoRA tensors, "
              "or a gradient on a frozen parameter")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
