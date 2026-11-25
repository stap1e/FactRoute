#!/usr/bin/env python3
"""Phase-0 environment audit -> <outputs_root>/logs/environment.json.

Checks: python/torch/transformers/peft versions, GPU inventory, MedGemma
weights, both datasets, CheXbert checkpoint, NLG metric toolchain (java for
the PTB tokenizer / METEOR, perl for ROUGE), and that the output disk has room.
Exits non-zero only on MISSING required assets (weights/datasets), never on
version notes or warnings.
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) or ".")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _gpu_pin import pin_gpu_from_argv  # noqa: E402

pin_gpu_from_argv()

import torch  # noqa: E402

from factroute.utils.config import (load_config, resolve_paths, path_for,  # noqa: E402
                                    output_dir, output_root, processed_dir, disk_free_gb)

MIN_OUTPUT_FREE_GB = 50


def _has_tool(name):
    try:
        subprocess.run([name, "-version"], capture_output=True, timeout=20)
        return True
    except Exception:                                   # noqa: BLE001
        return False


def main():
    import transformers
    import peft
    cfg = resolve_paths(load_config("configs/base.yaml"))
    paths = cfg["resolved_paths"]

    report = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "gpus": [],
        "assets": {},
        "missing": [],
        "warnings": [],
    }
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            report["gpus"].append({"index": i, "name": p.name,
                                   "total_mb": p.total_memory // (2 ** 20)})
    checks = {
        "medgemma_weights": (paths["medgemma_dir"],
                             lambda d: os.path.exists(os.path.join(d, "config.json"))),
        "mimic_annotation": (os.path.join(paths["mimic_root"], "annotation.json"),
                             os.path.exists),
        "mimic_images": (os.path.join(paths["mimic_root"], "mimic_cxr_jpg"),
                         os.path.isdir),
        "iu_annotation": (os.path.join(paths["iu_root"], "annotation.json"),
                          os.path.exists),
        "iu_images": (os.path.join(paths["iu_root"], "images"), os.path.isdir),
        "chexbert_ckpt": (os.path.join(paths["ckpt_zoo_dir"],
                                       "stanford/chexbert/chexbert.pth"),
                          os.path.exists),
        "bert_base_uncased": (os.path.join(paths["ckpt_zoo_dir"], "bert-base-uncased"),
                              os.path.isdir),
    }
    for name, (path, ok) in checks.items():
        passed = bool(ok(path)) if callable(ok) else False
        report["assets"][name] = {"path": path, "ok": passed}
        if not passed:
            report["missing"].append(name)
    for ds in ("mimic_cxr", "iu_xray"):
        p = os.path.join(processed_dir(cfg, ds), "split_audit.json")
        if not os.path.exists(p):
            report["warnings"].append(f"{ds}: no manifests yet (run scripts/prepare_*.py)")
    report["nlg_metric_tools"] = {"java": _has_tool("java"), "perl": _has_tool("perl")}
    if not all(report["nlg_metric_tools"].values()):
        report["warnings"].append(
            "java/perl missing: PTB tokenisation / METEOR / ROUGE will be unavailable")
    try:
        import pycocoevalcap  # noqa: F401
        report["nlg_metrics"] = "pycocoevalcap available"
    except ImportError:
        report["nlg_metrics"] = "unavailable"
        report["warnings"].append("pycocoevalcap missing: NLG metrics unavailable")
    try:
        import radgraph  # noqa: F401
        report["radgraph"] = "available (integration NOT_RUN -> mark RadGraph F1 unavailable)"
    except ImportError:
        report["radgraph"] = "unavailable (RadGraph F1 -> mark unavailable)"

    out_root = output_root(cfg)
    free = disk_free_gb(out_root)
    same_disk = os.stat(out_root).st_dev == os.stat(cfg["repo_root"]).st_dev
    report["outputs"] = {"root": out_root, "free_gb": round(free, 1),
                         "on_same_filesystem_as_repo": bool(same_disk),
                         "figures_root": path_for(cfg, "figures_root"),
                         "processed_root": path_for(cfg, "processed_root")}
    if free < MIN_OUTPUT_FREE_GB:
        report["warnings"].append(f"outputs root has only {free:.1f} GiB free")
    if same_disk:
        report["warnings"].append("outputs_root shares the repository's filesystem: weights, "
                                  "checkpoints and caches will fill the system disk")
    out_path = os.path.join(output_dir(cfg, "logs"), "environment.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    print(f"[check_env] -> {out_path}")
    if report["warnings"]:
        print("[check_env] warnings:", *report["warnings"], sep="\n  - ")
    return 1 if report["missing"] else 0


if __name__ == "__main__":
    sys.exit(main())
