#!/usr/bin/env python3
"""Phase-0 environment audit -> outputs/logs/environment.json.

Checks: python/torch/transformers/peft versions, GPU inventory, MedGemma
weights, both datasets, CheXbert checkpoint, pycocoevalcap availability.
Exits non-zero only on MISSING required assets (weights/datasets), never on
version notes.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _gpu_pin import pin_gpu_from_argv  # noqa: E402

pin_gpu_from_argv()

import torch  # noqa: E402
import yaml  # noqa: E402

from factroute.utils.config import load_config, resolve_paths  # noqa: E402

OUT = "outputs/logs/environment.json"


def main():
    import transformers, peft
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
    try:
        import pycocoevalcap  # noqa: F401
        report["nlg_metrics"] = "pycocoevalcap available"
    except ImportError:
        report["nlg_metrics"] = "unavailable"
    try:
        import radgraph  # noqa: F401
        report["radgraph"] = "available"
    except ImportError:
        report["radgraph"] = "unavailable (RadGraph F1 -> mark unavailable)"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    return 1 if report["missing"] else 0


if __name__ == "__main__":
    sys.exit(main())
