"""Run provenance for run_meta.json (spec §17): what exactly produced a run.

v1 wrote config name / dataset / seed / parameter counts only: no git commit,
no config hash, no base-model revision, no library versions (review, Minor
15), so two "B1 seed 2026" runs could not be told apart.
"""
import hashlib
import json
import os
import platform
import subprocess


def _sha1_file(path, limit=None):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read() if limit is None else f.read(limit))
    return h.hexdigest()[:16]


def config_hash(cfg):
    """Hash of the resolved config WITHOUT machine-specific resolved paths."""
    import yaml
    slim = {k: v for k, v in cfg.items() if k not in ("resolved_paths", "repo_root")}
    return hashlib.sha1(yaml.safe_dump(slim, sort_keys=True).encode()).hexdigest()[:16]


def git_commit(repo_root):
    try:
        out = subprocess.run(["git", "-C", repo_root, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", repo_root, "status", "--porcelain"],
                               capture_output=True, text=True, timeout=10)
        commit = out.stdout.strip() or None
        if commit and dirty.stdout.strip():
            commit += "-dirty"
        return commit
    except Exception:                                   # noqa: BLE001 — provenance is best-effort
        return None


def run_identity(config_file, cfg, repo_root):
    """Provenance block recorded in every run_meta.json."""
    import numpy as np
    import torch
    import transformers
    import peft
    import factroute

    model_dir = cfg.get("resolved_paths", {}).get("medgemma_dir")
    cfg_path = os.path.join(repo_root, config_file) if not os.path.isabs(config_file) else config_file
    return {
        "git_commit": git_commit(repo_root),
        "factroute_version": factroute.__version__,
        "config_file": config_file,
        "config_sha1": _sha1_file(cfg_path) if os.path.exists(cfg_path) else None,
        "resolved_config_hash": config_hash(cfg),
        "base_model_config_sha1": (_sha1_file(os.path.join(model_dir, "config.json"))
                                   if model_dir and os.path.exists(os.path.join(model_dir, "config.json"))
                                   else None),
        "library_versions": {"python": platform.python_version(), "torch": torch.__version__,
                             "transformers": transformers.__version__, "peft": peft.__version__,
                             "numpy": np.__version__},
    }


def _json_default(o):
    if hasattr(o, "item"):                             # numpy scalars -> Python scalars
        return o.item()
    return str(o)


def write_json(path, obj):
    """Sorted, indented JSON; numpy scalars are cast, anything else is str()."""
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=_json_default)
    return path
