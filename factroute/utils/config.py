"""Config loading: YAML files with `inherit_base` chaining + paths.yaml lookup.

Contract: configs are plain dicts; machine-specific absolute paths come only
from the machine-local, gitignored configs/paths.yaml (tracked template:
configs/paths.example.yaml) and are reached through path KEYS (e.g.
"medgemma_dir", "outputs_root"), never inline strings. `load_config(path)`
resolves the `inherit_base` chain (child overrides parent), and
`resolve_paths(cfg)` injects a "resolved" dict. Scripts never build
`outputs/...` or `data/processed/...` strings themselves: they call
output_dir / figures_dir / processed_dir, so moving the output disk is a
one-line change in paths.yaml.
"""
import copy
import os
import shutil

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_config(path):
    """Load a config file, following its `inherit_base` chain (child wins)."""
    if not os.path.isabs(path):
        path = os.path.join(REPO_ROOT, path)
    cfg = _load_yaml(path)
    base = cfg.pop("inherit_base", None)
    if base:
        parent = load_config(base)
        parent = _merge(parent, cfg)
        return parent
    return cfg


def _merge(base, child):
    out = copy.deepcopy(base)
    for k, v in child.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve_paths(cfg, repo_root=None):
    """Inject cfg["resolved_paths"] from the machine-local paths file by key.

    The file (`paths_file`, default configs/paths.yaml) is NOT tracked: it is
    the only place host paths may live. A fresh clone copies the tracked
    template configs/paths.example.yaml to it and fills in the host paths; a
    missing file is an error that names the template, never a silent fallback.
    """
    root = repo_root or REPO_ROOT
    paths_file = cfg.get("paths_file", "configs/paths.yaml")
    path = os.path.join(root, paths_file)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{paths_file} not found under {root}: it is the machine-local, gitignored paths "
            "file. Copy configs/paths.example.yaml to configs/paths.yaml and set the host paths.")
    loaded = _load_yaml(path)
    if not isinstance(loaded.get("paths"), dict):
        raise ValueError(f"{paths_file} must hold a 'paths:' mapping of key -> path")
    cfg["resolved_paths"] = dict(loaded["paths"])
    cfg["repo_root"] = root
    return cfg


def path_for(cfg, key, default=None):
    """Absolute host path for a key declared in configs/paths.yaml.

    Relative values resolve against the repository root, absolute values are
    used as-is. `default` applies when the key is absent from paths.yaml
    (keeps the repo usable on a host whose paths.yaml predates a key)."""
    if "resolved_paths" not in cfg:
        resolve_paths(cfg)
    value = cfg["resolved_paths"].get(key, default)
    if value is None:
        raise KeyError(f"path key '{key}' missing from configs/paths.yaml")
    if not os.path.isabs(value):
        value = os.path.join(cfg.get("repo_root", REPO_ROOT), value)
    return value


def output_root(cfg):
    """Where this repo writes its run directories (paths.yaml: outputs_root).

    On this host it is on the large /data disk: / is nearly full, so weights,
    checkpoints, caches and metrics must never land under the repo by default.
    """
    return path_for(cfg, "outputs_root", default="outputs")


def output_dir(cfg, *parts):
    """outputs_root + subpaths, created on demand."""
    out = os.path.join(output_root(cfg), *parts)
    os.makedirs(out, exist_ok=True)
    return out


def figures_dir(cfg, *parts):
    """Experiment figures root (paths.yaml: figures_root), created on demand."""
    out = os.path.join(path_for(cfg, "figures_root",
                                default=os.path.join(output_root(cfg), "figures")), *parts)
    os.makedirs(out, exist_ok=True)
    return out


def processed_dir(cfg, dataset=None):
    """Derived manifests (paths.yaml: processed_root) [+ <dataset>]."""
    root = path_for(cfg, "processed_root", default="data/processed")
    out = os.path.join(root, dataset) if dataset else root
    os.makedirs(out, exist_ok=True)
    return out


def disk_free_gb(path):
    """Free space (GiB) on the filesystem holding `path` (created if needed)."""
    parent = os.path.abspath(path)
    while not os.path.exists(parent):
        parent = os.path.dirname(parent)
    return shutil.disk_usage(parent).free / 2 ** 30
