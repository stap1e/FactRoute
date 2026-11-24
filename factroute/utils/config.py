"""Config loading: YAML files with `inherit_base` chaining + paths.yaml lookup.

Contract: configs are plain dicts; machine-specific absolute paths come only
from configs/paths.yaml and are reached through path KEYS (e.g. "medgemma_dir"),
never inline strings. `load_config(path)` resolves the `inherit_base` chain
(child overrides parent), and `resolve_paths(cfg)` injects a "resolved" dict.
"""
import copy
import os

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
    """Inject cfg["resolved_paths"] from configs/paths.yaml by key."""
    root = repo_root or REPO_ROOT
    paths_file = cfg.get("paths_file", "configs/paths.yaml")
    paths = _load_yaml(os.path.join(root, paths_file))["paths"]
    cfg["resolved_paths"] = dict(paths)
    cfg["repo_root"] = root
    return cfg


def path_for(cfg, key):
    """Absolute host path for a key declared in configs/paths.yaml."""
    if "resolved_paths" not in cfg:
        resolve_paths(cfg)
    if key not in cfg["resolved_paths"]:
        raise KeyError(f"path key '{key}' missing from configs/paths.yaml")
    return cfg["resolved_paths"][key]


def output_dir(cfg, *parts):
    """outputs_root from paths.yaml + subpaths, created on demand."""
    root = path_for(cfg, "outputs_root")
    if not os.path.isabs(root):
        root = os.path.join(cfg.get("repo_root", REPO_ROOT), root)
    out = os.path.join(root, *parts)
    os.makedirs(out, exist_ok=True)
    return out
