"""The machine-local paths file must never be committed, and the tracked
template must stay usable: it declares every key the package and the configs
ask for, so a fresh clone that copies it works without edits except the paths.
"""
import os
import re
import subprocess

import pytest

from factroute.utils.config import REPO_ROOT, load_config, resolve_paths

EXAMPLE = "configs/paths.example.yaml"
LOCAL = "configs/paths.yaml"


def _keys_in_use():
    """Path keys named by the configs (name_key / root_key) and by the package
    (literal `path_for(cfg, "key")`)."""
    keys = set()
    for sub in ("configs", "factroute", "scripts"):
        for root, _, files in os.walk(os.path.join(REPO_ROOT, sub)):
            for fn in files:
                if not fn.endswith((".yaml", ".py")) or fn == "paths.yaml":
                    continue
                text = open(os.path.join(root, fn)).read()
                keys |= set(re.findall(r"\b(?:name_key|root_key):\s*(\w+)", text))
                keys |= set(re.findall(r"""path_for\(\s*cfg,\s*["'](\w+)["']""", text))
    return keys


def test_example_declares_every_key_in_use_and_no_host_root():
    paths = load_config(EXAMPLE)["paths"]
    assert set(paths) >= _keys_in_use()
    assert all(isinstance(v, str) and v for v in paths.values())
    for k in ("medgemma_dir", "ckpt_zoo_dir", "mimic_root", "mimic_official_dir", "iu_root",
              "outputs_root", "figures_root", "processed_root"):
        assert k in paths
    assert not any(v.startswith(("/data/", "/home/")) for v in paths.values()), "host path leaked"


def test_missing_local_file_is_an_error_naming_the_template(tmp_path):
    (tmp_path / "configs").mkdir()
    with pytest.raises(FileNotFoundError, match="paths.example.yaml"):
        resolve_paths({"paths_file": LOCAL}, repo_root=str(tmp_path))
    with open(tmp_path / "configs" / "paths.example.yaml", "w") as f:      # template alone is not enough
        f.write("paths: {}\n")
    with pytest.raises(FileNotFoundError, match="paths.example.yaml"):
        resolve_paths({"paths_file": LOCAL}, repo_root=str(tmp_path))


def test_local_file_is_loaded_by_key(tmp_path):
    (tmp_path / "configs").mkdir()
    with open(tmp_path / "configs" / "paths.yaml", "w") as f:
        f.write("paths:\n  outputs_root: /tmp/x\n")
    cfg = resolve_paths({"paths_file": LOCAL}, repo_root=str(tmp_path))
    assert cfg["resolved_paths"] == {"outputs_root": "/tmp/x"} and cfg["repo_root"] == str(tmp_path)
    with open(tmp_path / "configs" / "paths.yaml", "w") as f:
        f.write("outputs_root: /tmp/x\n")                                   # no 'paths:' mapping
    with pytest.raises(ValueError, match="paths:"):
        resolve_paths({"paths_file": LOCAL}, repo_root=str(tmp_path))


def _git(*args):
    return subprocess.run(["git", "-C", REPO_ROOT, *args], capture_output=True, text=True)


@pytest.mark.skipif(not os.path.isdir(os.path.join(REPO_ROOT, ".git")), reason="no git checkout")
def test_local_paths_file_is_untracked_and_ignored():
    assert _git("ls-files", "--", LOCAL).stdout.strip() == "", "configs/paths.yaml is tracked"
    assert _git("check-ignore", "-q", LOCAL).returncode == 0, "configs/paths.yaml is not ignored"
    assert _git("ls-files", "--", EXAMPLE).stdout.strip() == EXAMPLE or os.path.exists(
        os.path.join(REPO_ROOT, EXAMPLE))                                   # new + untracked is fine
