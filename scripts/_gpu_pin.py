#!/usr/bin/env python3
"""Shared script preamble: pin ONE GPU before torch gets imported.

`-g N` (or `--gpu N` / `--gpu=N`) sets CUDA_VISIBLE_DEVICES so the card becomes
cuda:0, and is mutually exclusive with --device cuda:N. Never touch cards
owned by other processes: check
`nvidia-smi --query-gpu=index,memory.used --format=csv,noheader` first.

v1 only matched the short form `-g`: `--gpu 3` was accepted by argparse and
silently ignored, leaving the default card visible.
"""
import os
import sys


def pin_gpu_from_argv():
    short = long = None
    for i, a in enumerate(sys.argv):
        if a == "-g" and i + 1 < len(sys.argv):
            short = sys.argv[i + 1]
        elif a.startswith("--gpu"):
            long = a.split("=", 1)[1] if "=" in a else (sys.argv[i + 1] if i + 1 < len(sys.argv) else None)
        elif a.startswith("--device"):
            if "cuda:" in a:
                raise SystemExit("-g/--gpu and --device cuda:N are mutually exclusive")
    if short is not None and long is not None and short != long:
        raise SystemExit(f"-g {short} and --gpu {long} disagree")
    gpu = short if short is not None else long
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return gpu
