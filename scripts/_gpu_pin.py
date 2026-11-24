"""Shared script preamble: pin ONE GPU before torch gets imported.

AGENTS-style rule adapted from the host conventions: `-g N` sets
CUDA_VISIBLE_DEVICES (the card becomes cuda:0) and is mutually exclusive with
--device cuda:N. Never touch cards owned by other processes.
"""
import os
import sys


def pin_gpu_from_argv():
    for i, a in enumerate(sys.argv):
        if a == "-g" and i + 1 < len(sys.argv):
            os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[i + 1]
            return sys.argv[i + 1]
        if a.startswith("--device"):
            if "cuda:" in a and a.split("cuda:")[-1].isdigit():
                raise SystemExit("-g and --device cuda:N are mutually exclusive")
            if "=" in a and "cuda:" in a:
                raise SystemExit("-g and --device cuda:N are mutually exclusive")
    return None
