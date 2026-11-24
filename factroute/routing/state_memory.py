"""Routing state memory (spec §14.5): offline refresh cache with checkpoint
provenance and a no-future-information assertion."""
import json
import os
import time


class StateMemory:
    def __init__(self, path):
        self.path = path
        self.records = []
        if os.path.exists(path):
            with open(path) as f:
                self.records = json.load(f)

    def append(self, checkpoint, step, states):
        self.records.append({"checkpoint": checkpoint, "step": step,
                             "written_at": time.strftime("%F %T"),
                             "states": states})

    def save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.records, f, indent=1)

    def latest(self):
        return self.records[-1] if self.records else None

    def assert_no_future_info(self, current_step):
        for r in self.records:
            if r["step"] > current_step:
                raise AssertionError(
                    f"routing cache holds step {r['step']} > current {current_step}: "
                    "future information must never drive past routing decisions")
        return True
