"""Auditable cache for inference results (Phase 3A).

A cache entry is addressed by the SHA-256 of a COMPLETE key: what was
evaluated (sheet hash, study filter), which model state produced it (base
config hash, adapter hash), the image preprocessing, the scoring / decoding
parameters and the library versions. An entry is stored as JSONL records plus
a `.key.json` sidecar; reading verifies the stored key against the requested
one field by field and never returns an entry whose metadata differs. Run
directories written in other formats (the Phase-2 smoke runs) are not read by
this module at all.
"""
import datetime
import hashlib
import json
import os

SCHEMA = "factroute-result-cache-v1"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def digest(key):
    """SHA-256 of the complete key (schema version included)."""
    return hashlib.sha256((SCHEMA + "\n" + canonical(key)).encode()).hexdigest()


def paths(root, key):
    d = digest(key)
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, d + ".jsonl"), os.path.join(root, d + ".key.json")


def write(root, key, records, note=None):
    """Store `records` (list of dicts) under `key`; returns (record path, digest)."""
    rec_path, key_path = paths(root, key)
    tmp = rec_path + ".tmp"
    with open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(r, default=str) + "\n")
    os.replace(tmp, rec_path)
    meta = {"schema": SCHEMA, "digest": digest(key), "key": key, "n_records": len(records),
            "created": datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"), "note": note}
    with open(key_path, "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True, default=str)
    return rec_path, meta["digest"]


def read(root, key):
    """The cached records for EXACTLY `key`, or None when absent.

    Raises when an entry exists but its sidecar disagrees with the requested
    key (a corrupted or hand-edited entry is never used).
    """
    rec_path, key_path = paths(root, key)
    if not (os.path.exists(rec_path) and os.path.exists(key_path)):
        return None
    meta = json.load(open(key_path))
    stored = {k: v for k, v in meta.items() if k in ("schema", "digest", "key")}
    want = {"schema": SCHEMA, "digest": digest(key), "key": json.loads(canonical(key))}
    if stored != want:
        raise RuntimeError(f"cache entry {meta.get('digest')} does not match the requested key: "
                           f"{rec_path}")
    with open(rec_path) as f:
        records = [json.loads(line) for line in f if line.strip()]
    if len(records) != meta.get("n_records"):
        raise RuntimeError(f"cache entry {rec_path}: {len(records)} records, sidecar says "
                           f"{meta.get('n_records')}")
    return records


def describe(key):
    """The key without bulky sub-dicts, for logs."""
    return {k: (v if not isinstance(v, dict) or len(canonical(v)) < 200 else "<dict>")
            for k, v in key.items()}


__all__ = ["SCHEMA", "canonical", "digest", "paths", "write", "read", "describe"]
