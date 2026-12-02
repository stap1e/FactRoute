"""Layer-wise feature extraction for probes (task C) — model-free helpers plus a
thin extractor over MedGemmaBackbone.

Stages measured for one study (all frozen, all without any reference text):
  vision                     vision-encoder output, mean over patches
  projected                  projector output, mean over tokens
  lm_imageTokens@<f>         language-model hidden states of the IMAGE tokens at
                             fraction f of the depth (question-independent prompt)
  lm_questionTokens@<f>|<k>  hidden states of the QUESTION tokens of observation k
                             at fraction f
  factqa|<k>                 direct fact-answer probabilities (sequence scoring)
  report_fact_<k>            polarity the rule parser reads in a generated report
                             (only when reports are generated)

Pooling: 'mean' is the primary instrument; 'max' is the one controlled
parameter-free alternative for pooling sensitivity. No high-capacity probe is
the primary result (the probes themselves live in models.visual_probe /
models.probing).

Cache keys: feature caches must be keyed by dataset, model checkpoint, layer
specification, pooling, preprocessing configuration AND the extraction scope
(`cache_key`).
"""
import hashlib
import json
import math
import os

import numpy as np
import torch

DEPTH_FRACTIONS = (0.25, 0.5, 0.75, 1.0)
POOLINGS = ("mean", "max")
STAGES = ("vision", "projected", "lm_imageTokens", "lm_questionTokens", "factqa", "report_fact")


def layer_index(n_layers, fraction):
    """Index into the model's hidden-state tuple at `fraction` of the depth
    (round half up). Index 0 is the embedding output and is never selected."""
    fraction = float(fraction)
    if not 0.0 < fraction <= 1.0 or n_layers < 1:
        raise ValueError(f"need 0 < fraction <= 1 and n_layers >= 1 (got {fraction}, {n_layers})")
    return max(1, min(int(n_layers), int(math.floor(fraction * n_layers + 0.5))))


def pool_hidden(hidden, mask, how="mean"):
    """(T, D) hidden states, (T,) bool mask -> (D,) float32 numpy vector."""
    if how not in POOLINGS:
        raise ValueError(f"unknown pooling {how!r}; choose from {POOLINGS}")
    sel = hidden[torch.as_tensor(mask, dtype=torch.bool)]
    if sel.shape[0] == 0:
        raise ValueError("no position to pool")
    return (sel.mean(0) if how == "mean" else sel.max(0).values).numpy().astype(np.float32)


def question_mask(extraction):
    """(T,) bool over the question tokens of an `extract_hidden_states` result."""
    start, end = extraction["question_span"]
    mask = torch.zeros(extraction["layers"][next(iter(extraction["layers"]))].shape[0],
                       dtype=torch.bool)
    mask[start:end] = True
    return mask


def preprocessing_config(processor):
    """The image preprocessing the features went through (cache key component)."""
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return {}
    size = getattr(ip, "size", None)
    if isinstance(size, dict):
        size = {k: int(v) for k, v in size.items() if isinstance(v, (int, float))}
    out = {"size": size, "resample": str(getattr(ip, "resample", None)),
           "do_pan_and_scan": bool(getattr(ip, "do_pan_and_scan", False)),
           "do_convert_rgb": bool(getattr(ip, "do_convert_rgb", True)),
           "rescale_factor": getattr(ip, "rescale_factor", None)}
    mean, std = getattr(ip, "image_mean", None), getattr(ip, "image_std", None)
    if mean is not None:
        out["image_mean"] = [float(x) for x in mean]
    if std is not None:
        out["image_std"] = [float(x) for x in std]
    return out


def checkpoint_identity(model_dir, adapter_path=None):
    """What weights produced the features: base config hash + adapter hash."""
    h = hashlib.sha1()
    with open(os.path.join(model_dir, "config.json"), "rb") as f:
        h.update(f.read())
    ident = {"base_model_config_sha1": h.hexdigest()[:16]}
    if adapter_path:
        weights = os.path.join(adapter_path, "adapter_model.safetensors")
        hw = hashlib.sha1()
        with open(weights, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                hw.update(chunk)
        ident.update({"adapter_name": os.path.basename(os.path.normpath(adapter_path)),
                      "adapter_sha1": hw.hexdigest()[:16]})
    return ident


def cache_key(dataset, checkpoint, fractions, pooling, prep, observations, scope=None):
    """Key of a feature cache: dataset, checkpoint, layer spec, pooling,
    preprocessing — and the extraction SCOPE (which optional features were
    extracted, how many studies per split): two caches with different contents
    must never share a file (a 40-study extraction overwrote a 2-study one
    before `scope` was part of the key)."""
    spec = {"dataset": dataset, "checkpoint": checkpoint,
            "layers": {"vision": "pooled patches", "projected": "pooled tokens",
                       "lm_fractions": [float(f) for f in fractions]},
            "pooling": pooling, "preprocessing": prep, "observations": list(observations),
            "scope": dict(scope or {})}
    digest = hashlib.sha1(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return {**spec, "sha1": digest}


def cache_filename(dataset, key_sha):
    return f"features_{dataset}_layers_{key_sha}.npz"


class StudyFeatureExtractor:
    """Frozen features of one study at every stage (see the module docstring)."""

    def __init__(self, backbone, fractions=DEPTH_FRACTIONS, pooling="mean"):
        if pooling not in POOLINGS:
            raise ValueError(f"unknown pooling {pooling!r}; choose from {POOLINGS}")
        self.backbone = backbone
        self.fractions = tuple(float(f) for f in fractions)
        self.pooling = pooling

    def study_features(self, images, questions=None):
        """images: list[PIL]; questions: {observation: question text} or None.
        -> {feature key: 1-D numpy array}."""
        if not images:
            raise ValueError("probe features need at least one image")
        bb = self.backbone
        pv = []
        for img in images:
            enc = bb.processor(text=["<start_of_image>"], images=[img], add_special_tokens=False,
                               return_tensors="pt")
            pv.append(enc.pixel_values if hasattr(enc, "pixel_values") else enc["pixel_values"])
        v, p = [], []
        for x in pv:                                   # study level: mean over the study's images
            vi, pi = bb.extract_vision_and_projected(x.to(bb.device_name))
            v.append(vi[0].float().cpu().numpy())
            p.append(pi[0].float().cpu().numpy())
        feats = {"vision": np.mean(v, axis=0).astype(np.float32),
                 "projected": np.mean(p, axis=0).astype(np.float32)}
        img = bb.extract_hidden_states(images, None, self.fractions)
        self.n_layers = int(img["n_layers"])          # depth mapping: fraction -> layer index
        for f in self.fractions:
            feats[f"lm_imageTokens@{f}"] = pool_hidden(img["layers"][f], img["image_mask"],
                                                       self.pooling)
        for obs, q in (questions or {}).items():
            qs = bb.extract_hidden_states(images, q, self.fractions)
            mask = question_mask(qs)
            for f in self.fractions:
                feats[f"lm_questionTokens@{f}|{obs}"] = pool_hidden(qs["layers"][f], mask,
                                                                   self.pooling)
            r = bb.score_candidates(q, images)
            feats[f"factqa|{obs}"] = np.array(r["probabilities"], dtype=np.float32)
        return feats

    def spec(self):
        spec = {"fractions": list(self.fractions), "pooling": self.pooling}
        if getattr(self, "n_layers", None):
            spec["n_text_layers"] = self.n_layers
            spec["layer_indices"] = {f: layer_index(self.n_layers, f) for f in self.fractions}
        return spec


__all__ = ["DEPTH_FRACTIONS", "POOLINGS", "STAGES", "layer_index", "pool_hidden", "question_mask",
           "preprocessing_config", "checkpoint_identity", "cache_key", "cache_filename",
           "StudyFeatureExtractor"]
