"""LoRA construction (spec §7.1 + Phase 3B Algorithm C) with verified module targeting.

The SigLIP vision tower ALSO has q/k/v_proj modules, so a naive name list
would silently LoRA the vision encoder. The default regex below restricts
matching to the LANGUAGE model only (verified on the Gemma3 module graph:
34 layers x 7 projections, no vision modules).

Settings (verified on MedGemma 1.5-4B-IT, transformers 5.8.0):
  A: freeze vision + projector, train LM LoRA            (default)
  B: freeze vision, TRAIN projector + LM LoRA            (modules_to_save)
  C: selected vision LoRA + projector + LM LoRA          (explicit opt-in)
     Optional Stage C pure visual mode: setting="C" with include_lm_lora=False,
     train_projector=False (trains ONLY vision LoRA, no LM/projector updates).

Verified SigLIP vision module paths (`transformers 5.8.0`):
  model.vision_tower.encoder.layers.{0..26}.self_attn.{q_proj,k_proj,v_proj,out_proj}
  model.vision_tower.encoder.layers.{0..26}.mlp.{fc1,fc2}
"""
import re

LM_LORA_TARGET_REGEX = r".*language_model.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
PROJECTOR_MODULES = ["multi_modal_projector"]

# Verified on Gemma3ForConditionalGeneration (transformers 5.8.0, 27 SigLIP layers 0..26)
VISION_TOP8_ATTN_LORA_REGEX = (
    r".*vision_tower\.encoder\.layers\.(19|20|21|22|23|24|25|26)"
    r"\.self_attn\.(q_proj|k_proj|v_proj|out_proj)"
)
VISION_ALL_ATTN_LORA_REGEX = (
    r".*vision_tower\.encoder\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|out_proj)"
)
VISION_TARGET_PRESETS = {
    "top8_attn": VISION_TOP8_ATTN_LORA_REGEX,
    "all_attn": VISION_ALL_ATTN_LORA_REGEX,
}


def resolve_vision_target_modules(spec):
    """Resolve explicit regex or verified preset name for Setting C vision LoRA."""
    if not spec:
        raise ValueError(
            "LoRA setting C trains vision modules: pass vision_target_modules explicitly "
            f"(regex or preset in {sorted(VISION_TARGET_PRESETS)})"
        )
    if isinstance(spec, str) and spec in VISION_TARGET_PRESETS:
        return VISION_TARGET_PRESETS[spec]
    return spec


def apply_lora(model, lora_cfg):
    """Wrap a Gemma3ForConditionalGeneration with PEFT LoRA.

    Config keys (YAML names; peft names accepted as aliases): rank | r,
    alpha | lora_alpha, dropout | lora_dropout, setting (A/B/C), target_modules
    ("auto_discover" = the LM-only regex, or an explicit regex / list),
    vision_target_modules (setting C only: explicit regex or preset),
    include_lm_lora (setting C optional, default True),
    train_projector (setting B/C optional, default True for B/C, False for A).
    """
    from peft import LoraConfig, get_peft_model
    from peft.tuners.tuners_utils import BaseTunerLayer

    def pick(*names, default=None):
        for name in names:
            if lora_cfg.get(name) is not None:
                return lora_cfg[name]
        return default

    setting = str(lora_cfg.get("setting", "A")).upper()
    if setting not in ("A", "B", "C"):
        raise ValueError(f"unknown LoRA setting {setting!r} (A | B | C)")

    include_lm = bool(lora_cfg.get("include_lm_lora", True))
    default_proj = setting in ("B", "C")
    train_projector = bool(lora_cfg.get("train_projector", default_proj))
    if setting == "A" and train_projector:
        raise ValueError("Setting A freezes the projector; use Setting B or C to train it")
    if setting == "B" and not train_projector:
        raise ValueError("Setting B must train the projector; use Setting A to freeze it")

    target = pick("target_modules")
    if setting == "C":
        vision_regex = resolve_vision_target_modules(lora_cfg.get("vision_target_modules"))
        if include_lm:
            lm_regex = LM_LORA_TARGET_REGEX if target in (None, "auto_discover") else target
            target = f"({lm_regex})|({vision_regex})"
        else:
            target = vision_regex
    elif target in (None, "auto_discover"):
        target = LM_LORA_TARGET_REGEX

    peft_cfg = LoraConfig(
        r=int(pick("rank", "r", default=16)),
        lora_alpha=int(pick("alpha", "lora_alpha", default=32)),
        lora_dropout=float(pick("dropout", "lora_dropout", default=0.05)),
        target_modules=target,
        modules_to_save=PROJECTOR_MODULES if train_projector else None,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, peft_cfg)
    n_targets = sum(isinstance(m, BaseTunerLayer) for m in peft_model.modules())
    if n_targets == 0:
        raise RuntimeError(f"LoRA target_modules {target!r} matched no module")

    # Verify explicit setting invariants immediately after wrapping.
    assert_adaptation_setting(
        peft_model, setting=setting, include_lm_lora=include_lm, train_projector=train_projector
    )
    return peft_model


def assert_vision_frozen(model, tol=0):
    """Raise if any vision-tower parameter is trainable (Settings A & B)."""
    bad = [n for n, p in model.named_parameters()
           if p.requires_grad and re.search(r"vision_tower|vision_model", n)]
    if len(bad) > tol:
        raise AssertionError(f"vision tower unexpectedly trainable: {bad[:5]} ...")
    return bad


def _group_of(name):
    if "vision_tower" in name or "vision_model" in name:
        return "vision_tower"
    if "projector" in name:
        return "projector"
    if "language_model" in name or ".layers." in name or "embed_tokens" in name:
        return "language_model"
    return "other"


def parameter_inventory(model, visual_head=None):
    """Exact trainable and frozen parameter inventory grouped by component."""
    groups = {}
    trainable_names = []
    n_train = n_frozen = 0

    def _collect(named_params, override_group=None):
        nonlocal n_train, n_frozen
        for name, p in named_params:
            g = override_group or _group_of(name)
            rec = groups.setdefault(g, {"trainable_params": 0, "frozen_params": 0,
                                        "trainable_tensors": 0, "frozen_tensors": 0})
            numel = int(p.numel())
            if p.requires_grad:
                rec["trainable_params"] += numel
                rec["trainable_tensors"] += 1
                trainable_names.append(f"{override_group}.{name}" if override_group else name)
                n_train += numel
            else:
                rec["frozen_params"] += numel
                rec["frozen_tensors"] += 1
                n_frozen += numel

    if model is not None:
        _collect(model.named_parameters())
    if visual_head is not None:
        _collect(visual_head.named_parameters(), override_group="visual_head")

    total = n_train + n_frozen
    return {
        "trainable_parameters": n_train,
        "frozen_parameters": n_frozen,
        "total_parameters": total,
        "trainable_ratio": round(n_train / max(total, 1), 6),
        "by_group": groups,
        "trainable_parameter_names": trainable_names,
    }


def assert_adaptation_setting(model, setting, include_lm_lora=True, train_projector=None):
    """Enforce exact parameter-trainability invariants for Settings A, B, and C.

    Prevents silent substitution of one parameter-update setting for another.
    """
    setting = str(setting).upper()
    inv = parameter_inventory(model)
    g = inv["by_group"]
    vis_tr = g.get("vision_tower", {}).get("trainable_params", 0)
    proj_tr = g.get("projector", {}).get("trainable_params", 0)
    lm_tr = g.get("language_model", {}).get("trainable_params", 0)

    if train_projector is None:
        train_projector = setting in ("B", "C")

    if setting == "A":
        if vis_tr != 0:
            raise AssertionError(f"Setting A must freeze vision_tower, found {vis_tr} trainable params")
        if proj_tr != 0:
            raise AssertionError(f"Setting A must freeze projector, found {proj_tr} trainable params")
        if lm_tr == 0:
            raise AssertionError("Setting A must have trainable language_model LoRA params")
    elif setting == "B":
        if vis_tr != 0:
            raise AssertionError(f"Setting B must freeze vision_tower, found {vis_tr} trainable params")
        if proj_tr == 0:
            raise AssertionError("Setting B must train projector, found 0 trainable projector params")
        if lm_tr == 0:
            raise AssertionError("Setting B must have trainable language_model LoRA params")
    elif setting == "C":
        if vis_tr == 0:
            raise AssertionError(
                "Setting C must have trainable vision_tower LoRA params; "
                "check vision_target_modules regex against actual model modules"
            )
        if train_projector and proj_tr == 0:
            raise AssertionError("Setting C (train_projector=True) found 0 trainable projector params")
        if not train_projector and proj_tr != 0:
            raise AssertionError(
                f"Setting C (train_projector=False) found {proj_tr} trainable projector params"
            )
        if include_lm_lora and lm_tr == 0:
            raise AssertionError("Setting C (include_lm_lora=True) found 0 trainable LM params")
        if not include_lm_lora and lm_tr != 0:
            raise AssertionError(
                f"Setting C (include_lm_lora=False) found {lm_tr} trainable LM params"
            )
    else:
        raise ValueError(f"unknown setting {setting!r}")
    return inv


__all__ = [
    "LM_LORA_TARGET_REGEX",
    "PROJECTOR_MODULES",
    "VISION_TOP8_ATTN_LORA_REGEX",
    "VISION_ALL_ATTN_LORA_REGEX",
    "VISION_TARGET_PRESETS",
    "resolve_vision_target_modules",
    "apply_lora",
    "assert_vision_frozen",
    "parameter_inventory",
    "assert_adaptation_setting",
]
