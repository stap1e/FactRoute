"""LoRA construction (spec §7.1) with verified module targeting.

The SigLIP vision tower ALSO has q/k/v_proj modules, so a naive name list
would silently LoRA the vision encoder. The default regex below restricts
matching to the LANGUAGE model only (verified on the Gemma3 module graph:
34 layers x 7 projections, no vision modules).

Settings:
  A: freeze vision + projector, train LM LoRA            (default)
  B: freeze vision, TRAIN projector + LM LoRA            (modules_to_save)
  C: selected vision LoRA + projector + LM LoRA          (explicit opt-in)

NOTE (review CR-07): with setting A no parameter upstream of the projected
image features is trainable, so a loss on those features (fact / alignment
heads) cannot change the report model.
"""
import re

LM_LORA_TARGET_REGEX = r".*language_model.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
PROJECTOR_MODULES = ["multi_modal_projector"]


def apply_lora(model, lora_cfg):
    """Wrap a Gemma3ForConditionalGeneration with PEFT LoRA.

    Config keys (YAML names; peft names accepted as aliases): rank | r,
    alpha | lora_alpha, dropout | lora_dropout, setting (A/B/C), target_modules
    ("auto_discover" = the LM-only regex, or an explicit regex / list),
    vision_target_modules (setting C only). v1 ignored `rank` (it read `r`) and
    every explicit `target_modules`, so changing them in YAML had no effect
    (review MJ-11).
    """
    from peft import LoraConfig, get_peft_model
    from peft.tuners.tuners_utils import BaseTunerLayer

    def pick(*names, default=None):
        for name in names:
            if lora_cfg.get(name) is not None:
                return lora_cfg[name]
        return default

    setting = lora_cfg.get("setting", "A")
    if setting not in ("A", "B", "C"):
        raise ValueError(f"unknown LoRA setting {setting!r} (A | B | C)")
    target = pick("target_modules")
    if setting == "C":
        vision = lora_cfg.get("vision_target_modules")
        if not vision:
            raise ValueError("LoRA setting C trains vision modules: pass "
                             "vision_target_modules explicitly (opt-in)")
        target = f"({LM_LORA_TARGET_REGEX})|({vision})"
    elif target in (None, "auto_discover"):
        target = LM_LORA_TARGET_REGEX
    peft_cfg = LoraConfig(
        r=int(pick("rank", "r", default=16)),
        lora_alpha=int(pick("alpha", "lora_alpha", default=32)),
        lora_dropout=float(pick("dropout", "lora_dropout", default=0.05)),
        target_modules=target,
        modules_to_save=PROJECTOR_MODULES if setting in ("B", "C") else None,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, peft_cfg)
    n_targets = sum(isinstance(m, BaseTunerLayer) for m in peft_model.modules())
    if n_targets == 0:
        raise RuntimeError(f"LoRA target_modules {target!r} matched no module")
    return peft_model


def assert_vision_frozen(model, tol=0):
    """Raise if any vision-tower / projector parameter is trainable (Setting A)."""
    bad = [n for n, p in model.named_parameters()
           if p.requires_grad and re.search(r"vision_tower|vision_model", n)]
    if len(bad) > tol:
        raise AssertionError(f"vision tower unexpectedly trainable: {bad[:5]} ...")
    return bad
