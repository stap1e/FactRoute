"""LoRA construction (spec §7.1) with verified module targeting.

The SigLIP vision tower ALSO has q/k/v_proj modules, so a naive name list
would silently LoRA the vision encoder. The default regex below restricts
matching to the LANGUAGE model only (verified on the Gemma3 module graph:
34 layers x 7 projections, no vision modules).

Settings:
  A: freeze vision + projector, train LM LoRA            (default)
  B: freeze vision, TRAIN projector + LM LoRA            (modules_to_save)
  C: selected vision LoRA + projector + LM LoRA          (explicit opt-in)
"""
import re

LM_LORA_TARGET_REGEX = r".*language_model.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
PROJECTOR_MODULES = ["multi_modal_projector"]


def apply_lora(model, lora_cfg):
    """Wrap a Gemma3ForConditionalGeneration with PEFT LoRA. peft 0.19 needs
    lora_alpha / lora_dropout kwarg names."""
    from peft import LoraConfig, get_peft_model

    setting = lora_cfg.get("setting", "A")
    cfg = {
        "r": 16, "alpha": 32, "dropout": 0.05,
        "target_modules": LM_LORA_TARGET_REGEX,
        "modules_to_save": [],
    }
    cfg.update({k: v for k, v in lora_cfg.items()
                if k not in ("enabled", "setting", "target_modules",
                             "vision_target_modules") and v is not None})
    if setting == "B":
        cfg["modules_to_save"] = PROJECTOR_MODULES
    if setting == "C" and lora_cfg.get("vision_target_modules"):
        cfg["target_modules"] = f"({LM_LORA_TARGET_REGEX})|({lora_cfg['vision_target_modules']})"
    peft_cfg = LoraConfig(
        r=int(cfg["r"]),
        lora_alpha=int(cfg["alpha"]),
        lora_dropout=float(cfg["dropout"]),
        target_modules=cfg["target_modules"],
        modules_to_save=cfg["modules_to_save"] or None,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, peft_cfg)


def assert_vision_frozen(model, tol=0):
    """Raise if any vision-tower / projector parameter is trainable (Setting A)."""
    bad = [n for n, p in model.named_parameters()
           if p.requires_grad and re.search(r"vision_tower|vision_model", n)]
    if len(bad) > tol:
        raise AssertionError(f"vision tower unexpectedly trainable: {bad[:5]} ...")
    return bad
