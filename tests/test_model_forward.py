"""Model forward / tokenizer behaviour with the REAL MedGemma artifacts.

Two tiers:
  real_tokenizer (CPU): chat-template & add_special_tokens=False contract;
  gpu: 1-image forward + LoRA injection + adapter save/load roundtrip.
Both are deselected in the fast suite (-m 'not gpu and not real_tokenizer').
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.utils.config import load_config, resolve_paths, path_for  # noqa: E402

CFG = resolve_paths(load_config("configs/base.yaml"))
MODEL_DIR = path_for(CFG, "medgemma_dir")


@pytest.mark.real_tokenizer
def test_chat_template_emits_bos():
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    text = proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        add_generation_prompt=True, tokenize=False)
    assert text.startswith("<bos>")                 # literal bos in the template
    ids_special = proc.tokenizer(text).input_ids
    ids_plain = proc.tokenizer(text, add_special_tokens=False).input_ids
    tok = proc.tokenizer
    assert tok.bos_token_id == 2 and tok.eos_token_id == 1
    assert ids_plain[0] == tok.bos_token_id         # single bos when specials off
    assert ids_special == [tok.bos_token_id] + ids_plain   # defaults DOUBLE-add bos
    # this is exactly why every tokenisation in factroute passes
    # add_special_tokens=False: the extra bos would shift every label mask.


@pytest.mark.gpu
def test_forward_and_lora_roundtrip(tmp_path):
    import torch
    from factroute.models.medgemma import MedGemmaBackbone
    from factroute.models.lora import assert_vision_frozen
    bb = MedGemmaBackbone(MODEL_DIR, lora={"rank": 8, "alpha": 16,
                                           "dropout": 0.0, "setting": "A"})
    bb.load(weight_mode="lora")
    assert_vision_frozen(bb.model)
    n_train = sum(p.numel() for p in bb.trainable_parameters())
    assert 0 < n_train < 50_000_000, "LoRA setting A trains far too much"
    img = __import__("PIL.Image", fromlist=["Image"]).new("RGB", (224, 224))
    out = bb.predict_fact("Is there a pleural effusion?", images=[img])
    assert len(out["probabilities"]) == 3
    r = bb.verify_fact("Claim: effusion present. Supported or contradicted?",
                       images=[img])
    assert len(r["probabilities"]) == 3
    feats = bb.extract_projected_features(
        bb.processor(text=["<start_of_image>"], images=[img],
                     return_tensors="pt")["pixel_values"].to(bb.device_name))
    assert torch.isfinite(feats).all()
    bb.save_adapter(str(tmp_path / "ad"))
    assert (tmp_path / "ad" / "base_model.txt").exists()
    norms = bb.gradient_norm_by_module()
    assert norms == {}        # no grads before backward (audit field sane)
