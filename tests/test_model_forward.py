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


@pytest.mark.gpu
def test_frozen_sequence_scoring_layer_features_and_text_only_generation():
    """Real-4B checks of the M0 / M3 readouts: whole-candidate scoring, hidden
    states with a verified question span, text-only generation, and the refusal
    to extract probe features from a trainable backbone."""
    import torch
    from factroute.models.medgemma import MedGemmaBackbone
    from factroute.models.layer_features import pool_hidden, question_mask
    bb = MedGemmaBackbone(MODEL_DIR)
    bb.load(weight_mode="frozen")
    img = __import__("PIL.Image", fromlist=["Image"]).new("RGB", (224, 224))
    q = "Look at the chest X-ray. Answer with exactly one word. Is there a pneumothorax? " \
        "Answer YES, NO, or UNCERTAIN."
    s = bb.score_candidates(q, images=[img])
    assert len(s["log_prob"]) == 3 and abs(sum(s["probabilities"]) - 1.0) < 1e-6
    assert all(n >= 1 for n in s["n_tokens"])
    # a question is always scored in its own forward: identical under any call pattern
    (s2,) = bb.score_questions([q], [img])
    assert s2["log_prob"] == s["log_prob"]
    # bf16 forwards are not batch-invariant (padding width changes the kernels):
    # one row at a time differs by small numerical noise only — recorded, not hidden
    (s3,) = bb.score_questions([q], [img], batch_size=1)
    print("bf16 batch-composition noise (nats):", max(abs(a - b) for a, b in zip(s["log_prob"], s3["log_prob"])))
    assert max(abs(a - b) for a, b in zip(s["log_prob"], s3["log_prob"])) < 0.5
    hs = bb.extract_hidden_states([img], q)
    assert hs["n_layers"] >= 4 and set(hs["layers"]) == {0.25, 0.5, 0.75, 1.0}
    assert int(hs["image_mask"].sum()) > 0
    start, end = hs["question_span"]
    assert 0 < start < end <= hs["layers"][1.0].shape[0]
    assert int(question_mask(hs).sum()) == end - start
    v = pool_hidden(hs["layers"][0.5], question_mask(hs))
    assert v.ndim == 1 and torch.from_numpy(v).isfinite().all()
    text_only = bb.extract_hidden_states(None, q)                # no image at all
    assert int(text_only["image_mask"].sum()) == 0 and text_only["question_span"] is not None
    # text-only generation (B6 / M0 no-image) and image generation both return text
    out = bb.generate_report({"images": [[]], "texts": ["Write a findings section."]},
                             max_new_tokens=8)
    assert len(out) == 1 and isinstance(out[0], str)
    out = bb.generate_report({"images": [[img]], "texts": ["Write a findings section."]},
                             max_new_tokens=8)
    assert len(out) == 1 and isinstance(out[0], str)
    # two image rows in ONE batch (the batch-size-4 path of scripts/evaluate.py):
    # the nested image list must stay nested
    out = bb.generate_report({"images": [[img], [img]],
                              "texts": ["Write a findings section."] * 2}, max_new_tokens=8)
    assert len(out) == 2 and all(isinstance(o, str) for o in out)
    with pytest.raises(ValueError, match="must not mix"):
        bb.generate_report({"images": [[img], []], "texts": ["a", "b"]}, max_new_tokens=4)
    # probe features are refused from a model with a trainable parameter
    p = next(bb.model.parameters())
    p.requires_grad_(True)
    try:
        with pytest.raises(RuntimeError, match="not frozen"):
            bb.extract_hidden_states([img], q)
    finally:
        p.requires_grad_(False)
