"""MedGemma 1.5 4B IT backbone (Gemma3ForConditionalGeneration) — the spec §7
interface, implemented on verified transformers 5.8.0 behaviour:

  * every tokenisation uses add_special_tokens=False (the chat template
    already emits <bos>);
  * generation stops on eos_token_id=[1, 106] (<eos>, <end_of_turn>);
  * the chat template / processor are loaded from local files; module names
    are INTROSPECTED at load (never assumed) and recorded in self.module_map.

Interfaces (project abstractions, not official HF API):
  forward_report / generate_report / extract_vision_features /
  extract_projected_features / extract_multimodal_features /
  predict_fact / verify_fact
"""
import os
from typing import List, Optional

import torch

from ..constants import GEMMA_EOS_TOKEN_IDS, IGNORE_INDEX
from .lora import apply_lora, assert_vision_frozen
from .verifier import FACT_OPTIONS, VERDICT_OPTIONS, option_first_token_ids, option_probabilities

_DTYPE = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class MedGemmaBackbone:
    def __init__(self, model_dir, torch_dtype="bfloat16", device=None,
                 attn_implementation="sdpa", gradient_checkpointing=False,
                 lora=None, sft_max_length=896):
        self.model_dir = model_dir
        self.dtype_name = torch_dtype
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.attn_implementation = attn_implementation
        self.gradient_checkpointing = gradient_checkpointing
        self.lora_cfg = dict(lora or {})
        self.sft_max_length = sft_max_length
        self.model = None
        self.processor = None
        self.module_map = {}          # introspected names, recorded for the audit
        self._option_ids = {}         # cached constrained-readout token ids

    # ------------------------------------------------------------------ load
    def load(self, weight_mode="frozen", adapter_path=None):
        from transformers import AutoProcessor, Gemma3ForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(self.model_dir, local_files_only=True)
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            self.model_dir, local_files_only=True,
            torch_dtype=_DTYPE[self.dtype_name],
            attn_implementation=self.attn_implementation)
        if self.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        if weight_mode == "lora" and not adapter_path:
            self.model = apply_lora(self.model, self.lora_cfg)
            if self.lora_cfg.get("setting", "A") == "A":
                assert_vision_frozen(self.model)
            if self.gradient_checkpointing:
                self.model.enable_input_require_grads()
        elif adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            trainable = bool(self.lora_cfg)     # resume trains the adapter only
            for n, p in self.model.named_parameters():
                p.requires_grad_(("lora_" in n.lower()) if trainable else trainable)

        self.model.to(self.device_name)
        self.model.eval()
        self._introspect_modules()
        return self

    def _introspect_modules(self):
        """Resolve submodule objects by WALKING .model chains — after PEFT
        wrapping the depth changes (PeftModel -> CausalLM -> Gemma3Model)."""
        def find(attr_names):
            obj = self.model
            for _ in range(5):
                for n in attr_names:
                    m = getattr(obj, n, None)
                    if m is not None:
                        return m
                nxt = getattr(obj, "model", None)
                if nxt is None or nxt is obj:
                    return None
                obj = nxt
            return None
        self._vision_tower = find(("vision_tower", "vision_model"))
        self._projector = find(("multi_modal_projector", "projector"))
        self._language_model = find(("language_model", "text_model"))
        self.module_map = {
            "vision_tower": type(self._vision_tower).__name__ if self._vision_tower else None,
            "projector": type(self._projector).__name__ if self._projector else None,
            "language_model": type(self._language_model).__name__ if self._language_model else None,
        }
        missing = [k for k, v in self.module_map.items() if v is None]
        if missing:
            raise RuntimeError(f"could not introspect modules {missing}")

    # ------------------------------------------------------- feature probes
    @torch.no_grad()
    def extract_vision_features(self, pixel_values, pooled=False):
        out = self._vision_tower(pixel_values=pixel_values)
        hidden = getattr(out, "last_hidden_state", out[0])
        return hidden.mean(dim=1) if pooled else hidden

    @torch.no_grad()
    def extract_projected_features(self, pixel_values, pooled=True):
        vision = self._vision_tower(pixel_values=pixel_values)
        hidden = getattr(vision, "last_hidden_state", vision[0])
        try:
            projected = self._projector(hidden)
        except TypeError:
            projected = self._projector(hidden, None)   # some versions want attn_mask
        return projected.mean(dim=1) if pooled else projected

    @torch.no_grad()
    def extract_multimodal_features(self, batch, layer=-1):
        """Language-model hidden states AFTER image tokens are merged in."""
        out = self.model(**{k: v for k, v in batch.items()
                            if k in ("input_ids", "attention_mask", "pixel_values",
                                     "token_type_ids")},
                         output_hidden_states=True, use_cache=False)
        return out.hidden_states[layer]

    # -------------------------------------------------------------- report SFT
    def forward_report(self, batch):
        """batch from TaskCollator: input_ids/attention_mask/labels/pixel_values."""
        keys = ("input_ids", "attention_mask", "labels", "pixel_values", "token_type_ids")
        return self.model(**{k: batch[k] for k in keys if k in batch})

    # -------------------------------------------------------------- generation
    def generate_report(self, batch, max_new_tokens=256, do_sample=False,
                        num_beams=1, postprocess=None):
        """batch: {"images": list[list[PIL]], "texts": list[str]} -> list[str]."""
        self.processor.tokenizer.padding_side = "left"
        texts = [self.processor.apply_chat_template(
            [{"role": "user", "content": (
                [{"type": "image"}] * len(imgs) + [{"type": "text", "text": t}])}],
            add_generation_prompt=True, tokenize=False)
            for imgs, t in zip(batch["images"], batch["texts"])]
        inputs = self.processor(text=texts, images=batch["images"], padding=True,
                                add_special_tokens=False, return_tensors="pt")
        inputs = {k: v.to(self.device_name) for k, v in inputs.items()}
        gen = self.model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=do_sample,
            num_beams=num_beams, eos_token_id=GEMMA_EOS_TOKEN_IDS,
            pad_token_id=self.processor.tokenizer.pad_token_id, use_cache=True)
        seqs = gen.sequences if hasattr(gen, "sequences") else gen
        new_ids = seqs[:, inputs["input_ids"].shape[1]:]
        outs = self.processor.tokenizer.batch_decode(new_ids, skip_special_tokens=True)
        return [postprocess(t) if postprocess else t.strip() for t in outs]

    # -------------------------------------------- constrained fact/verdict readout
    def _ensure_option_ids(self, kind):
        if kind not in self._option_ids:
            options = FACT_OPTIONS if kind == "fact" else VERDICT_OPTIONS
            self._option_ids[kind] = option_first_token_ids(
                self.processor.tokenizer, options)
        return self._option_ids[kind]

    def _constrained_readout(self, prompt_text, images, kind):
        self.processor.tokenizer.padding_side = "left"
        inputs = self.processor(text=[prompt_text], images=images or None,
                                padding=False, add_special_tokens=False,
                                return_tensors="pt")
        inputs = {k: v.to(self.device_name) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model(**inputs, use_cache=False)
        logits = out.logits[0, -1]
        return option_probabilities(logits, self._ensure_option_ids(kind))

    def predict_fact(self, question, images=None):
        """Constrained YES/NO/UNCERTAIN readout for one condition query."""
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": ([{"type": "image"}] * len(images or [])
                                          + [{"type": "text", "text": question}])}],
            add_generation_prompt=True, tokenize=False)
        probs, arg = self._constrained_readout(text, images, "fact")
        return {"probabilities": probs.tolist(), "argmax": arg,
                "options": FACT_OPTIONS}

    def verify_fact(self, claim, images=None):
        """Constrained SUPPORTED/CONTRADICTED/INSUFFICIENT readout."""
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": ([{"type": "image"}] * len(images or [])
                                          + [{"type": "text", "text": claim}])}],
            add_generation_prompt=True, tokenize=False)
        probs, arg = self._constrained_readout(text, images, "verdict")
        return {"probabilities": probs.tolist(), "argmax": arg,
                "options": VERDICT_OPTIONS}

    # ------------------------------------------------------------- persistence
    def save_adapter(self, path):
        os.makedirs(path, exist_ok=True)
        from peft import PeftModel
        if isinstance(self.model, PeftModel):
            self.model.save_pretrained(path)
        with open(os.path.join(path, "base_model.txt"), "w") as f:
            f.write(self.model_dir + "\n")

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def gradient_norm_by_module(self):
        """Per top-level module grad norms (spec §7.1 audit field)."""
        norms = {}
        for n, p in self.model.named_parameters():
            if p.grad is not None:
                top = ".".join(n.split(".")[:3])
                norms[top] = norms.get(top, 0.0) + float(p.grad.norm() ** 2)
        return {k: v ** 0.5 for k, v in sorted(norms.items())}
