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
The `extract_*` readers are no-grad (probes only); `projected_features` is the
grad-carrying twin used by training.
"""
import os

import torch

from ..constants import GEMMA_EOS_TOKEN_IDS
from .lora import apply_lora, assert_vision_frozen
from .verifier import FACT_OPTIONS, VERDICT_OPTIONS, option_first_token_ids, option_probabilities

_DTYPE = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
_FEATURE_FORWARD_KEYS = ("input_ids", "attention_mask", "pixel_values", "token_type_ids")


def module_group(name):
    """Coarse module group of a (possibly PEFT-prefixed) parameter name."""
    if "vision_tower" in name or "vision_model" in name:
        return "vision_tower"
    if "projector" in name:
        return "projector"
    if "language_model" in name or ".layers." in name or "embed_tokens" in name:
        return "language_model"
    return "other"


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
        """weight_mode: 'frozen' (nothing trainable) or 'lora' (fresh adapter).

        adapter_path: load a saved adapter instead. With a non-empty `lora_cfg`
        the adapter (LoRA weights AND `modules_to_save`) stays trainable — the
        resume path; without it everything is frozen for evaluation.

        v1 left `frozen` trainable (883/883 tensors required grad) and, on the
        adapter path, froze `modules_to_save` and never re-enabled gradient
        checkpointing (review MJ-10).
        """
        from transformers import AutoProcessor, Gemma3ForConditionalGeneration

        if weight_mode not in ("frozen", "lora"):
            raise ValueError(f"unknown weight_mode {weight_mode!r} (frozen | lora)")
        if weight_mode == "lora" and adapter_path:
            raise ValueError("pass weight_mode='lora' (fresh adapter) OR adapter_path, not both")

        self.processor = AutoProcessor.from_pretrained(self.model_dir, local_files_only=True)
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            self.model_dir, local_files_only=True,
            torch_dtype=_DTYPE[self.dtype_name],
            attn_implementation=self.attn_implementation)
        if adapter_path:
            from peft import PeftModel
            trainable = bool(self.lora_cfg)     # resume keeps training the adapter
            self.model = PeftModel.from_pretrained(self.model, adapter_path,
                                                   is_trainable=trainable)
            self._set_adapter_trainable(trainable)
        elif weight_mode == "lora":
            self.model = apply_lora(self.model, self.lora_cfg)
            if self.lora_cfg.get("setting", "A") == "A":
                assert_vision_frozen(self.model)
        else:
            self.model.requires_grad_(False)

        self.model.to(self.device_name)
        if self.is_peft() and any(p.requires_grad for p in self.model.parameters()) \
                and self.gradient_checkpointing:
            self._enable_gradient_checkpointing()
        self.model.eval()
        self._introspect_modules()
        return self

    def is_peft(self):
        from peft import PeftModel
        return isinstance(self.model, PeftModel)

    def _enable_gradient_checkpointing(self):
        self.model.gradient_checkpointing_enable()
        self.model.enable_input_require_grads()

    def _set_adapter_trainable(self, trainable):
        """Only adapter parameters are ever trained: LoRA weights and the
        `modules_to_save` copies (not the frozen `original_module` twins)."""
        for n, p in self.model.named_parameters():
            is_adapter = "lora_" in n or ("modules_to_save" in n and "original_module" not in n)
            p.requires_grad_(bool(trainable and is_adapter))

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

    def projected_features(self, pixel_values, pooled=True):
        """Vision tower + multi-modal projector output, WITH gradient.

        The training path for the fact / alignment heads (MultitaskTrainer).
        Identical to the official `Gemma3Model.get_image_features().pooler_output`
        (verified equal to 0 on the 4B). Whether a loss on it can reach the
        backbone is a separate question: under LoRA setting A nothing upstream
        of these features is trainable — see `feature_path_trainable`.
        """
        vision = self._vision_tower(pixel_values=pixel_values)
        hidden = getattr(vision, "last_hidden_state", vision[0])
        try:
            projected = self._projector(hidden)
        except TypeError:
            projected = self._projector(hidden, None)   # some versions want attn_mask
        return projected.mean(dim=1) if pooled else projected

    def feature_path_trainable(self):
        """Trainable parameter names inside the vision tower / projector, i.e.
        the only parameters a loss on `projected_features` could ever update."""
        if not (self._vision_tower and self._projector):
            return []
        return [n for mod in (self._vision_tower, self._projector)
                for n, p in mod.named_parameters() if p.requires_grad]

    @torch.no_grad()
    def extract_projected_features(self, pixel_values, pooled=True):
        """Frozen-feature readout for probes (never for training)."""
        return self.projected_features(pixel_values, pooled=pooled)

    @torch.no_grad()
    def extract_vision_and_projected(self, pixel_values):
        """One vision-tower pass -> (pooled vision features, pooled projected
        features), each (B, D). Used by the M3 feature cache."""
        vision = self._vision_tower(pixel_values=pixel_values)
        hidden = getattr(vision, "last_hidden_state", vision[0])
        try:
            projected = self._projector(hidden)
        except TypeError:
            projected = self._projector(hidden, None)
        return hidden.mean(dim=1), projected.mean(dim=1)

    @torch.no_grad()
    def extract_multimodal_features(self, batch, layer=-1):
        """Language-model hidden states AFTER image tokens are merged in."""
        out = self.model(**{k: batch[k] for k in _FEATURE_FORWARD_KEYS if k in batch},
                         output_hidden_states=True, use_cache=False)
        return out.hidden_states[layer]

    # -------------------------------------------------------------- report SFT
    def forward_report(self, batch):
        """batch from TaskCollator: input_ids/attention_mask/labels/pixel_values/
        token_type_ids. All of them are forwarded: dropping token_type_ids would
        silently switch the image block to causal attention (review CR-01)."""
        missing = [k for k in ("input_ids", "attention_mask", "labels") if k not in batch]
        if missing:
            raise KeyError(f"report batch is missing {missing}")
        return self.model(**{k: batch[k] for k in _FEATURE_FORWARD_KEYS + ("labels",)
                            if k in batch}, use_cache=False)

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
        was_training = self.model.training
        self.model.eval()                 # LoRA dropout must not perturb a readout
        try:
            with torch.no_grad():
                out = self.model(**inputs, use_cache=False)
        finally:
            self.model.train(was_training)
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
        """Save the PEFT adapter (LoRA weights + `modules_to_save`).

        Raises when there is no adapter: v1 silently wrote a checkpoint
        directory without any weights.
        """
        from peft import PeftModel
        if not isinstance(self.model, PeftModel):
            raise RuntimeError("nothing to save: the backbone holds no PEFT adapter")
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        with open(os.path.join(path, "base_model.txt"), "w") as f:
            f.write(self.model_dir + "\n")

    def load_adapter(self, path):
        """Restore adapter weights written by save_adapter into the CURRENT
        PeftModel (the resume path). `load_checkpoint` calls this before the
        optimizer state, so the restored moments match the restored weights."""
        from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
        from peft.utils.save_and_load import load_peft_weights
        if not isinstance(self.model, PeftModel):
            raise RuntimeError("cannot load an adapter into a non-PEFT backbone")
        weights_file = os.path.join(path, "adapter_model.safetensors")
        if not os.path.exists(weights_file):
            raise FileNotFoundError(f"{weights_file} not found: not an adapter checkpoint")
        weights = load_peft_weights(path)
        result = set_peft_model_state_dict(self.model, weights)
        if result.unexpected_keys:
            raise RuntimeError(f"adapter checkpoint has {len(result.unexpected_keys)} tensors "
                               "that this adapter does not hold (different LoRA config?)")
        uncovered = set(get_peft_model_state_dict(self.model)) - set(weights)
        if uncovered:
            raise RuntimeError(f"{len(uncovered)} adapter tensors are not in the checkpoint "
                               "(different LoRA config?)")
        return result

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def gradient_norm_by_module(self):
        """Per-module-group grad norms (spec §7.1 audit field), for parameters
        that currently HOLD a gradient. Call it BEFORE zero_grad."""
        norms = {}
        for n, p in self.model.named_parameters():
            if p.grad is not None:
                g = module_group(n)
                norms[g] = norms.get(g, 0.0) + float(p.grad.float().norm() ** 2)
        return {k: v ** 0.5 for k, v in sorted(norms.items())}
