"""MedGemma 1.5 4B IT backbone (Gemma3ForConditionalGeneration) — the spec §7
interface, implemented on verified transformers 5.8.0 behaviour:

  * every tokenisation uses add_special_tokens=False (the chat template
    already emits <bos>);
  * generation stops on eos_token_id=[1, 106] (<eos>, <end_of_turn>);
  * the chat template / processor are loaded from local files; module names
    are INTROSPECTED at load (never assumed) and recorded in self.module_map.

Interfaces (project abstractions, not official HF API):
  forward_report / forward_report_with_visual / generate_report /
  vision_features / extract_vision_features / projected_features /
  extract_projected_features / extract_multimodal_features /
  predict_fact / verify_fact
The `extract_*` readers are no-grad (probes only); `vision_features` and
`projected_features` are the grad-carrying twins used by training.
"""
import os

import torch

from ..constants import GEMMA_EOS_TOKEN_IDS
from .lora import apply_lora, assert_vision_frozen, parameter_inventory
from .verifier import FACT_OPTIONS, VERDICT_OPTIONS, option_first_token_ids, option_probabilities
from .candidate_scoring import (continuation_ids, sequence_log_probs, sequence_log_probs_tensor,
                                normalise_scores, candidate_probabilities)
from .layer_features import layer_index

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
        self._run_frozen_vision_without_grad()
        return self

    def _vision_tower_trainable(self):
        if not self._vision_tower:
            return []
        return [n for n, p in self._vision_tower.named_parameters() if p.requires_grad]

    def _projector_trainable(self):
        if not self._projector:
            return []
        return [n for n, p in self._projector.named_parameters() if p.requires_grad]

    def _run_frozen_vision_without_grad(self):
        """Wrap frozen vision / projector submodules in no_grad to drop unreachable graphs.

        Setting A: both vision_tower and projector are frozen -> both run under no_grad.
        Setting B: vision_tower is frozen, projector is trainable -> ONLY vision_tower
          runs under no_grad, preserving full gradients into projector while saving
          SigLIP activation memory.
        Setting C: vision_tower has trainable LoRA -> neither is wrapped in no_grad.
        """
        mods = []
        if not self._vision_tower_trainable():
            mods.append(self._vision_tower)
            if not self._projector_trainable():
                mods.append(self._projector)
        for mod in mods:
            orig = mod.forward

            def frozen(*args, _orig=orig, **kwargs):
                with torch.no_grad():
                    return _orig(*args, **kwargs)
            mod.forward = frozen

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

    def vision_feature_dim(self, feature_source="vision"):
        """Introspected output hidden dim of vision_tower (1152) or projector (2560)."""
        cfg = getattr(self.model, "config", None)
        if feature_source == "vision":
            vc = getattr(cfg, "vision_config", None)
            if vc is not None and getattr(vc, "hidden_size", None):
                return int(vc.hidden_size)
            raise RuntimeError("could not introspect vision_config.hidden_size")
        if feature_source == "projected":
            tc = getattr(cfg, "text_config", None)
            if tc is not None and getattr(tc, "hidden_size", None):
                return int(tc.hidden_size)
            raise RuntimeError("could not introspect text_config.hidden_size")
        raise ValueError(f"unknown feature_source {feature_source!r} (vision | projected)")

    # ------------------------------------------------------- feature probes
    def vision_features(self, pixel_values, pooled=False):
        """Vision tower output Z_v = E_v(I), WITH gradient when vision_tower is trainable."""
        out = self._vision_tower(pixel_values=pixel_values)
        hidden = getattr(out, "last_hidden_state", out[0])
        return hidden.mean(dim=1) if pooled else hidden

    @torch.no_grad()
    def extract_vision_features(self, pixel_values, pooled=False):
        return self.vision_features(pixel_values, pooled=pooled)

    def projected_features(self, pixel_values, pooled=True):
        """Vision tower + multi-modal projector output, WITH gradient."""
        vision = self._vision_tower(pixel_values=pixel_values)
        hidden = getattr(vision, "last_hidden_state", vision[0])
        try:
            projected = self._projector(hidden)
        except TypeError:
            projected = self._projector(hidden, None)   # some versions want attn_mask
        return projected.mean(dim=1) if pooled else projected

    def feature_path_trainable(self):
        """Trainable parameter names inside the vision tower / projector."""
        if not (self._vision_tower and self._projector):
            return []
        return [n for mod in (self._vision_tower, self._projector)
                for n, p in mod.named_parameters() if p.requires_grad]

    def visual_path_trainable(self, feature_source="vision"):
        """Trainable parameter names upstream of `feature_source`."""
        if feature_source == "vision":
            return self._vision_tower_trainable()
        if feature_source == "projected":
            return self.feature_path_trainable()
        raise ValueError(f"unknown feature_source {feature_source!r} (vision | projected)")

    def parameter_inventory(self, visual_head=None):
        """Full trainable/frozen parameter inventory across backbone + optional visual head."""
        return parameter_inventory(self.model, visual_head=visual_head)

    def frozen_path_digest(self):
        """SHA-256 over every parameter and buffer of the vision tower and the
        projector (role, name, shape, float32 bytes)."""
        import hashlib
        h = hashlib.sha256()
        n_tensors = n_params = 0
        for role, mod in (("vision_tower", self._vision_tower), ("projector", self._projector)):
            for name, t in sorted(list(mod.named_parameters()) + list(mod.named_buffers())):
                x = t.detach().to(torch.float32).cpu().contiguous()
                h.update(f"{role}/{name}:{tuple(x.shape)}:".encode())
                h.update(x.numpy().tobytes())
                n_tensors += 1
                n_params += int(x.numel())
        return {"n_tensors": n_tensors, "n_params": n_params, "sha256": h.hexdigest()}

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

    def forward_report_with_visual(self, batch, feature_source="vision"):
        """Single-pass report forward that ALSO captures live visual tokens Z_v (or Z_p).

        Avoids running the SigLIP vision tower twice per micro-batch during joint
        report + visual supervision (Phase 3B Stage D). The hook is removed
        immediately after forward so backward gradient checkpointing is unaffected.
        """
        if feature_source == "vision":
            target_mod = self._vision_tower
        elif feature_source == "projected":
            target_mod = self._projector
        else:
            raise ValueError(f"unknown feature_source {feature_source!r} (vision | projected)")

        captured = []

        def _capture_hook(_mod, _inp, output):
            hidden = getattr(output, "last_hidden_state",
                             output[0] if isinstance(output, tuple) else output)
            captured.append(hidden)

        handle = target_mod.register_forward_hook(_capture_hook)
        try:
            out = self.forward_report(batch)
        finally:
            handle.remove()

        if not captured:
            raise RuntimeError(
                f"forward_report_with_visual captured no tensor from {feature_source!r} "
                "(missing pixel_values in batch?)"
            )
        return out, captured[-1]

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
        counts = {len(row) for row in batch["images"]}
        if counts == {0}:
            images = None
        elif 0 in counts:
            raise ValueError("a generation batch must not mix rows with and without images")
        else:
            images = batch["images"]
        inputs = self.processor(text=texts, images=images, padding=True,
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

    # ------------------------------------------------------ sequence scoring (M0)
    def _user_content(self, text, images=None, context=None):
        """[context] + one image placeholder per image + the question / instruction."""
        return ([{"type": "text", "text": context}] if context else []) \
            + [{"type": "image"}] * len(images or []) + [{"type": "text", "text": text}]

    def prompt_text(self, text, images=None, context=None, add_generation_prompt=True):
        """Chat-rendered prompt (not tokenised) for one user turn."""
        return self.processor.apply_chat_template(
            [{"role": "user", "content": self._user_content(text, images, context)}],
            add_generation_prompt=add_generation_prompt, tokenize=False)

    def _encode_candidates(self, prompt, images, candidates, verify=True):
        """Rows prompt + candidate, tokenised once for the prompt (image tokens
        expanded by the processor) and extended with each candidate's tokens."""
        proc, tok = self.processor, self.processor.tokenizer
        base = proc(text=[prompt], images=images or None, padding=False,
                    add_special_tokens=False, return_tensors="pt")
        prefix_ids = base.input_ids[0].tolist()
        tt = getattr(base, "token_type_ids", None)
        tt = tt[0].tolist() if tt is not None else None
        encs = []
        for i, cand in enumerate(candidates):
            cand_ids = continuation_ids(tok, prompt, cand)        # prefix-verified
            if i == 0 and verify:
                full = proc(text=[prompt + cand], images=images or None, padding=False,
                            add_special_tokens=False, return_tensors="pt").input_ids[0].tolist()
                if full != prefix_ids + cand_ids:
                    raise RuntimeError("prompt + candidate does not tokenise as prompt tokens "
                                       "followed by the candidate tokens")
            encs.append({"ids": prefix_ids + cand_ids,
                         "tt": (tt + [0] * len(cand_ids)) if tt is not None else None,
                         "prefix": len(prefix_ids)})
        pix = getattr(base, "pixel_values", None)
        return encs, (pix if pix is not None else None)

    def _score_rows(self, rows, grad=False, batch_size=None):
        """Total log-likelihood of every row."""
        tok = self.processor.tokenizer
        pad = tok.pad_token_id
        dev = self.device_name
        step = int(batch_size) if batch_size else len(rows)
        was_training = self.model.training
        self.model.eval()
        out = []
        try:
            for i in range(0, len(rows), step):
                chunk = rows[i:i + step]
                width = max(len(e["ids"]) for e in chunk)
                ids = torch.tensor([e["ids"] + [pad] * (width - len(e["ids"])) for e in chunk],
                                   dtype=torch.long)
                attn = torch.tensor([[1] * len(e["ids"]) + [0] * (width - len(e["ids"]))
                                     for e in chunk], dtype=torch.long)
                kwargs = {"input_ids": ids.to(dev), "attention_mask": attn.to(dev),
                          "use_cache": False}
                if chunk[0]["tt"] is not None:
                    kwargs["token_type_ids"] = torch.tensor(
                        [e["tt"] + [0] * (width - len(e["tt"])) for e in chunk],
                        dtype=torch.long).to(dev)
                pix = [e.get("pixel_values") for e in chunk]
                if any(p is not None for p in pix):
                    if not all(p is not None for p in pix):
                        raise ValueError("a scoring batch must not mix image and text-only rows")
                    kwargs["pixel_values"] = torch.cat([p.to(dev) for p in pix])  # row-major
                if grad:
                    scores = sequence_log_probs_tensor(self.model(**kwargs).logits, ids.to(dev),
                                                       [e["prefix"] for e in chunk],
                                                       [len(e["ids"]) for e in chunk])
                    out.append(scores)
                else:
                    with torch.no_grad():
                        logits = self.model(**kwargs).logits
                    out += sequence_log_probs(logits, ids.to(dev), [e["prefix"] for e in chunk],
                                              [len(e["ids"]) for e in chunk])
        finally:
            self.model.train(was_training)
        return torch.cat(out) if grad else out

    @staticmethod
    def _pack_candidates(candidates, scores, n_tokens, **extra):
        return {"candidates": list(candidates), "n_tokens": list(n_tokens),
                "log_prob": normalise_scores(scores, n_tokens, "sum"),
                "log_prob_per_token": normalise_scores(scores, n_tokens, "mean"),
                "probabilities": candidate_probabilities(scores),
                "argmax": int(max(range(len(scores)), key=lambda k: scores[k])),
                **extra}

    @torch.no_grad()
    def score_questions(self, questions, images=None, candidates=FACT_OPTIONS, context=None,
                        batch_size=12, verify=True):
        """Sequence log-likelihood of every candidate for every question."""
        out = []
        for q in questions:
            prompt = self.prompt_text(q, images, context)
            encs, pix = self._encode_candidates(prompt, images, candidates, verify=verify)
            scores = self._score_rows([{**e, "pixel_values": pix} for e in encs],
                                      grad=False, batch_size=batch_size)
            out.append(self._pack_candidates(
                candidates, scores, [len(e["ids"]) - e["prefix"] for e in encs],
                n_images=len(images or []), context=context))
        return out

    def score_candidates(self, question, images=None, candidates=FACT_OPTIONS, context=None,
                         batch_size=12):
        """Sequence log-likelihood of each candidate answer for one question."""
        return self.score_questions([question], images, candidates, context, batch_size)[0]

    def answer_scores(self, questions, images_list, candidates=("YES", "NO"), grad=True):
        """(n_questions, n_candidates) total log-likelihoods, one image set per question."""
        questions, images_list = list(questions), list(images_list)
        if len(questions) != len(images_list):
            raise ValueError("one image set per question")
        rows = []
        for q, imgs in zip(questions, images_list):
            prompt = self.prompt_text(q, imgs, None)
            encs, pix = self._encode_candidates(prompt, imgs, candidates, verify=False)
            rows += [{**e, "pixel_values": pix} for e in encs]
        scores = self._score_rows(rows, grad=grad, batch_size=1 if grad else None)
        if not grad:
            scores = torch.tensor(scores, dtype=torch.float32)
        return scores.view(len(questions), len(candidates))

    # ------------------------------------------------------ layer-wise features (M3)
    def _hidden_all(self, user_content, images, fractions):
        """Forward of ONE user turn with hidden states at `fractions` of the depth."""
        prompt = self.processor.apply_chat_template([{"role": "user", "content": user_content}],
                                                    add_generation_prompt=True, tokenize=False)
        enc = self.processor(text=[prompt], images=images or None, padding=False,
                             add_special_tokens=False, return_tensors="pt")
        dev = self.device_name
        tt = getattr(enc, "token_type_ids", None)
        ids = enc.input_ids
        attn = getattr(enc, "attention_mask", None)
        kwargs = {"input_ids": ids.to(dev), "output_hidden_states": True, "use_cache": False}
        if attn is not None:
            kwargs["attention_mask"] = attn.to(dev)
        if tt is not None:
            kwargs["token_type_ids"] = tt.to(dev)
        pix = getattr(enc, "pixel_values", None)
        if pix is not None:
            kwargs["pixel_values"] = pix.to(dev)
        was_training = self.model.training
        self.model.eval()
        try:
            hidden = self.model(**kwargs).hidden_states
        finally:
            self.model.train(was_training)
        n_layers = len(hidden) - 1
        image_mask = ((tt[0] == 1).to(dev) if tt is not None
                      else torch.zeros(ids.shape[1], dtype=torch.bool, device=dev))
        if attn is not None:
            image_mask = image_mask & (attn[0] == 1).to(dev)
        attn_mask = ((attn[0] == 1).to(dev) if attn is not None
                     else torch.ones(ids.shape[1], dtype=torch.bool, device=dev))
        return ({f: hidden[layer_index(n_layers, f)][0] for f in fractions}, image_mask,
                attn_mask, n_layers)

    def pooled_embeddings(self, images=None, texts=None, fraction=1.0):
        """L2-normalised mean-pooled hidden state at `fraction` of the depth, WITH graph."""
        if (images is None) == (texts is None):
            raise ValueError("pass either images or texts")
        fraction = (float(fraction),)
        if images is not None:
            layers, image_mask, _, _ = self._hidden_all([{"type": "image"}] * len(images),
                                                        images, fraction)
            vec = layers[fraction[0]][image_mask.to(layers[fraction[0]].device)].mean(0).unsqueeze(0)
        else:
            rows = []
            for text in texts:
                layers, _, attn, _ = self._hidden_all([{"type": "text", "text": text}], None,
                                                      fraction)
                h = layers[fraction[0]]
                rows.append(h[attn.to(h.device)].mean(0))
            vec = torch.stack(rows)
        return torch.nn.functional.normalize(vec.float(), dim=-1)

    @torch.no_grad()
    def extract_hidden_states(self, images=None, question=None, fractions=(0.25, 0.5, 0.75, 1.0)):
        """Language-model hidden states of ONE prompt at `fractions` of the depth."""
        if any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("the backbone is not frozen: probe features come from a frozen model")
        if not images and question is None:
            raise ValueError("an image or a question is needed")
        fractions = tuple(float(f) for f in fractions)
        content = (self._user_content(question, images, None) if question is not None
                   else [{"type": "image"}] * len(images))
        layers, image_mask, _, n_layers = self._hidden_all(content, images, fractions)
        prompt = self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                    add_generation_prompt=True, tokenize=False)
        enc = self.processor(text=[prompt], images=images or None, padding=False,
                             add_special_tokens=False, return_tensors="pt")
        span = (self.question_span(prompt, question, enc.input_ids[0].tolist())
                if question is not None else None)
        return {"n_layers": n_layers,
                "layers": {f: layers[f].float().cpu() for f in fractions},
                "image_mask": image_mask.cpu(), "question_span": span, "prompt": prompt}

    def question_span(self, prompt, question, full_ids):
        """Token span of `question` inside the tokenised `prompt`."""
        tok = self.processor.tokenizer
        if question not in prompt:
            raise ValueError("the question is not part of the prompt")
        q_ids = list(tok(question, add_special_tokens=False).input_ids)
        if not q_ids:
            raise ValueError("the question produced no tokens")
        hits = [i for i in range(len(full_ids) - len(q_ids) + 1)
                if list(full_ids[i:i + len(q_ids)]) == q_ids]
        if len(hits) != 1:
            raise RuntimeError(f"the question tokens occur {len(hits)} times in the prompt: the "
                               "question span cannot be verified")
        return hits[0], hits[0] + len(q_ids)

    # ------------------------------------------------------------- persistence
    def save_adapter(self, path):
        """Save the PEFT adapter (LoRA weights + `modules_to_save`)."""
        from peft import PeftModel
        if not isinstance(self.model, PeftModel):
            raise RuntimeError("nothing to save: the backbone holds no PEFT adapter")
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        with open(os.path.join(path, "base_model.txt"), "w") as f:
            f.write(self.model_dir + "\n")

    def load_adapter(self, path):
        """Restore adapter weights written by save_adapter into the CURRENT PeftModel."""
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
