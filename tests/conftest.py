import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from factroute.data.schemas import ManifestEntry, FactRecord  # noqa: E402


def make_entry(split="train", patient="p1", study="s1", labels=None, **overrides):
    kw = dict(
        dataset="mimic_cxr", patient_id=patient, study_id=study, split=split,
        image_paths=["img/a.jpg"], views=["PA"],
        report={"findings": "No acute cardiopulmonary abnormality.",
                "impression": ""},
        labels=labels if labels is not None else {"no_finding": 1.0},
        metadata={})
    kw.update(overrides)
    return ManifestEntry(**kw)


def make_fact(**kw):
    d = dict(fact_id="s1:edema:s0", study_id="s1", entity="edema",
             polarity="present", mention_status="mentioned",
             required_evidence="current_image",
             evidence_availability="available",
             annotation_provenance={"extractor_name": "test", "version": "1"})
    d.update(kw)
    return FactRecord(**d)


class FakeTokenizer:
    pad_token_id = 0
    boi_token = "<start_of_image>"

    def __call__(self, text, add_special_tokens=True, **kw):
        toks = [1]  # <bos> appears only when add_special_tokens=True
        for ch in text:
            toks.append(ord(ch) % 1000 + 10)
        if not add_special_tokens:
            toks = toks[1:]
        return SimpleNamespace(input_ids=toks)


class SimpleNamespace:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakeProcessor:
    """Minimal processor stand-in exercising the collator's real code path."""

    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.full_image_sequence = "<image_tokens>"

    def apply_chat_template(self, messages, add_generation_prompt, tokenize=False):
        # Mimic the REAL Gemma chat template property the collator relies on:
        # the generation prompt ("model " header) is a strict PREFIX of the
        # fully-rendered user+assistant conversation.
        user, assistant = [], []
        for m in messages:
            tgt = user if m["role"] == "user" else assistant
            for c in m["content"]:
                if c["type"] == "image":
                    tgt.append("<start_of_image>")
                else:
                    tgt.append(c["text"])
        base = " ".join(user) + " MODEL:"
        if add_generation_prompt:
            return base
        return base + (" " + " ".join(assistant) if assistant else "")

    def __call__(self, text, images=None, padding=False,
                 add_special_tokens=False, return_tensors="pt"):
        import torch
        n_img = text[0].count("<start_of_image>")
        # Expand image placeholders EXACTLY like the prompt-only path does
        # (_expand_prompt), so the two tokenisations stay prefix-aligned.
        t = text[0].replace("<start_of_image>", self.full_image_sequence)
        ids = self.tokenizer(t, add_special_tokens=add_special_tokens).input_ids
        return SimpleNamespace(
            input_ids=torch.tensor([ids]),
            token_type_ids=torch.zeros(1, len(ids), dtype=torch.long),
            pixel_values=torch.zeros(max(n_img, 0), 3, 8, 8) if n_img else None)


@pytest.fixture
def fake_processor():
    return FakeProcessor()
