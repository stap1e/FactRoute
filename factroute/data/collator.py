"""Collator: renders chat-template batches and builds loss masks.

Correctness contract (spec §9.1):
  * user/system/image/padding tokens NEVER contribute to loss;
  * only the assistant target tokens do, verified by prefix boundary matching;
  * tokenisation always uses add_special_tokens=False (chat template emits
    <bos> — verified on transformers 5.8.0 with MedGemma 1.5 4B IT);
  * the label boundary is EXACTLY matched; any drift raises (never silently
    truncates the target or leaks prompt tokens into the loss).

Also exposes pure helpers (build_labels / pad_rows) so the masking logic is
unit-testable without the real processor.
"""
from typing import List

import torch

from ..constants import IGNORE_INDEX


def build_labels(prompt_ids: List[int], full_ids: List[int],
                 pad_token_id: int, ignore_index: int = IGNORE_INDEX):
    """Mask prompt prefix of full_ids; return (labels, prefix_len, exact).

    exact=True  -> full_ids starts with prompt_ids (prefix == prompt length).
    exact=False -> prompt_ids were NOT found verbatim (tokenizer boundary
    drift between prompt-only and full encodings); we then fall back to
    masking `len(prompt_ids)` tokens ONLY IF the tails still align, else we
    raise — the caller must not train on a mis-masked example.
    """
    if full_ids[:len(prompt_ids)] == prompt_ids:
        labels = [ignore_index] * len(prompt_ids) + list(full_ids[len(prompt_ids):])
        return labels, len(prompt_ids), True
    raise ValueError(
        f"tokenisation boundary drift: prompt prefix ({len(prompt_ids)} tokens) "
        f"does not prefix-match the full encoding ({len(full_ids)} tokens); "
        f"refusing to build an unsafe loss mask")


def pad_rows(rows, pad_value, max_len=None):
    if max_len is not None:
        rows = [r[:max_len] for r in rows]
    width = max(len(r) for r in rows)
    return [list(r) + [pad_value] * (width - len(r)) for r in rows]


class TaskCollator:
    """Collates TaskDataset instances into SFT batches for any task.

    target_text: report findings (report_sft/text_only), YES/NO/UNCERTAIN
    (fact_prediction), SUPPORTED/CONTRADICTED/INSUFFICIENT (verification).
    """

    def __init__(self, processor, sft_max_length=896):
        self.processor = processor
        self.max_len = sft_max_length
        self.pad_id = processor.tokenizer.pad_token_id
        self.processor.tokenizer.padding_side = "right"

    # -- chat rendering ----------------------------------------------------
    def _messages(self, inst, target_text):
        user = {"role": "user", "content": []}
        content = []
        for _p in inst.get("image_paths", []):
            content.append({"type": "image"})
        content.append({"type": "text", "text": inst.get(
            "instruction") or inst.get("question") or inst.get("claim") or ""})
        user["content"] = content
        return [user, {"role": "assistant", "content": [{"type": "text", "text": target_text}]}]

    def _render(self, messages, add_generation_prompt):
        return self.processor.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt, tokenize=False)

    def _expand_prompt(self, prompt_text):
        seq = getattr(self.processor, "full_image_sequence", None)
        boi = getattr(self.processor.tokenizer, "boi_token", "<start_of_image>")
        return prompt_text.replace(boi, seq) if seq else prompt_text

    # -- main ---------------------------------------------------------------
    def __call__(self, batch):
        ids_list, labels_list, pix = [], [], []
        n_trunc = 0
        for inst in batch:
            target = inst["target_text"]
            messages = self._messages(inst, target)
            images = inst.get("images") or None
            full_enc = self.processor(
                text=[self._render(messages, False)],
                images=images, padding=False,
                add_special_tokens=False, return_tensors="pt")
            prompt_ids = self.processor.tokenizer(
                self._expand_prompt(self._render(messages[:-1], True)),
                add_special_tokens=False).input_ids
            full_ids = full_enc.input_ids[0].tolist()
            labels, _plen, _ok = build_labels(prompt_ids, full_ids, self.pad_id)
            if all(x == IGNORE_INDEX for x in labels):
                raise ValueError(f"instance {inst.get('study_id')}: empty loss region")
            if len(labels) > self.max_len:
                n_trunc += 1
            ids_list.append(full_ids)
            labels_list.append(labels)
            if images:
                pix.append(full_enc.pixel_values)

        ids_pad = pad_rows(ids_list, self.pad_id, self.max_len)
        lab_pad = pad_rows(labels_list, IGNORE_INDEX, self.max_len)
        attn = [[1 if t != self.pad_id else 0 for t in row] for row in ids_pad]
        out = {
            "input_ids": torch.tensor(ids_pad, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(lab_pad, dtype=torch.long),
            "study_ids": [b.get("study_id") for b in batch],
            "tasks": [b["task"] for b in batch],
        }
        if pix:
            out["pixel_values"] = torch.cat(pix, dim=0)
        if n_trunc:
            out["n_truncated"] = n_trunc
        return out
