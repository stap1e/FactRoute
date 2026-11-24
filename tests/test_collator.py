"""Loss masking + collation (spec §9.1)."""
import pytest
import torch

from factroute.data.collator import TaskCollator, build_labels, pad_rows
from factroute.constants import IGNORE_INDEX


def test_prompt_tokens_masked():
    prompt = [1, 5, 6, 7]
    answer = [8, 9, 106]
    labels, plen, exact = build_labels(prompt, prompt + answer, pad_token_id=0)
    assert exact and plen == 4
    assert labels[:4] == [IGNORE_INDEX] * 4
    assert labels[4:] == answer


def test_boundary_drift_raises():
    with pytest.raises(ValueError):
        build_labels([1, 2, 3], [1, 9, 3, 4], pad_token_id=0)


def test_pad_rows():
    rows = pad_rows([[1, 2], [3]], 0)
    assert rows == [[1, 2], [3, 0]]


def test_collator_masks_prompt(fake_processor):
    col = TaskCollator(fake_processor)
    batch = [{"task": "report_sft", "study_id": "s1",
              "image_paths": ["a.jpg"], "images": [None],
              "target_text": "Findings here."}]
    out = col(batch)
    labels = out["labels"][0].tolist()
    ids = out["input_ids"][0].tolist()
    supervised = [i for i, l in zip(ids, labels) if l != IGNORE_INDEX]
    assert supervised, "no supervised tokens"
    assert labels[-1] != IGNORE_INDEX          # last answer token supervised
    assert all(l == IGNORE_INDEX for l in labels[:4])   # <bos>+prompt head
    assert "pixel_values" in out


def test_collator_attention_padding(fake_processor):
    col = TaskCollator(fake_processor)
    b1 = [{"task": "report_sft", "study_id": "s", "image_paths": ["a"],
           "images": [None], "target_text": "short."}]
    b2 = [{"task": "report_sft", "study_id": "s", "image_paths": ["a"],
           "images": [None], "target_text": "a considerably longer answer."}]
    out = col(b1 + b2)
    assert out["input_ids"].shape[0] == 2
    pad_positions = out["attention_mask"] == 0
    assert (out["labels"][pad_positions] == IGNORE_INDEX).all()
