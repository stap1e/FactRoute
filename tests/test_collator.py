"""Loss masking + collation (spec §9.1) + the review CR-01 contract: batches
carry token_type_ids (Gemma3's bidirectional image-block attention)."""
import pytest
import torch

from factroute.data.collator import TaskCollator, build_labels, pad_rows, truncate_keep_tail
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


def test_collator_carries_token_type_ids(fake_processor):
    """v1 dropped token_type_ids: the image block was causal in training and
    bidirectional at inference (max |logit diff| 5.3 on the real 4B)."""
    col = TaskCollator(fake_processor)
    out = col([{"task": "report_sft", "study_id": "s", "image_paths": ["a"],
                "images": [None], "target_text": "short."},
               {"task": "report_sft", "study_id": "s2", "image_paths": ["a"],
                "images": [None], "target_text": "a considerably longer answer."}])
    assert out["token_type_ids"].shape == out["input_ids"].shape
    assert (out["token_type_ids"][out["attention_mask"] == 0] == 0).all()   # pads are text


def test_truncate_keeps_turn_terminator():
    ids, labels = list(range(100)), [IGNORE_INDEX] * 50 + list(range(50, 100))
    tail = ids[-2:]
    assert truncate_keep_tail(ids, labels, 60, tail) is True
    assert len(ids) == 60 and ids[-2:] == tail            # <end_of_turn> still supervised
    assert labels[-2:] == [98, 99] and labels[:50] == [IGNORE_INDEX] * 50
    assert truncate_keep_tail(ids, labels, 60, tail) is False
    with pytest.raises(ValueError):
        truncate_keep_tail(list(range(10)), [0] * 10, 5, [99, 99])


def test_collator_truncation_keeps_tail_and_type_ids(fake_processor):
    col = TaskCollator(fake_processor, sft_max_length=60)
    out = col([{"task": "report_sft", "study_id": "s", "image_paths": ["a"],
                "images": [None], "target_text": "x" * 300}])
    assert out["input_ids"].shape[1] <= 60 and out["n_truncated"] == 1
    assert out["labels"][0, -2:].tolist() != [IGNORE_INDEX, IGNORE_INDEX]
    assert out["token_type_ids"].shape == out["input_ids"].shape
