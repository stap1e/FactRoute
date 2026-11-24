"""Gradient routing to EXPECTED modules (spec §19 gradient tests) — tiny
stand-ins for the 4B model so the checks run on CPU in seconds."""
import re

import pytest
import torch
import torch.nn as nn

from factroute.models.lora import LM_LORA_TARGET_REGEX, assert_vision_frozen
from factroute.models.fact_head import FactHead, masked_classification_loss
from factroute.losses.report_loss import report_loss


def test_lora_regex_excludes_vision_tower():
    lm = "base_model.model.model.language_model.layers.0.self_attn.q_proj"
    vis = "base_model.model.model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj"
    assert re.match(LM_LORA_TARGET_REGEX, lm)
    assert not re.match(LM_LORA_TARGET_REGEX, vis)


def test_assert_vision_frozen_catches():
    m = nn.Module()
    m.vision_tower = nn.Linear(4, 4)
    m.vision_tower.weight.requires_grad_(True)
    with pytest.raises(AssertionError):
        assert_vision_frozen(m)


def test_ce_flows_to_lora_like_params():
    torch.manual_seed(0)
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm = nn.Embedding(20, 8)
            self.head = nn.Linear(8, 20)

        def forward(self, ids):
            return self.head(self.lm(ids))
    m = Tiny()
    ids = torch.tensor([[1, 2, 3, 4]])
    labels = torch.tensor([[-100, -100, 3, 5]])
    loss = report_loss(m(ids), labels)
    loss.backward()
    assert m.lm.weight.grad is not None and m.head.weight.grad is not None
    g = m.lm.weight.grad
    assert g[1].abs().sum() == 0 and g[3].abs().sum() > 0   # masked ids untouched


def test_fact_head_grad_only_through_loss():
    head = FactHead(8)
    feats = torch.randn(3, 8, requires_grad=True)
    logits = head(feats)
    labels = torch.zeros(3, 14, dtype=torch.long)
    mask = torch.zeros(3, 14, dtype=torch.bool)
    mask[1, 2] = True
    loss, n = masked_classification_loss(logits, labels, mask)
    loss.backward()
    assert n == 1 and feats.grad is not None
    assert feats.grad[0].abs().sum() == 0       # unsupervised rows untouched


def test_no_nan_bf16_like():
    x = torch.randn(4, 8).bfloat16()
    head = FactHead(8).bfloat16()
    logits = head(x)
    labels = torch.zeros(4, 14, dtype=torch.long)
    mask = torch.ones(4, 14, dtype=torch.bool)
    loss, _ = masked_classification_loss(logits.float(), labels, mask)
    assert torch.isfinite(loss)
