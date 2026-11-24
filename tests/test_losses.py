"""Loss semantics (spec §9)."""
import pytest
import torch

from factroute.losses.report_loss import report_loss
from factroute.losses.fact_loss import fact_loss
from factroute.losses.alignment_loss import info_nce_loss
from factroute.losses.verification_loss import verification_loss
from factroute.losses.multitask_loss import multitask_loss
from factroute.constants import IGNORE_INDEX


def test_report_loss_ignores_masked():
    torch.manual_seed(0)
    logits = torch.randn(1, 6, 50)
    labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 3, 4, 5, IGNORE_INDEX]])
    l1 = report_loss(logits, labels)
    logits2 = logits.clone()
    logits2[:, :2] += 100.0            # corrupt masked positions
    l2 = report_loss(logits2, labels)
    assert torch.allclose(l1, l2)


def test_report_loss_all_masked_raises():
    with pytest.raises(ValueError):
        report_loss(torch.randn(1, 3, 5), torch.full((1, 3), IGNORE_INDEX))


def test_fact_loss_empty_mask_is_zero():
    logits = torch.randn(4, 14, 3)
    labels = torch.zeros(4, 14, dtype=torch.long)
    mask = torch.zeros(4, 14, dtype=torch.bool)
    loss, n = fact_loss(logits, labels, mask)
    assert n == 0 and float(loss) == 0.0


def test_fact_loss_mask_scope():
    logits = torch.zeros(2, 14, 3)
    logits[0, :, 0] = 5.0                       # predict present everywhere
    labels = torch.zeros(2, 14, dtype=torch.long)
    labels[0, 0] = 1                            # wrong on purpose (row 0 only)
    mask = torch.zeros(2, 14, dtype=torch.bool)
    mask[0, 0] = True
    loss, n = fact_loss(logits, labels, mask)
    assert n == 1 and float(loss) > 0


def test_info_nce_single_sample_no_fake_negatives():
    emb = torch.nn.functional.normalize(torch.randn(1, 8), dim=-1)
    loss, stats = info_nce_loss(emb, emb.clone())
    assert float(loss) == 0.0
    assert stats["effective_negative_count"] == 0
    assert "warning" in stats


def test_info_nce_same_study_not_negative():
    a = torch.nn.functional.normalize(torch.tensor([[1.0, 0], [1.0, 0],
                                                    [0, 1.0]]), dim=-1)
    b = torch.nn.functional.normalize(torch.tensor([[1.0, 0], [1.0, 0],
                                                    [0, 1.0]]), dim=-1)
    forbid = torch.zeros(3, 3, dtype=torch.bool)
    forbid[0, 1] = forbid[1, 0] = True          # same study
    pos = torch.eye(3, dtype=torch.bool)
    pos[0, 1] = pos[1, 0] = True                # multi-positive
    loss, stats = info_nce_loss(a, b, positive_mask=pos, forbid_mask=forbid)
    assert stats["effective_negative_count"] == 1


def test_verification_loss():
    logits = torch.tensor([[5.0, 0, 0], [0, 5.0, 0]])
    loss, n = verification_loss(logits, torch.tensor([0, 1]))
    assert n == 2 and float(loss) < 0.05


def test_multitask_requires_report():
    with pytest.raises(ValueError):
        multitask_loss({"fact": (torch.tensor(1.0), 4)}, {"fact": 1.0})


def test_multitask_weights():
    total, rep = multitask_loss(
        {"report": (torch.tensor(2.0), 10), "fact": (torch.tensor(1.0), 4)},
        {"report": 1.0, "fact": 0.5})
    assert abs(float(total) - 2.5) < 1e-6
    assert rep["fact"]["lambda"] == 0.5
