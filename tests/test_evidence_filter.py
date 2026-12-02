"""Evidence-aware report supervision — M2 (task E): sentence classification, the
five arms, budget matching, reproducibility, the blocked masking arm, the
weighted report loss and its path through the collator and the Trainer."""
import pytest
import torch

from conftest import make_entry, SimpleNamespace, FakeProcessor, FakeTokenizer
from factroute import constants as C
from factroute.data import evidence_filter as EF
from factroute.data.collator import TaskCollator
from factroute.losses.report_loss import report_loss, weighted_report_loss
from factroute.training.trainer import Trainer

TEXT = ("Lungs are clear.\n Unchanged since the prior examination. Pneumonia has improved compared "
        "to the prior study. There is a small\n pleural effusion. No pneumothorax.")
TEXT_HISTORY = "Known pneumonia. History of congestive heart failure."


def entry(text=TEXT, study="s1"):
    return make_entry(study=study, labels={"no_finding": 0.0},
                      report={"findings": text, "impression": ""})


class OffsetTokenizer(FakeTokenizer):
    """Character tokens WITH offsets and decode (what arm E needs)."""

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False, **kw):
        ids = [ord(ch) % 1000 + 10 for ch in text]
        if add_special_tokens:
            ids = [1] + ids
        if return_offsets_mapping:
            offsets = [(-1, -1)] if add_special_tokens else []
            offsets += [(i, i + 1) for i in range(len(text))]
            return {"input_ids": ids, "offset_mapping": offsets}
        return SimpleNamespace(input_ids=ids)

    def decode(self, ids, **kw):
        return "".join(_back(int(i)) for i in ids)


def _back(i):
    return next(ch for ch in map(chr, range(32, 127)) if ord(ch) % 1000 + 10 == i)


def test_sentences_are_classified_by_the_evidence_their_facts_need():
    recs = {r["text"]: (r["class"], r["cue"]) for r in EF.analyse_sentences(TEXT)}
    assert recs == {
        "Lungs are clear.": ("no_fact", "unknown"),
        "Unchanged since the prior examination.": ("comparison_only", "prior_image"),
        "Pneumonia has improved compared to the prior study.": ("mixed", "prior_image"),
        "There is a small pleural effusion.": ("available_or_unknown", "unknown"),
        "No pneumothorax.": ("available_or_unknown", "unknown")}
    # the finding claim of a mixed sentence is available; only the comparison needs the prior
    mixed = EF.analyse_sentences(TEXT)[2]
    assert mixed["facts"][0]["condition"] == "pneumonia" and mixed["facts"][0]["required_evidence"] == "prior_image"
    hist = {r["text"]: r["class"] for r in EF.analyse_sentences(TEXT_HISTORY)}
    assert hist == {"Known pneumonia.": "mixed",
                    "History of congestive heart failure.": "comparison_only"}


def test_arm_a_keeps_everything_and_only_normalises_whitespace():
    raw = EF.transform(entry(), "A_raw")
    assert raw["target_text"] == TEXT and raw["n_removed"] == 0
    full = EF.transform(entry(), "A_original")
    assert full["target_text"] == " ".join(TEXT.split()) and "\n" not in full["target_text"]
    assert full["original_id"] == "s1:findings" and full["transformed_id"] == "s1:findings:A_original"
    with pytest.raises(ValueError):
        EF.transform(entry(), "Z")


def test_arm_b_removes_only_comparison_sentences_and_never_a_finding():
    """A whole-sentence rule on unavailable evidence dropped available findings on
    real data (826 present support-device mentions in 4,000 reports): mixed
    sentences are therefore kept, and only comparison-only sentences go."""
    rec = EF.transform(entry(), "B")
    assert rec["n_removed"] == 1 and rec["n_retained"] == 4
    assert rec["removed"][0]["text"] == "Unchanged since the prior examination."
    assert rec["removed"][0]["class"] == "comparison_only" and rec["removed"][0]["facts"] == []
    assert "Pneumonia has improved compared to the prior study." in rec["target_text"]   # kept
    assert "Unchanged since the prior examination." not in rec["target_text"]
    assert rec["present_mentions_removed"] == {}                             # no finding lost
    assert rec["disease_distribution"] == {"before": {"pneumonia": 1, "pleural_effusion": 1},
                                           "after": {"pneumonia": 1, "pleural_effusion": 1}}
    assert rec["mixed_sentences_kept"] == ["Pneumonia has improved compared to the prior study."]
    assert rec["filtering_reasons"] == ["prior_image:unavailable"]
    assert rec["evidence_provenance"] == [{"sentence_index": 1, "cue": "prior_image",
                                           "class": "comparison_only"}]
    assert rec["removed_tokens"] == 5 and rec["retained_tokens"] == 19
    assert rec["transformed_id"] == "s1:findings:B" and rec["parser_version"]
    nothing = EF.transform(entry("There is a pneumonia. No pneumothorax."), "B")
    assert nothing["n_removed"] == 0 and nothing["target_text"] == "There is a pneumonia. No pneumothorax."


def test_arm_c_matches_the_budget_of_arm_b_and_is_reproducible():
    a, b = EF.transform(entry(), "C", seed=7), EF.transform(entry(), "C", seed=7)
    assert a["removed"] == b["removed"] and a["n_removed"] == 1          # budget of arm B
    assert a["removed"][0]["facts"]                                      # a FACT-BEARING sentence
    picks = {tuple(r["text"] for r in EF.transform(entry(), "C", seed=s)["removed"]) for s in range(12)}
    assert len(picks) > 1                                                 # random, over seeds
    assert all(r["facts"] for p in picks for r in EF.transform(entry(), "C", seed=0)["removed"])
    assert "removes facts" in EF.transform(entry(), "C")["flags"][0]
    quiet = EF.transform(entry("Lungs are clear."), "C")
    assert quiet["n_removed"] == 0                                        # nothing to match


def test_arm_d_drops_prior_comparisons_only():
    text = "Unchanged since the prior study. History of congestive heart failure. Known pneumonia."
    b, d = EF.transform(entry(text), "B"), EF.transform(entry(text), "D")
    assert b["n_removed"] == 2 and d["n_removed"] == 1
    assert [r["text"] for r in d["removed"]] == ["Unchanged since the prior study."]
    assert "Known pneumonia." in d["target_text"] and "Known pneumonia." in b["target_text"]
    assert d["present_mentions_removed"] == {}


def test_arm_e_is_blocked_without_an_explicit_opt_in():
    with pytest.raises(RuntimeError, match="BLOCKED"):
        EF.transform(entry(), "E")
    rec = EF.transform(entry(), "E", tokenizer=OffsetTokenizer(), allow_unaudited_spans=True)
    assert rec["target_text"] == TEXT                                     # the text stays
    masked = "".join(ch for ch, w in zip(TEXT, rec["loss_weights"]) if w == 0.0)
    assert masked == "Unchanged since the prior examination."
    assert len(rec["loss_weights"]) == len(TEXT) and rec["loss_weights"].count(0.0) == len(masked)
    assert rec["flags"] == ["masked text remains visible to later teacher-forced tokens"]
    with pytest.raises(RuntimeError, match="offset mapping"):
        EF.transform(entry(), "E", tokenizer=FakeTokenizer(), allow_unaudited_spans=True)
    with pytest.raises(RuntimeError, match="not found"):
        EF.token_weights(TEXT, ["not in the text"], OffsetTokenizer())


def test_apply_report_source_rewrites_targets_and_keeps_an_audit():
    from factroute.data.pair_builder import build_instances
    inst = build_instances([entry(study="s1"), entry(study="s2")], "report_sft")
    out, audit = EF.apply_report_source(inst, {"arm": "B"},
                                       {"s1": entry(), "s2": entry(study="s2")}, seed=1)
    assert "Unchanged since the prior examination." not in out[0]["reference"]
    assert "Pneumonia has improved" in out[0]["reference"]            # mixed sentence preserved
    assert out[0]["transformed_id"] == "s1:findings:B"
    assert len(audit) == 2 and audit[0]["removed"]
    s = EF.summarize_audit(audit)
    assert s["n_studies"] == 2 and s["n_removed_sentences"] == 2 and s["studies_with_removal"] == 2
    assert s["present_mentions_dropped"] == {} and s["n_mixed_sentences_kept"] == 2
    masked, audit = EF.apply_report_source(inst, {"arm": "E"},
                                           {"s1": entry(), "s2": entry(study="s2")},
                                           tokenizer=OffsetTokenizer(), allow_unaudited_spans=True)
    assert "target_weights" in masked[0] and 0.0 in masked[0]["target_weights"]
    masked_chars = len("Unchanged since the prior examination.")
    assert all(m["target_weights"].count(0.0) == masked_chars for m in masked)   # both studies


# ------------------------------------------------- weighted loss through the stack
def test_weighted_report_loss_is_the_documented_normalisation():
    torch.manual_seed(0)
    logits = torch.randn(2, 7, 11)
    labels = torch.tensor([[-100, -100, 3, 4, 5, -100, -100], [-100, 1, 2, 5, 6, -100, -100]])
    ones = (labels != -100).float()
    assert torch.isclose(weighted_report_loss(logits, labels, ones), report_loss(logits, labels))
    weights = ones.clone()
    weights[0, 4] = 0.0                                   # mask one target token
    masked_labels = labels.masked_fill(weights == 0.0, -100)
    assert torch.isclose(weighted_report_loss(logits, labels, weights),
                         report_loss(logits, masked_labels))
    with pytest.raises(ValueError):
        weighted_report_loss(logits, labels, torch.zeros_like(ones))
    with pytest.raises(ValueError):
        weighted_report_loss(logits, labels, ones[:, :4])


def test_collator_aligns_target_weights_and_trainer_uses_them(tmp_path):
    class TerminatedProcessor(FakeProcessor):
        """Like the real template, the assistant turn ends with a terminator
        ("<end>") that is not part of the target text."""

        def apply_chat_template(self, messages, add_generation_prompt, tokenize=False):
            text = super().apply_chat_template(messages, add_generation_prompt, tokenize)
            return text + ("" if add_generation_prompt else "~~")

    proc = TerminatedProcessor()
    collator = TaskCollator(proc, 64)
    target = "There is a pleural effusion."
    inst = {"task": "report_sft", "study_id": "s1", "instruction": "Write the findings.",
            "image_paths": [], "target_text": target, "reference": target,
            "target_weights": [1.0] * 10 + [0.0] * (len(target) - 10)}
    batch = collator([inst])
    w, labels = batch["loss_weights"][0], batch["labels"][0]
    assert w.shape == labels.shape and "loss_weights" in batch
    supervised = (labels != -100).nonzero().flatten().tolist()
    assert w[:supervised[0]].sum() == 0.0                    # prompt: weight 0
    assert w[supervised].tolist() == [0.0] + inst["target_weights"] + [1.0, 1.0]
    assert int((w[supervised] == 0.0).sum()) == 1 + len(target) - 10  # separator + masked tokens
    plain = collator([{k: v for k, v in inst.items() if k != "target_weights"}])
    assert "loss_weights" not in plain
    with pytest.raises(ValueError, match="target weights for"):
        collator([{**inst, "target_weights": [1.0, 0.0]}])
    with pytest.raises(ValueError, match="every instance"):
        collator([inst, {k: v for k, v in inst.items() if k != "target_weights"}])

    class LogitsBackbone:
        device_name = "cpu"

        def __init__(self, logits):
            self.logits, self.calls, self.model = logits, [], torch.nn.Linear(1, 1)

        def forward_report(self, batch):
            self.calls.append("loss_weights" in batch)
            return SimpleNamespace(loss=torch.tensor(9.0), logits=self.logits)

    torch.manual_seed(0)
    vocab = int(batch["labels"].max()) + 1                 # every supervised id is in range
    logits = torch.randn(1, batch["input_ids"].shape[1], vocab, requires_grad=True)
    bb = LogitsBackbone(logits)
    cfg = {"learning_rate": 0.01, "epochs": 1, "per_device_batch_size": 1,
           "gradient_accumulation_steps": 1, "num_workers": 0, "save_every_steps": 0}
    trainer = Trainer(bb, collator, [inst], str(tmp_path / "run"), cfg)
    want = weighted_report_loss(logits, batch["labels"], batch["loss_weights"])
    assert torch.isclose(trainer._forward_loss(batch), want)   # NOT the model's own loss (9.0)
    assert trainer._forward_loss(plain).item() == 9.0 and bb.calls == [True, False]
