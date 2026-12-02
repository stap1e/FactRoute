"""Shared-backbone image–fact alignment (B3, task D of the task document).

v1 had no text side: the alignment loss consumed `txt_emb` that nothing
produced. Here BOTH sides come from the same language model (no external text
encoder):

  text side    a FIXED vocabulary of 42 canonical statements, one per
               (observation, polarity): "Findings: <finding> is <present|absent|
               uncertain>." — no image, no study text, no gold answer of any
               particular study
  image side   the image-only prompt (no question, no fact): the mean-pooled
               last hidden state over the image tokens

Both embeddings are L2-normalised and compared with InfoNCE over a group of
studies. The truth of every statement for every image of the group is known
from the label sources (data.label_semantics), which makes the contrastive
objective eligibility-aware:

  statement matches the study's eligible polarity          POSITIVE
  study's polarity is definite and different                 NEGATIVE
  study's polarity is uncertain / unknown                    FORBIDDEN — never a
  negative: a hedged or unmentioned finding does not make a statement false

A definite POSITIVE label does provide negatives (the contradicting statement
is false), so a split without explicit negatives (IU X-ray) still trains; only
studies with no definite label at all contribute nothing, and a group without
a usable negative is dropped (B3 is then BLOCKED for that split).

An alignment item is a GROUP of studies (one forward per image, one per
statement): in-batch negatives need several images, while mixed-stream training
runs with batch size 1.
"""
from .. import constants as C
from . import label_semantics as LS
from .claim_text import bare_subject

TASK = "align"
KIND = "align"
POLARITY_WORD = {LS.POSITIVE: "present", LS.NEGATIVE: "absent", LS.UNCERTAIN: "uncertain"}
STATEMENT_POLARITIES = (LS.POSITIVE, LS.NEGATIVE, LS.UNCERTAIN)


def fact_statement(entity, polarity):
    return f"Findings: {bare_subject(entity)} is {POLARITY_WORD[polarity]}."


def statement_vocabulary():
    """The 42 canonical statements in a fixed order [(entity, polarity, text)]."""
    return [(entity, pol, fact_statement(entity, pol))
            for entity in C.CONDITIONS for pol in STATEMENT_POLARITIES]


VOCAB = statement_vocabulary()
TRUE, FALSE, UNKNOWN = 1, 0, -1


def statement_truth(label, statement_polarity):
    """TRUE / FALSE / UNKNOWN of statement (label.entity, statement_polarity)
    for one label cell (rules in the module docstring)."""
    if label.polarity == statement_polarity:
        return TRUE
    definite = (LS.POSITIVE, LS.NEGATIVE)
    if label.polarity in definite and statement_polarity in definite:
        return FALSE
    return UNKNOWN


def truth_row(entry):
    """Truth of the 42 vocabulary statements for one study."""
    cells = {l.entity: l for l in LS.labelled_cells(entry)}
    return [statement_truth(cells[entity], pol) for entity, pol, _ in VOCAB]


def align_items(entries, group_size=4):
    """Groups of consecutive studies (sorted by id) -> alignment items.

    A group is kept only if some image has at least one positive AND one
    negative statement, i.e. the contrastive loss has something to learn from.
    """
    group_size = max(2, int(group_size))
    out = []
    for split in sorted({e.split for e in entries}):            # a group never spans splits
        pool = sorted((e for e in entries if e.split == split), key=lambda e: e.study_id)
        for i in range(0, len(pool), group_size):
            group = pool[i:i + group_size]
            truth = [truth_row(e) for e in group]
            usable = sum(TRUE in row and FALSE in row for row in truth)
            if usable == 0:
                continue
            out.append({"task": TASK, "kind": KIND, "dataset": group[0].dataset,
                        "split": split, "study_id": group[0].study_id,
                        "study_ids": [e.study_id for e in group],
                        "patient_ids": [e.patient_id for e in group],
                        "image_paths_list": [list(e.image_paths) for e in group],
                        "truth": truth, "n_usable_rows": usable,
                        "n_positive": sum(r.count(TRUE) for r in truth),
                        "n_negative": sum(r.count(FALSE) for r in truth)})
    return out


def image_units(item):
    return sum(len(p) for p in item["image_paths_list"])


__all__ = ["TASK", "KIND", "STATEMENT_POLARITIES", "VOCAB", "TRUE", "FALSE", "UNKNOWN",
           "fact_statement", "statement_vocabulary", "statement_truth", "truth_row",
           "align_items", "image_units"]
