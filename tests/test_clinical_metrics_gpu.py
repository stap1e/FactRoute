"""CheXbert labeler with the REAL checkpoint (gpu tier): chunking the forward
does not change any status, on real reference reports and on long reports
built by concatenating them (the length of generated reports)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.utils.config import load_config, path_for, processed_dir, resolve_paths  # noqa: E402

CFG = resolve_paths(load_config("configs/datasets/mimic_cxr.yaml"))
ZOO = path_for(CFG, "ckpt_zoo_dir")


@pytest.mark.gpu
def test_label_statuses_invariant_to_batch_size():
    from factroute.data.manifests import load_manifest
    from factroute.evaluation.clinical_metrics import CheXbertLabeler
    if not os.path.isdir(os.path.join(ZOO, "bert-base-uncased")):
        pytest.skip("CheXbert / BERT checkpoint not on this host")
    val = load_manifest(processed_dir(CFG, "mimic_cxr"), "val")
    texts = [" ".join(v for v in e.report.values() if v) for e in val[:96]]
    # 24 long reports of up to 200 words: longer than the generated reports
    long_texts = [" ".join(" ".join(t.split()[:50]) for t in texts[i:i + 4]) for i in range(0, 96, 4)]
    lab = CheXbertLabeler(ZOO)
    long_texts = [t for t in long_texts if len(lab.model.tokenizer(t).input_ids) <= 480]
    assert len(long_texts) >= 12
    for reports in (texts, long_texts):
        lab.batch_size = len(reports)
        whole = lab.label(reports)
        for bs in (1, 7, 16, 32):
            lab.batch_size = bs
            assert (lab.label(reports) == whole).all(), f"statuses differ at batch size {bs}"
