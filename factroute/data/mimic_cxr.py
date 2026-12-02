"""MIMIC-CXR source loader: Chen annotation -> ManifestEntry list.

Uses the split as shipped in the annotation, never re-splits, and re-verifies
patient-level disjointness at build time (manifests.audit_splits).

Explicit-negative source (task A): when `official_dir` holds the official
`mimic-cxr-2.0.0-chexpert.csv`, every study's row (0.0 = negated mention, blank
= no polarity) is joined in as ManifestEntry.explicit_labels, so a stored 0.0
can be resolved into a clinical negative or a masked cell. Without the table the
stored 0.0 stays unresolved (data.label_semantics masks the cell).
"""
import os

from . import label_sources as LS
from .manifests import load_chen_annotation


def load_source(root, annotation_file="annotation.json", image_root="mimic_cxr_jpg",
                official_dir=None):
    explicit, source = None, None
    if official_dir:
        path = os.path.join(official_dir, LS.CHEXPERT_FILE)
        if os.path.exists(path):
            explicit = LS.load_official_chexpert(path)
            source = {"name": LS.CHEXPERT_FILE, "sha1": LS.file_sha1(path),
                      "semantics": {"1.0": "positive", "0.0": "negated mention",
                                    "-1.0": "uncertain", "null": "no polarity"}}
    return load_chen_annotation(
        os.path.join(root, annotation_file), os.path.join(root, image_root), "mimic_cxr",
        explicit_labels=explicit, label_source=source)
