"""MIMIC-CXR source loader: Chen annotation -> ManifestEntry list.

Uses the official split as shipped in the annotation (patient-disjoint by
construction — re-verified by manifests.audit_splits at build time).
"""
import os

from .manifests import load_chen_annotation


def load_source(root, annotation_file="annotation.json", image_root="mimic_cxr_jpg"):
    return load_chen_annotation(
        os.path.join(root, annotation_file), os.path.join(root, image_root), "mimic_cxr")
