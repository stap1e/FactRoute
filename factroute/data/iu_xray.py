"""IU X-Ray source loader: Chen annotation -> ManifestEntry list."""
import os

from .manifests import load_chen_annotation


def load_source(root, annotation_file="annotation.json", image_root="images"):
    return load_chen_annotation(
        os.path.join(root, annotation_file), os.path.join(root, image_root), "iu_xray")
