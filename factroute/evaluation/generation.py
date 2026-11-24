"""Batched report generation over task instances."""
import torch
from PIL import Image
import os


def _load_images(paths, image_root=""):
    out = []
    for p in paths:
        if not os.path.isabs(p):
            p = os.path.join(image_root, p)
        out.append(Image.open(p).convert("RGB"))
    return out


@torch.no_grad()
def generate_for_instances(backbone, instances, max_new_tokens=256,
                           do_sample=False, num_beams=1, postprocess=None,
                           image_root="", batch_size=4, log=print):
    """instances: report_sft-shaped dicts (instruction/reference/images).
    Returns list of {study_id, prediction, reference, n_images}."""
    results = []
    for i in range(0, len(instances), batch_size):
        chunk = instances[i:i + batch_size]
        batch = {
            "images": [_load_images(c["image_paths"], image_root) for c in chunk],
            "texts": [c["instruction"] for c in chunk],
        }
        preds = backbone.generate_report(batch, max_new_tokens=max_new_tokens,
                                         do_sample=do_sample, num_beams=num_beams,
                                         postprocess=postprocess)
        for c, p in zip(chunk, preds):
            results.append({"study_id": c["study_id"], "prediction": p,
                            "reference": c.get("reference", ""),
                            "n_images": len(c["image_paths"])})
        if (i // batch_size) % 10 == 0:
            log(f"[generate] {i + len(chunk)}/{len(instances)}")
    return results
