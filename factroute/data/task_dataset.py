"""TaskDataset: torch Dataset over task instances (images loaded lazily)."""
import os

import torch
from PIL import Image
from torch.utils.data import Dataset


class TaskDataset(Dataset):
    def __init__(self, instances, image_root="", load_images=True):
        self.instances = instances
        self.image_root = image_root
        self.load_images = load_images

    def __len__(self):
        return len(self.instances)

    def _load(self, path):
        img = Image.open(path)
        return img.convert("RGB")

    def __getitem__(self, idx):
        inst = dict(self.instances[idx])
        if self.load_images and inst.get("image_paths"):
            paths = [os.path.join(self.image_root, p) if not os.path.isabs(p) else p
                     for p in inst["image_paths"]]
            inst["images"] = [self._load(p) for p in paths]
        else:
            inst["images"] = []
        return inst


def collate_ids(batch_of_lists, pad_value, max_len=None):
    """Right-pad a list of int lists -> (tensor, attention_mask)."""
    lens = [len(x) for x in batch_of_lists]
    width = max(lens) if max_len is None else min(max(max(lens), 1), max_len) \
        if max_len else max(lens)
    ids, att = [], []
    for x in batch_of_lists:
        x = x[:width] if len(x) > width else x
        ids.append(list(x) + [pad_value] * (width - len(x)))
        att.append([1] * len(x) + [0] * (width - len(x)))
    return torch.tensor(ids, dtype=torch.long), torch.tensor(att, dtype=torch.long)
