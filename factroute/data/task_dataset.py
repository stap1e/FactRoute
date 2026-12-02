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


class StreamDataset(TaskDataset):
    """TaskDataset that also serves the non-token streams: a `rank_cf` item
    carries the image paths of BOTH sides of its pair (task F), an `align` item
    those of every study of its group (B3)."""

    def __getitem__(self, idx):
        inst = dict(self.instances[idx])
        if inst.get("kind") == "rank_cf":
            inst["images"] = []
            inst["pos_images"] = [self._load(self._abs(p)) for p in inst["pos_image_paths"]]
            inst["neg_images"] = [self._load(self._abs(p)) for p in inst["neg_image_paths"]]
            return inst
        if inst.get("kind") == "align":                   # a group of studies (B3)
            inst["images"] = []
            inst["images_list"] = [[self._load(self._abs(p)) for p in paths]
                                   for paths in inst["image_paths_list"]]
            return inst
        return super().__getitem__(idx)

    def _abs(self, path):
        return path if os.path.isabs(path) else os.path.join(self.image_root, path)
