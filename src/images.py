import pickle, hashlib
from pathlib import Path
import numpy as np
from PIL import Image


class Reader:
    def __init__(self, dataset, root):
        self.dataset = dataset
        self.root = Path(root)
        self.entries = {}

    def __call__(self, row):
        if self.dataset == "cifar100":
            root = (
                self.root
                if self.root.name == "cifar-100-python"
                else self.root / "cifar-100-python"
            )
            phase = row["source_file"]
            if phase not in self.entries:
                with (root / phase).open("rb") as f:
                    self.entries[phase] = pickle.load(f, encoding="latin1")
            x = (
                self.entries[phase]["data"][row["source_index"]]
                .reshape(3, 32, 32)
                .transpose(1, 2, 0)
                .copy()
            )
            if (
                row.get("rgb_sha256")
                and hashlib.sha256(x.tobytes()).hexdigest() != row["rgb_sha256"]
            ):
                raise ValueError("CIFAR image identity does not match")
            return Image.fromarray(x)
        rel = row["path"]
        p = self.root / ("images" if self.dataset == "cub" else "") / rel
        if not p.exists():
            p = self.root / Path(rel).name
        if (
            row.get("image_sha256")
            and hashlib.sha256(p.read_bytes()).hexdigest() != row["image_sha256"]
        ):
            raise ValueError("Image hash does not match: " + str(p))
        with Image.open(p) as im:
            return im.convert("RGB").copy()
