import hashlib
import json
import pickle
import re
from collections import Counter
from pathlib import Path
import numpy as np
from src.common import ROOT, read, sha

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CIFAR_MD5 = {
    "train": "16019d7e3df5f24257cddd939b257f8d",
    "test": "f0ef6b0ae62326f3e7ffdfab6717acfc",
    "meta": "7973b15100ade9c7d40fb424638fde48",
}


def names(dataset):
    file = {
        "cub": "cub_concepts.txt",
        "imagenet100": "imagenet_concepts.txt",
        "cifar100": "cifar100_concepts.txt",
    }[dataset]
    concepts = sorted(
        set((ROOT / "configs" / file).read_text(encoding="utf-8").splitlines())
    )
    if dataset == "imagenet100":
        classes = [
            v.split(",")[0]
            for v in read(ROOT / "configs/imagenet100_labels.json").values()
        ]
    else:
        file = {"cub": "cub_classes.txt", "cifar100": "cifar100_classes.txt"}[dataset]
        classes = (ROOT / "configs" / file).read_text(encoding="utf-8").splitlines()
    return classes, concepts


def cub_rows(root):
    def pairs(name):
        return dict(
            line.split(maxsplit=1)
            for line in (root / name).read_text(encoding="utf-8-sig").splitlines()
        )

    paths, labels, flags = [
        pairs(n)
        for n in ["images.txt", "image_class_labels.txt", "train_test_split.txt"]
    ]
    if set(paths) != set(labels) or set(paths) != set(flags):
        raise ValueError("Inconsistent native CUB image IDs")
    result = []
    for key in sorted(paths, key=int):
        cid = int(labels[key]) - 1
        flag = int(flags[key])
        relative = paths[key]
        if (
            not 0 <= cid < 200
            or flag not in (0, 1)
            or int(relative.split(".")[0]) - 1 != cid
        ):
            raise ValueError("Invalid CUB class or split")
        path = root / "images" / relative
        if (
            Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or not path.is_file()
        ):
            raise ValueError("Invalid CUB image path: " + str(path))
        result.append(
            dict(
                image_id=int(key),
                path=relative,
                class_id=cid,
                original_train=bool(flag),
                image_sha256=sha(path),
            )
        )
    if len(result) != 11788 or sum(r["original_train"] for r in result) != 5994:
        raise ValueError(
            "The complete official CUB dataset is required: 11,788 images, including 5,994 training images"
        )
    return result


def imagenet_rows(root):
    labels = read(ROOT / "configs/imagenet100_labels.json")
    class_ids = {v: i for i, v in enumerate(labels)}
    rows = []
    logical = set()
    for shard in sorted(root.iterdir()):
        if not shard.is_dir():
            continue
        phase = next(
            (
                s
                for s in ["train", "val"]
                if shard.name.lower() == s or shard.name.lower().startswith(s + ".")
            ),
            None,
        )
        if phase is None:
            continue
        for path in shard.rglob("*"):
            if (
                not path.is_file()
                or path.suffix.lower() not in EXTENSIONS
                or path.name.startswith("._")
                or "__MACOSX" in path.parts
            ):
                continue
            rel = path.relative_to(root)
            wnids = [p for p in rel.parts[:-1] if re.fullmatch(r"n\d{8}", p)]
            if len(wnids) != 1 or wnids[0] not in class_ids:
                raise ValueError("Invalid ImageNet-100 class directory: " + str(rel))
            wnid = wnids[0]
            key = (phase, wnid, path.name.casefold())
            if key in logical:
                raise ValueError("Duplicate native image identity: " + str(rel))
            logical.add(key)
            rows.append(
                dict(
                    path=rel.as_posix(),
                    split=phase,
                    wnid=wnid,
                    class_id=class_ids[wnid],
                    image_sha256=sha(path),
                )
            )
            if len(rows) % 10000 == 0:
                print("ImageNet-100 images indexed:", len(rows), flush=True)
    rows.sort(key=lambda r: (r["split"], r["class_id"], r["path"]))
    counts = Counter((r["split"], r["class_id"]) for r in rows)
    if len(rows) != 135000 or any(
        counts[(s, c)] != n
        for s, n in [("train", 1300), ("val", 50)]
        for c in range(100)
    ):
        raise ValueError(
            "Complete images for all 100 configured classes are required: 1,300 training and 50 validation images per class"
        )
    digest = hashlib.sha256()
    for i, r in enumerate(rows, 1):
        r["image_id"] = i
        digest.update(
            f"{i}:{r['split']}:{r['class_id']}:{r['image_sha256']}\n".encode()
        )
    expected = read(ROOT / "configs/imagenet100_identity.json")[
        "ordered_identity_sha256"
    ]
    if digest.hexdigest() != expected:
        raise ValueError(
            "ImageNet-100 image contents or ordering do not match. Preserve the original train*/val* shards and filenames of the public dataset."
        )
    return rows


def cifar_rows(root):
    root = root if root.name == "cifar-100-python" else root / "cifar-100-python"
    entries = {}
    for name, expected in CIFAR_MD5.items():
        payload = (root / name).read_bytes()
        if hashlib.md5(payload).hexdigest() != expected:
            raise ValueError("Official CIFAR file verification failed: " + name)
        entries[name] = pickle.loads(payload, encoding="latin1")
    classes, _ = names("cifar100")
    canonical = lambda s: " ".join(s.replace("_", " ").split()).casefold()
    if list(map(canonical, entries["meta"]["fine_label_names"])) != list(
        map(canonical, classes)
    ):
        raise ValueError("CIFAR fine-class ordering does not match")
    rows = []
    for phase, n in [("train", 50000), ("test", 10000)]:
        entry = entries[phase]
        if entry["data"].shape != (n, 3072) or len(entry["fine_labels"]) != n:
            raise ValueError("Invalid CIFAR row count")
        for index, (pixels, cid) in enumerate(zip(entry["data"], entry["fine_labels"])):
            rgb = np.ascontiguousarray(pixels.reshape(3, 32, 32).transpose(1, 2, 0))
            rows.append(
                dict(
                    image_id=len(rows) + 1,
                    split=phase,
                    source_file=phase,
                    source_index=index,
                    class_id=int(cid),
                    native_filename=entry["filenames"][index],
                    rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                )
            )
    return rows


def index(dataset, root):
    root = Path(root)
    return {"cub": cub_rows, "imagenet100": imagenet_rows, "cifar100": cifar_rows}[
        dataset
    ](root)


def is_train(row, dataset):
    return row["original_train"] if dataset == "cub" else row["split"] == "train"


def split_indices(rows, dataset, partition):
    seen = set(partition["seen_classes"])
    unseen = set(partition["unseen_classes"])
    return {
        "seen_train": [
            i
            for i, r in enumerate(rows)
            if is_train(r, dataset) and r["class_id"] in seen
        ],
        "seen_test": [
            i
            for i, r in enumerate(rows)
            if not is_train(r, dataset) and r["class_id"] in seen
        ],
        "unseen_test": [
            i
            for i, r in enumerate(rows)
            if not is_train(r, dataset) and r["class_id"] in unseen
        ],
    }
