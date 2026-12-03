import json, hashlib, importlib.util, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/paper_seed1234.json").read_text())


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def write(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2), encoding="utf-8")


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def upstream():
    p = ROOT / "third_party/ezpc"
    sys.path.insert(0, str(p))
    spec = importlib.util.spec_from_file_location(
        "_recal_upstream_train", p / "train.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cache(folder):
    import torch

    folder = Path(folder)
    manifest = read(folder / "manifest.json")
    if manifest["seed"] != 1234 or manifest["alpha"] != 1:
        raise ValueError("Only caches with seed=1234 and alpha=1 are supported")
    for n, h in manifest["files"].items():
        if sha(folder / n) != h:
            raise ValueError("Cache file has changed: " + n)
    data = torch.load(folder / "inputs.pt", map_location="cpu", weights_only=True)
    cfg = CFG["datasets"][manifest["dataset"]]
    k = cfg["classes"]
    m = cfg["concepts"]
    if (
        data["phi"].shape[0] != m
        or data["texts"].shape[0] != k
        or len(data["names"]) != m
    ):
        raise ValueError("Vocabulary or class dimensions do not match")
    seen = set(map(int, data["class_split"]["seen_classes"]))
    unseen = set(map(int, data["class_split"]["unseen_classes"]))
    if seen & unseen or seen | unseen != set(range(k)) or len(seen) != k * 4 // 5:
        raise ValueError("Class partition does not match")
    for split in ["seen_train", "seen_test", "unseen_test"]:
        if len(data[split]) != len(data[split + "_ids"]) or len(data[split]) != len(
            data[split + "_image_ids"]
        ):
            raise ValueError("Image identity and embedding counts do not match")
        if not set(data[split + "_ids"].tolist()) <= (
            unseen if split == "unseen_test" else seen
        ):
            raise ValueError("Class leakage detected")
    if set(data["seen_train_image_ids"].tolist()) & (
        set(data["seen_test_image_ids"].tolist())
        | set(data["unseen_test_image_ids"].tolist())
    ):
        raise ValueError("Training and test image identities overlap")
    return data, manifest


def resolve_checkpoints(cache_path, explicit=None):
    manifest = read(Path(cache_path) / "manifest.json")
    suffix = {"RN50": "", "ViT-B/32": "_vit_b32", "ViT-L/14": "_vit_l14"}[
        manifest["backbone"]
    ]
    folder = (
        Path(explicit)
        if explicit
        else ROOT / "checkpoints" / (manifest["dataset"] + suffix)
    )
    config = read(folder / "config.json")
    if (
        config["seed"] != 1234
        or config["alpha"] != 1
        or config["input_manifest_sha256"] != sha(Path(cache_path) / "manifest.json")
    ):
        raise ValueError(
            "Checkpoint does not match the current cache or seed=1234 configuration"
        )
    return folder
