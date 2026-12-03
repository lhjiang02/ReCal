import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, CFG, read, write, sha, upstream


def export_cases(folder, dataset, rows, partition, reader):

    from src.raw_data import is_train

    fixed = read(ROOT / "configs/figure_cases.json")[dataset]
    by_id = {int(r["image_id"]): r for r in rows}
    seen = set(partition["seen_classes"])

    def photo(identity, class_id, split, target):
        row = by_id[int(identity)]
        if row["class_id"] != class_id or is_train(row, dataset):
            raise ValueError(f"Image identity does not match: {identity}")
        if (class_id in seen) != (split == "seen_test"):
            raise ValueError("Class partition does not match")
        target.parent.mkdir(parents=True, exist_ok=True)
        reader(row).save(target)

    contributions = []
    for c in fixed["contributions"]:
        thumbnail = f"images/{c['image_id']:06d}.png"
        photo(c["image_id"], c["true_class_id"], c["split"], folder / thumbnail)
        contributions.append({**c, "thumbnail": thumbnail})
    write(folder / "contribution_cases.json", contributions)
    profile = fixed["class_profile"]
    images = []
    for identity in profile["image_ids"]:
        thumbnail = f"images/{identity:06d}.png"
        photo(
            identity,
            profile["class_id"],
            profile["split"],
            folder / "class_case" / thumbnail,
        )
        images.append(dict(image_id=identity, thumbnail=thumbnail))
    write(
        folder / "class_case/class_explanations.json",
        {
            "cases": [
                {k: profile[k] for k in ["class_id", "class_name", "split"]}
                | {"images": images}
            ]
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=list(CFG["datasets"]), required=True)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--backbone", choices=["RN50", "ViT-B/32", "ViT-L/14"], default="RN50"
    )
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.backbone != "RN50" and args.dataset != "imagenet100":
        p.error("ViT backbones are supported only for ImageNet-100 experiments")
    if args.output.exists():
        raise FileExistsError(
            "Output directory already exists; use a new directory: " + str(args.output)
        )
    import torch
    import numpy as np
    import torch.nn.functional as F
    from src import raw_data, text_bank
    from src.images import Reader
    from src.augmentation import augmented, reliability

    classes, concepts = raw_data.names(args.dataset)
    partition = read(ROOT / "configs/class_splits.json")[args.dataset]
    print("Checking and indexing raw images...", flush=True)
    rows = raw_data.index(args.dataset, args.raw_root)
    selected = raw_data.split_indices(rows, args.dataset, partition)
    cfg = CFG["datasets"][args.dataset]
    if len(selected["seen_train"]) != cfg["train_images"]:
        raise ValueError("Unexpected number of seen_train images")
    anchors = read(ROOT / "configs/anchors.json")[args.dataset]
    if (
        len(set(anchors)) != 512
        or min(anchors) < 0
        or max(anchors) >= cfg["train_images"]
    ):
        raise ValueError("Fixed anchor indices are out of range or contain duplicates")
    if len(classes) != cfg["classes"] or len(concepts) != cfg["concepts"]:
        raise ValueError("Unexpected number of classes or concepts")
    args.output.mkdir(parents=True)
    write(args.output / "image_rows.json", rows)
    u = upstream()
    u.set_seed(1234)
    if args.backbone != "RN50":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
    model, preprocess, tokenizer = u.load_backbone(args.backbone, args.device)
    model.eval()
    reader = Reader(args.dataset, args.raw_root)
    dimension = {"RN50": 1024, "ViT-B/32": 512, "ViT-L/14": 768}[args.backbone]
    batch = 128 if args.backbone == "RN50" else 32
    # Preserve original full native row encoding order, then filter class subsets.
    features = torch.empty((len(rows), dimension), dtype=torch.float32)
    for start in range(0, len(rows), batch):
        pixels = torch.stack(
            [preprocess(reader(r)) for r in rows[start : start + batch]]
        ).to(args.device)
        with torch.inference_mode():
            part = F.normalize(model.encode_image(pixels).float(), dim=1).cpu()
        if (
            part.shape != (min(batch, len(rows) - start), dimension)
            or not torch.isfinite(part).all()
        ):
            raise ValueError(
                "Encoded features have an invalid shape or contain nonfinite values"
            )
        features[start : start + len(part)] = part
        print(
            "Encoding images", min(start + batch, len(rows)), "/", len(rows), flush=True
        )
    data = dict(
        names=concepts,
        class_names=classes,
        class_split=partition,
        anchor_indices=torch.tensor(anchors),
    )
    for split, indices in selected.items():
        data[split] = features[indices]
        data[split + "_ids"] = torch.tensor(
            [rows[i]["class_id"] for i in indices], dtype=torch.long
        )
        data[split + "_image_ids"] = torch.tensor(
            [rows[i]["image_id"] for i in indices], dtype=torch.long
        )
    del features
    print("Encoding class and concept text...", flush=True)
    data["phi"], data["texts"] = text_bank.encode(
        u, model, tokenizer, data, args.dataset, args.backbone, args.device
    )
    anchor_rows = [rows[selected["seen_train"][i]] for i in anchors]
    views = [[], [], []]
    batch = 32 if args.backbone == "RN50" else 16
    for start in range(0, len(anchors), batch):
        tensors = [[], [], []]
        for row in anchor_rows[start : start + batch]:
            image = reader(row)
            tensors[0].append(preprocess(image))
            for view in range(2):
                tensors[view + 1].append(
                    preprocess(augmented(image.copy(), row["image_id"], view))
                )
        with torch.inference_mode():
            for i in range(3):
                views[i].append(
                    F.normalize(
                        model.encode_image(
                            torch.stack(tensors[i]).to(args.device)
                        ).float(),
                        dim=1,
                    ).cpu()
                )
        print(
            "Encoding stability anchors",
            min(start + batch, len(anchors)),
            "/ 512",
            flush=True,
        )
    encoded = [torch.cat(v) for v in views]
    canonical = F.normalize(data["seen_train"].float(), dim=1)[anchors]
    if float(F.cosine_similarity(encoded[0], canonical, dim=1).min()) < 0.9999:
        raise ValueError("Re-encoded anchor images do not match the cached features")
    phi = data["phi"].to(args.device)
    with torch.inference_mode():
        responses = [(v.to(args.device) @ phi.T).cpu().numpy() for v in encoded[1:]]
        teacher = (canonical.to(args.device) @ phi.T).cpu().numpy()
    rho, weights, valid = reliability(responses[0], responses[1], teacher)
    data["weights"] = torch.from_numpy(weights)
    torch.save(data, args.output / "inputs.pt")
    np.savez_compressed(
        args.output / "stability_source.npz",
        first=responses[0],
        second=responses[1],
        teacher=teacher,
        weights=weights,
        reliability=rho,
        valid=valid,
        anchor_indices=np.array(anchors),
        image_ids=np.array([r["image_id"] for r in anchor_rows]),
    )
    if args.backbone == "RN50":
        export_cases(args.output, args.dataset, rows, partition, reader)
    if args.dataset == "cub":
        shutil.copy2(
            ROOT / "configs/cub_attribute_mapping.csv",
            args.output / "attribute_mapping.csv",
        )
    files = {
        f.relative_to(args.output).as_posix(): sha(f)
        for f in args.output.rglob("*")
        if f.is_file()
    }
    write(
        args.output / "manifest.json",
        dict(
            dataset=args.dataset,
            backbone=args.backbone,
            seed=1234,
            alpha=1,
            raw_root=str(args.raw_root),
            torch=torch.__version__,
            preprocess=repr(preprocess),
            class_split_seed=42,
            anchors="bundled fixed seen-training row indices",
            config_files={
                f.relative_to(ROOT).as_posix(): sha(f)
                for f in (ROOT / "configs").glob("*")
                if f.is_file()
            },
            files=files,
        ),
    )
    print("Cache generated:", args.output, flush=True)


if __name__ == "__main__":
    main()
