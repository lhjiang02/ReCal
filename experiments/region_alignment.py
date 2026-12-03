import sys, argparse, csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import *
from src.region import patches_rn50, display_transform
from src.region_metrics import metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["metrics", "figure"], required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    import torch, numpy as np
    from PIL import Image
    from torchvision import transforms
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.images import Reader

    d, m = cache(a.cache)
    assert m["dataset"] == "cub" and m["backbone"] == "RN50"
    ck = resolve_checkpoints(a.cache, a.checkpoints)
    u = upstream()
    # upstream() loads the packaged train.py, which imports the packaged utils module.
    from utils import get_patch_embeddings_rn50

    u.set_seed(1234)
    model, preprocess, _ = u.load_backbone("RN50", a.device)
    model = model.eval()
    if a.mode == "figure":
        model = model.float()
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
    geom = transforms.Compose(preprocess.transforms[:2])
    reader = Reader("cub", a.raw_root)
    projections = {"CLIP": d["phi"].T.to(a.device)}
    for name, role in [("EZPC", "ezpc"), ("ReCal", "recal")]:
        projections[name] = torch.load(
            ck / f"{role}_A.pt", weights_only=True, map_location=a.device
        ).float()
    concepts = ["a blue-gray body", "a red face"]
    indices = [d["names"].index(c) for c in concepts]
    rows = [r for r in read(a.cache / "image_rows.json") if int(r["class_id"]) == 13]
    if len(rows) != 60:
        raise ValueError(
            "Image identities for all 60 Indigo Bunting images are required"
        )
    rows = (
        sorted(rows, key=lambda r: r["path"])
        if a.mode == "metrics"
        else [next(r for r in rows if int(r["image_id"]) == i) for i in [761, 772]]
    )
    a.output.mkdir(parents=True, exist_ok=True)
    records = []
    if a.mode == "figure":
        fig, axes = plt.subplots(2, 6, figsize=(16, 5))
        fig.subplots_adjust(wspace=0.025, hspace=0.025)
    for k, r in enumerate(rows):
        image = reader(r)
        pixels = preprocess(image).unsqueeze(0).to(a.device).float()
        if a.mode == "figure":
            patch, h, w, _ = patches_rn50(model, pixels)
        else:
            with torch.inference_mode():
                patch, h, w = get_patch_embeddings_rn50(
                    model, preprocess, image, a.device
                )
        if a.mode == "metrics":
            path = a.raw_root / "segmentations" / Path(r["path"]).with_suffix(".png")
            with Image.open(path) as im:
                mask = (
                    np.asarray(
                        geom(im.convert("L")).resize((w, h), Image.Resampling.NEAREST)
                    )
                    > 0
                )
        crop = geom(image)
        for col, (method, A) in enumerate(projections.items()):
            # Full vocabulary normalization and centering are performed before selecting concepts.
            with torch.inference_mode():
                value = patch @ A
                if a.mode == "figure":
                    heats = display_transform(value.cpu().numpy())[
                        :, indices
                    ].T.reshape(2, h, w)
                else:
                    value = value / (value.abs().amax(1, keepdim=True) + 1e-8)
                    value = value - value.mean(1, keepdim=True)
                    heats = (
                        torch.relu(value[:, indices]).T.reshape(2, h, w).cpu().numpy()
                    )
            for j, heat in enumerate(heats):
                if a.mode == "metrics":
                    records.append(
                        dict(
                            image_id=r["image_id"],
                            concept=concepts[j],
                            method=method,
                            **metrics(heat, mask),
                        )
                    )
                else:
                    ax = axes[j, k * 3 + col]
                    ax.imshow(crop)
                    im = ax.imshow(
                        heat,
                        cmap="jet",
                        alpha=0.5,
                        vmin=0,
                        vmax=1,
                        extent=(0, crop.width, crop.height, 0),
                        interpolation="bilinear",
                    )
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_visible(False)
                    if j == 1:
                        ax.set_xlabel(method, fontsize=14)
                    if col == 0 and k == 0:
                        ax.set_ylabel(
                            ("POS: " if j == 0 else "NEG: ") + concepts[j], fontsize=12
                        )
        print(a.mode, r["image_id"], flush=True)
    if a.mode == "figure":
        fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.015, pad=0.02)
        for ext in ["png", "pdf"]:
            fig.savefig(
                a.output / ("region_alignment." + ext),
                dpi=220,
                bbox_inches="tight",
                facecolor="white",
            )
        write(
            a.output / "region_alignment.json",
            dict(
                seed=1234,
                alpha=1,
                image_ids=[761, 772],
                concepts=concepts,
                scale=[0, 1],
            ),
        )
        plt.close(fig)
    else:
        summary = []
        for concept in concepts:
            for method in projections:
                selected = [
                    r
                    for r in records
                    if r["method"] == method and r["concept"] == concept
                ]
                row = dict(concept=concept, method=method, n=len(selected))
                for metric in [
                    "pointing_accuracy",
                    "inside_activation_ratio",
                    "iou10",
                    "iou20",
                ]:
                    values = np.array([r[metric] for r in selected], dtype=np.float32)
                    row[metric + " mean"] = float(values.mean())
                    row[metric + " std"] = float(values.std())
                summary.append(row)
        for filename, values in [
            ("region_metrics.csv", summary),
            ("region_per_image.csv", records),
        ]:
            with (a.output / filename).open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(values[0]))
                w.writeheader()
                w.writerows(values)
    print(a.output)


if __name__ == "__main__":
    main()
