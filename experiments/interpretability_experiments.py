import sys, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import *


def ranking(values, n=10):
    import numpy as np

    return np.argsort(-values, kind="stable")[:n]


def save(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight", facecolor="white")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--figure", choices=["retrieval", "contributions", "classes"], required=True
    )
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--raw-root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    import torch, numpy as np
    import torch.nn.functional as F
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from src.images import Reader

    d, m = cache(a.cache)
    ck = resolve_checkpoints(a.cache, a.checkpoints)
    a.output.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    A = {
        name: torch.load(
            ck / f"{role}_A.pt", weights_only=True, map_location=a.device
        ).float()
        for name, role in [("EZPC", "ezpc"), ("ReCal", "recal")]
    }
    g = torch.load(ck / "recal_g.pt", weights_only=True, map_location=a.device).float()
    records = []

    def features(split, ids):
        pool = d[split + "_image_ids"].tolist()
        index = {int(v): i for i, v in enumerate(pool)}
        return F.normalize(d[split][[index[int(i)] for i in ids]].float(), dim=1).to(
            a.device
        )

    with torch.inference_mode():
        if a.figure == "retrieval":
            query, split = {
                "imagenet100": ("a set of wings", "seen_test"),
                "cifar100": ("dark green leaves", "unseen_test"),
            }.get(m["dataset"], (None, None))
            if query is None or a.raw_root is None:
                p.error(
                    "Retrieval supports only imagenet100/cifar100 and requires --raw-root"
                )
            idx = d["names"].index(query)
            ids = d[split + "_image_ids"].tolist()
            reader = Reader(m["dataset"], a.raw_root)
            native = {int(r["image_id"]): r for r in read(a.cache / "image_rows.json")}
            fig, axes = plt.subplots(3, 6, figsize=(12, 6))
            fig.suptitle("Concept: " + query)
            for col, (method, projection) in enumerate(A.items()):
                parts = []
                for start in range(0, len(ids), 256):
                    z = F.normalize(d[split][start : start + 256].float(), dim=1).to(
                        a.device
                    )
                    parts.append((z @ projection)[:, idx].cpu().numpy())
                scores = np.concatenate(parts)
                order = sorted(
                    range(len(ids)), key=lambda i: (-float(scores[i]), int(ids[i]))
                )[:9]
                records.append(
                    dict(
                        method=method,
                        concept=query,
                        split=split,
                        images=[
                            dict(image_id=int(ids[i]), score=float(scores[i]))
                            for i in order
                        ],
                    )
                )
                for j, i in enumerate(order):
                    axes[j // 3, j % 3 + col * 3].imshow(
                        reader(native[int(ids[i])]),
                        interpolation=(
                            "nearest" if m["dataset"] == "cifar100" else "antialiased"
                        ),
                    )
                axes[2, col * 3 + 1].set_xlabel(method, fontsize=16)
            for ax in axes.flat:
                ax.set_xticks([])
                ax.set_yticks([])
            fig.subplots_adjust(wspace=0.025, hspace=0.025)
            save(fig, a.output, "concept_retrieval_" + m["dataset"])
        elif a.figure == "contributions":
            cases = read(a.cache / "contribution_cases.json")
            fig = plt.figure(figsize=(14, 4 * len(cases)))
            grid = fig.add_gridspec(
                len(cases), 2, width_ratios=[1, 2.1], wspace=0.8, hspace=0.45
            )
            q = d["texts"].to(a.device) @ A["ReCal"]
            E = A["ReCal"] * g.sqrt()
            for k, c in enumerate(cases):
                z = features(c["split"], [c["image_id"]])
                pred = int((z @ E @ E.T @ d["texts"].to(a.device).T).argmax())
                score = (
                    ((z @ A["ReCal"])[0].double() * q[pred].double() * g.double())
                    .cpu()
                    .numpy()
                )
                order = ranking(score)
                record = dict(
                    image_id=c["image_id"],
                    predicted_class_id=pred,
                    top10=[
                        dict(concept=d["names"][i], index=int(i), score=float(score[i]))
                        for i in order
                    ],
                )
                records.append(record)
                ax = fig.add_subplot(grid[k, 0])
                ax.imshow(Image.open(a.cache / c["thumbnail"]))
                ax.set_title("Class: " + d["class_names"][pred])
                ax.axis("off")
                ax = fig.add_subplot(grid[k, 1])
                bars = ax.barh(range(10), score[order], color="#40966b")
                ax.set_yticks(range(10), [d["names"][i] for i in order])
                ax.invert_yaxis()
                ax.set_xlabel("Concept Score")
                ax.set_title("Most Strongly Contributing Concepts")
                for b, v in zip(bars, score[order]):
                    ax.text(
                        b.get_width(),
                        b.get_y() + b.get_height() / 2,
                        f" {v:.3f}",
                        va="center",
                        fontsize=9,
                    )
                ax.spines[["top", "right"]].set_visible(False)
            save(fig, a.output, "image_explanations_" + m["dataset"])
        else:
            case = read(a.cache / "class_case/class_explanations.json")["cases"][0]
            ids = [v["image_id"] for v in case["images"]]
            z = features(case["split"], ids)
            fig = plt.figure(figsize=(18, 5))
            grid = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.6, 1.6], wspace=0.15)
            tiles = grid[0, 0].subgridspec(3, 3, wspace=0.025, hspace=0.025)
            for j, photo in enumerate(case["images"]):
                ax = fig.add_subplot(tiles[j // 3, j % 3])
                ax.imshow(Image.open(a.cache / "class_case" / photo["thumbnail"]))
                ax.axis("off")
                if j == 1:
                    ax.set_title("Class: " + case["class_name"], fontsize=13, pad=15)
            for col, (method, projection) in enumerate(A.items(), 1):
                mean = (z @ projection).double().mean(0).cpu().numpy()
                order = ranking(mean)
                top = [
                    dict(index=int(i), concept=d["names"][i], score=float(mean[i]))
                    for i in order
                ]
                records.append(
                    dict(
                        method=method, class_id=case["class_id"], images=ids, top10=top
                    )
                )
                ax = fig.add_subplot(grid[0, col])
                ax.axis("off")
                ax.set_title(method, fontsize=16)
                table = ax.table(
                    cellText=[
                        [f"{j+1}. " + v["concept"], f"{v['score']:.4f}"]
                        for j, v in enumerate(top)
                    ],
                    colLabels=["Top concepts", "Mean activation"],
                    colWidths=[0.77, 0.23],
                    cellLoc="left",
                    loc="center",
                    edges="horizontal",
                )
                table.auto_set_font_size(False)
                table.set_fontsize(11)
                table.scale(1, 2.0)
            save(fig, a.output, "class_explanations_" + m["dataset"])
    write(
        a.output / (a.figure + "_" + m["dataset"] + ".json"),
        dict(seed=1234, alpha=1, records=records),
    )
    plt.close("all")
    print(a.output)


if __name__ == "__main__":
    main()
