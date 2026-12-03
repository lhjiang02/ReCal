import sys, argparse, csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import *


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    data, manifest = cache(a.cache)
    assert manifest["dataset"] == "cub"
    import torch, numpy as np
    import torch.nn.functional as F
    from src.attribute_metrics import binary_metrics

    ck = resolve_checkpoints(a.cache, a.checkpoints)
    models = {
        "CLIP": data["phi"].T,
        "EZPC": torch.load(ck / "ezpc_A.pt", weights_only=True),
        "ReCal": torch.load(ck / "recal_A.pt", weights_only=True),
    }
    mapping = [
        r
        for r in csv.DictReader(
            (a.cache / "attribute_mapping.csv").open(encoding="utf-8-sig")
        )
        if r["accepted"] == "yes"
    ]
    labels = {}
    label_file = a.raw_root / "attributes/image_attribute_labels.txt"
    if not label_file.exists():
        label_file = a.raw_root / "image_attribute_labels.txt"
    for line in label_file.read_text().splitlines():
        parts = line.split()
        image_id, attr, present, certainty = map(int, parts[:4])
        if certainty >= 3:
            labels[(image_id, attr)] = present
    result = []
    details = []
    for role, A in models.items():
        row = {"method": role}
        for split in ["seen_test", "unseen_test"]:
            ids = data[split + "_image_ids"].tolist()
            x = data[split].float().numpy()
            attributes = {}
            for r in mapping:
                if r["concept"] not in data["names"]:
                    continue
                attr = int(r["attribute_id"])
                ii = [j for j, i in enumerate(ids) if (int(i), attr) in labels]
                y = np.array([labels[(int(ids[j]), attr)] for j in ii])
                if y.sum() < 10 or len(y) - y.sum() < 10:
                    continue
                score = x[ii] @ A[:, data["names"].index(r["concept"])].float().numpy()
                computed = binary_metrics(y, score)
                values = [computed["AUROC"], computed["AP"]]
                attributes.setdefault(attr, []).append(values)
                details.append(
                    dict(
                        method=role,
                        split=split,
                        attribute=attr,
                        concept=r["concept"],
                        AUROC=values[0],
                        AP=values[1],
                    )
                )
            if len(attributes) != (37 if split == "seen_test" else 36):
                raise ValueError(
                    "Unexpected number of valid attributes; check the mapping and annotations"
                )
            avg = np.mean([np.mean(v, axis=0) for v in attributes.values()], axis=0)
            row[split + " AUROC"] = float(avg[0]) * 100
            row[split + " AP"] = float(avg[1]) * 100
        result.append(row)
    a.output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("attributes.csv", result), ("attribute_details.csv", details)]:
        with (a.output / name).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(a.output / "attributes.csv")


if __name__ == "__main__":
    main()
