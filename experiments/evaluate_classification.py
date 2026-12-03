
import sys, argparse, csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import *


def evaluate(data, checkpoints, device):
    import torch, numpy as np
    import torch.nn.functional as F

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    t = data["texts"].to(device)
    phi = data["phi"].T.to(device)
    result = []
    matrices = {"CLIP": None}
    for role in ["ezpc", "stage1", "recal"]:
        matrices[role] = torch.load(
            checkpoints / (role + "_A.pt"), weights_only=True, map_location=device
        ).float()
    g = torch.load(
        checkpoints / "recal_g.pt", weights_only=True, map_location=device
    ).float()
    for role, A in matrices.items():
        row = {"method": role}
        total_agree = 0
        total_kl = 0.0
        total_n = 0
        for split, classes in [
            ("seen_test", data["class_split"]["seen_classes"]),
            ("unseen_test", data["class_split"]["unseen_classes"]),
        ]:
            x = F.normalize(data[split].float(), dim=1)
            y = data[split + "_ids"].long()
            pred = []
            zs = []
            responses = []
            teacher_responses = []
            candidates = torch.as_tensor(classes, device=device, dtype=torch.long)
            with torch.inference_mode():
                for start in range(0, len(x), 512):
                    z = x[start : start + 512].to(device)
                    teacher = z @ t.T
                    E = A * g.sqrt() if role == "recal" else A
                    logits = teacher if role == "CLIP" else z @ E @ E.T @ t.T
                    pred.append(logits.argmax(1).cpu())
                    zs.append(candidates[logits[:, candidates].argmax(1)].cpu())
                    total_agree += int((logits.argmax(1) == teacher.argmax(1)).sum())
                    total_n += len(z)
                    total_kl += float(
                        F.kl_div(
                            F.log_softmax(logits, dim=1),
                            F.softmax(teacher, dim=1),
                            reduction="sum",
                        )
                    )
                    responses.append((z @ (phi if A is None else A)).cpu().numpy())
                    teacher_responses.append((z @ phi).cpu().numpy())
            prefix = "Seen" if split == "seen_test" else "Unseen"
            row[prefix] = int((torch.cat(pred) == y).sum()) / len(y)
            row["ZS " + prefix] = int((torch.cat(zs) == y).sum()) / len(y)
            a = np.concatenate(responses).astype(np.float64)
            b = np.concatenate(teacher_responses).astype(np.float64)
            a -= a.mean(0)
            b -= b.mean(0)
            den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
            valid = den > 1e-8
            row[prefix + " Pearson"] = float(
                np.clip((a[:, valid] * b[:, valid]).sum(0) / den[valid], -1, 1).mean()
            )
        row["H"] = 2 * row["Seen"] * row["Unseen"] / (row["Seen"] + row["Unseen"])
        row["Top1Agree"] = total_agree / total_n
        row["KL x1e6"] = total_kl / total_n * 1e6
        result.append(row)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    data, manifest = cache(a.cache)
    rows = evaluate(data, resolve_checkpoints(a.cache, a.checkpoints), a.device)
    for r in rows:
        r.update(
            dataset=manifest["dataset"],
            backbone=manifest["backbone"],
            seed=1234,
            alpha=1,
        )
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / "classification_and_ablation.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(a.output / "classification_and_ablation.csv")


if __name__ == "__main__":
    main()
