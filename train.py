"""Main training entry point for EZPC, Stage I, and ReCal with seed=1234 and alpha=1."""

import argparse, shutil
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from src.common import *


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=list(CFG["datasets"]), required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--role", choices=["all", "ezpc", "stage1", "recal"], default="all")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    import torch, numpy as np
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from src.model import make_model
    from src import calibration_cub, calibration_general

    data, manifest = cache(a.cache)
    if manifest["backbone"] != "RN50":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
    cfg = CFG["datasets"][a.dataset]
    assert manifest["dataset"] == a.dataset
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    original = upstream()
    x = F.normalize(data["seen_train"].float(), dim=1)
    phi = data["phi"].to(a.device)
    texts = data["texts"].to(a.device)
    roles = ["ezpc", "stage1", "recal"] if a.role == "all" else [a.role]
    for role in roles:
        checkpoint = out / ("recal_g.pt" if role == "recal" else role + "_A.pt")
        if checkpoint.exists():
            raise FileExistsError(
                "Checkpoint already exists; refusing to overwrite: " + str(checkpoint)
            )
        original.set_seed(1234)
        # Load the backbone before shuffling, preserving the historical RNG path.
        if role != "recal":
            encoder, _, _ = original.load_backbone(manifest["backbone"], a.device)
            del encoder
            if a.device.startswith("cuda"):
                torch.cuda.empty_cache()
            if role == "ezpc":
                model = original.EZPC(phi, cfg["lambda"]).to(a.device)
            else:
                model = make_model(
                    original,
                    phi,
                    x[data["anchor_indices"]].to(a.device),
                    data["weights"].to(a.device),
                    cfg["lambda"],
                    cfg["beta"],
                    alpha=1.0,
                ).to(a.device)
            loader = DataLoader(x, batch_size=1000000, shuffle=True, pin_memory=False)
            with (
                (out / f"{role}.log").open("w", encoding="utf-8") as log,
                redirect_stdout(log),
                redirect_stderr(log),
            ):
                best, *losses = original.optimize_param(
                    model, loader, texts, 10000, 0.01, a.device
                )
            if best is None or not torch.isfinite(best).all():
                raise ValueError("Training produced an invalid projection")
            torch.save(best.cpu(), checkpoint)
            write(
                out / f"{role}_losses.json",
                dict(zip(["matching", "KL", "total"], losses)),
            )
            del model
        else:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            A = torch.load(
                out / "stage1_A.pt", map_location=a.device, weights_only=True
            ).detach()
            before = A.clone()
            xx = x.to(a.device)
            with torch.no_grad():
                features = xx @ A
                cf = texts @ A
                teacher = F.log_softmax((xx @ texts.T).double(), dim=1)
            helper = calibration_cub if a.dataset == "cub" else calibration_general
            with (
                (out / "recal.log").open("w", encoding="utf-8") as log,
                redirect_stdout(log),
                redirect_stderr(log),
            ):
                g, history, stop = helper.optimize(features, cf, teacher, 0.0)
            assert torch.equal(A, before)
            shutil.copy2(out / "stage1_A.pt", out / "recal_A.pt")
            torch.save(g.cpu(), checkpoint)
            write(out / "calibration_history.json", dict(history=history, stop=stop))
        print(role, "completed", flush=True)
    write(
        out / "config.json",
        dict(
            dataset=a.dataset,
            backbone=manifest["backbone"],
            seed=1234,
            alpha=1,
            settings=cfg,
            input_manifest_sha256=sha(a.cache / "manifest.json"),
        ),
    )


if __name__ == "__main__":
    main()
