import sys, argparse, csv, hashlib, subprocess, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import *


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--session", type=int, choices=range(10), help=argparse.SUPPRESS)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.session is None:
        # Timing sessions must be sequential, otherwise GPU contention changes measurements.
        for i in range(10):
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--cache",
                str(a.cache),
                "--raw-root",
                str(a.raw_root),
                "--output",
                str(a.output),
                "--device",
                a.device,
                "--session",
                str(i),
            ]
            if a.checkpoints:
                cmd += ["--checkpoints", str(a.checkpoints)]
            subprocess.run(cmd, check=True)
        import numpy as np

        sessions = [read(a.output / f"session_{i:02d}.json") for i in range(10)]
        rows = []
        for method in ["CLIP", "EZPC", "ReCal"]:
            r = {"method": method}
            for stage in ["head", "pipeline"]:
                values = np.asarray([s["medians"][stage][method] for s in sessions])
                r[stage + " mean ms"] = float(values.mean())
                r[stage + " std ms"] = float(values.std(ddof=1))
            rows.append(r)
        for r in rows:
            r["relative to CLIP"] = r["pipeline mean ms"] / rows[0]["pipeline mean ms"]
        with (a.output / "inference_time.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(a.output / "inference_time.csv")
        return
    import torch, numpy as np
    import torch.nn.functional as F
    from src.images import Reader

    if not a.device.startswith("cuda") or not torch.cuda.is_available():
        raise ValueError("Inference efficiency benchmarking requires a CUDA GPU")
    torch.cuda.set_device(a.device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    d, m = cache(a.cache)
    assert m["dataset"] == "imagenet100" and m["backbone"] == "RN50"
    ck = resolve_checkpoints(a.cache, a.checkpoints)
    u = upstream()
    u.set_seed(1234)
    encoder, preprocess, _ = u.load_backbone("RN50", a.device)
    encoder = encoder.float().eval()
    texts = d["texts"].to(a.device)
    A = torch.load(ck / "ezpc_A.pt", map_location=a.device, weights_only=True).float()
    B = torch.load(ck / "recal_A.pt", map_location=a.device, weights_only=True).float()
    g = torch.load(ck / "recal_g.pt", map_location=a.device, weights_only=True).float()
    E = B * g.sqrt()
    matrices = {"EZPC": A, "ReCal": E}
    methods = ["CLIP", "EZPC", "ReCal"]
    ids = [
        int(i)
        for s in ["seen_test", "unseen_test"]
        for i in d[s + "_image_ids"].tolist()
    ]
    ids = sorted(
        ids, key=lambda i: hashlib.sha256(f"pipeline2026:{i}".encode()).hexdigest()
    )[:256]
    native = {int(r["image_id"]): r for r in read(a.cache / "image_rows.json")}
    reader = Reader("imagenet100", a.raw_root)
    inputs = [preprocess(reader(native[i])) for i in ids]

    def encoded(image):
        return F.normalize(encoder.encode_image(image).float(), dim=1)

    def head(z, method):
        return (
            z @ texts.T
            if method == "CLIP"
            else z @ matrices[method] @ matrices[method].T @ texts.T
        )

    def timed(fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) * 1000

    observations = {
        stage: {method: [[] for _ in ids] for method in methods}
        for stage in ["head", "pipeline"]
    }
    rng = np.random.default_rng(202611220 + a.session)
    with torch.inference_mode():
        for i in range(100):
            image = inputs[i % len(inputs)].unsqueeze(0).to(a.device)
            z = encoded(image)
            for method in methods:
                head(z, method)
                head(encoded(image), method)
        torch.cuda.synchronize()
        for r in range(5):
            for i in rng.permutation(len(ids)):
                image = inputs[i].unsqueeze(0).to(a.device)
                z = encoded(image)
                torch.cuda.synchronize()
                jobs = [(s, method) for s in ["head", "pipeline"] for method in methods]
                for j in rng.permutation(len(jobs)):
                    stage, method = jobs[j]
                    elapsed = timed(
                        lambda: (
                            head(z, method)
                            if stage == "head"
                            else head(encoded(image), method)
                        )
                    )
                    observations[stage][method][i].append(elapsed)
            print("Timing process", a.session + 1, "round", r + 1, flush=True)
    medians = {
        s: {
            method: float(np.median([np.mean(v) for v in observations[s][method]]))
            for method in methods
        }
        for s in observations
    }
    write(
        a.output / f"session_{a.session:02d}.json",
        dict(
            seed=1234,
            alpha=1,
            gpu=torch.cuda.get_device_name(a.device),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            batch_size=1,
            image_ids=ids,
            rounds=5,
            warmup=100,
            order_seed=202611220 + a.session,
            medians=medians,
            observations=observations,
        ),
    )


if __name__ == "__main__":
    main()
