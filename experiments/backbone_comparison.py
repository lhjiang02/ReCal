import argparse, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--train", action="store_true", help="Train this backbone before evaluation"
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    sys.path.insert(0, str(ROOT))
    from src.common import read

    if read(a.cache / "manifest.json")["dataset"] != "imagenet100":
        raise ValueError("This experiment supports only ImageNet-100")
    ck = a.checkpoints
    if a.train:
        if ck is not None:
            p.error("Do not specify --checkpoints together with --train")
        ck = a.output / "checkpoints"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "train.py"),
                "--dataset",
                "imagenet100",
                "--cache",
                str(a.cache),
                "--output",
                str(ck),
                "--device",
                a.device,
            ],
            check=True,
        )
    cmd = [
        sys.executable,
        str(ROOT / "experiments/evaluate_classification.py"),
        "--cache",
        str(a.cache),
        "--output",
        str(a.output),
        "--device",
        a.device,
    ]
    if ck is not None:
        cmd += ["--checkpoints", str(ck)]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
