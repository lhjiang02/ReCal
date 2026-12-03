from src.common import ROOT


def encode(u, model, tokenizer, data, dataset, backbone, device):
    import torch

    names = data["names"]
    file = {
        "cub": "cub_concepts.txt",
        "cifar100": "cifar100_concepts.txt",
        "imagenet100": "imagenet_concepts.txt",
    }[dataset]
    expected = sorted(
        set((ROOT / "configs" / file).read_text(encoding="utf-8").splitlines())
    )
    if names != expected:
        raise ValueError(
            "Cached concept ordering does not match the complete vocabulary for this dataset"
        )
    if dataset == "cub":
        shared = sorted(
            set(
                (ROOT / "configs/imagenet_concepts.txt")
                .read_text(encoding="utf-8")
                .splitlines()
            )
        )
        extra = [n for n in names if n not in set(shared)]
        if (
            len(shared) != 4751
            or len(extra) != 326
            or set(shared) | set(extra) != set(names)
        ):
            raise ValueError(
                "CUB vocabulary does not match the expected 5,077 concepts"
            )
        first = u.get_text_embs(model, shared, backbone, tokenizer, device).cpu()
        second = u.get_text_embs(model, extra, backbone, tokenizer, device).cpu()
        lookup = {n: first[i] for i, n in enumerate(shared)}
        lookup.update({n: second[i] for i, n in enumerate(extra)})
        phi = torch.stack([lookup[n] for n in names])
    else:
        phi = u.get_text_embs(model, names, backbone, tokenizer, device).cpu()
    texts = u.get_text_embs(
        model, data["class_names"], backbone, tokenizer, device
    ).cpu()
    return phi.float(), texts.float()
