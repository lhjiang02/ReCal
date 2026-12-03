import hashlib, random
import numpy as np

AUGMENTATION = {
    "seed": 7319,
    "views": 2,
    "horizontal_flip_probability": 0.5,
    "brightness": [0.9, 1.1],
    "contrast": [0.9, 1.1],
    "color": [0.95, 1.05],
}


def augmented(image, image_id, view):
    from PIL import ImageOps, ImageEnhance

    seed = int(
        hashlib.sha256(
            f"{AUGMENTATION['seed']}:{image_id}:{view}".encode()
        ).hexdigest()[:16],
        16,
    )
    rng = random.Random(seed)
    if rng.random() < AUGMENTATION["horizontal_flip_probability"]:
        image = ImageOps.mirror(image)
    for name, enhancer in (
        ("brightness", ImageEnhance.Brightness),
        ("contrast", ImageEnhance.Contrast),
        ("color", ImageEnhance.Color),
    ):
        image = enhancer(image).enhance(rng.uniform(*AUGMENTATION[name]))
    return image


def reliability(first, second, teacher):
    """Pearson across paired training images, with teacher-defined support."""
    arrays = [np.asarray(x, dtype=np.float64) for x in (first, second, teacher)]
    if (
        arrays[0].ndim != 2
        or any(a.shape != arrays[0].shape for a in arrays)
        or arrays[0].shape[0] < 3
    ):
        raise ValueError("Expected matching image-by-concept matrices with >=3 images")
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("Nonfinite reliability responses")
    a, b, t = [x - x.mean(0) for x in arrays]
    na, nb, nt = [np.linalg.norm(x, axis=0) for x in (a, b, t)]
    valid = (na > 1e-8) & (nb > 1e-8) & (nt > 1e-8)
    rho = np.zeros(a.shape[1], dtype=np.float64)
    rho[valid] = np.clip(
        (a[:, valid] * b[:, valid]).sum(0) / (na[valid] * nb[valid]), -1, 1
    )
    weights = np.maximum(rho, 0)
    if weights.sum() <= 0:
        raise ValueError(
            "No positive reliable concepts; do not silently substitute uniform weights"
        )
    return rho, weights.astype(np.float32), valid
