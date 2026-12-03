
import numpy as np


def metrics(heat, mask):
    heat = np.asarray(heat)
    mask = np.asarray(mask, dtype=bool)
    if heat.shape != mask.shape or not np.isfinite(heat).all() or (heat < 0).any():
        raise ValueError("Expected finite nonnegative heat and matching mask")
    active = heat.size > 0 and heat.max() > 0
    point = float(mask.flat[int(heat.argmax())]) if active else 0.0
    result = dict(
        pointing_accuracy=point,
        inside_activation_ratio=float((heat * mask).sum() / (heat.sum() + 1e-8)),
        max_activation=float(heat.max()),
        mean_activation=float(heat.mean()),
        zero_activation=int(not active),
    )
    for k in (10, 20):
        threshold = float(np.percentile(heat, 100 - k)) if active else 0.0
        pred = heat >= threshold if active else np.zeros_like(mask)
        result[f"iou{k}"] = float((pred & mask).sum() / ((pred | mask).sum() + 1e-8))
        result[f"threshold{k}"] = threshold
        result[f"predicted_fraction{k}"] = float(pred.mean())
    return result
