
import numpy as np


def patches_rn50(model, pixels):
    """Same layer4 -> v_proj -> c_proj -> L2 path as upstream EZPC."""
    import torch
    import torch.nn.functional as F

    captured = []
    hook = model.visual.layer4.register_forward_hook(
        lambda module, inputs, output: captured.append(output.detach())
    )
    try:
        with torch.inference_mode():
            global_z = F.normalize(model.encode_image(pixels).float(), dim=-1)
    finally:
        hook.remove()
    feat = captured[0]
    _, channels, h, w = feat.shape
    if channels != 2048:
        raise ValueError("Expected CLIP RN50 layer4 channels=2048")
    with torch.inference_mode():
        patch = feat.permute(0, 2, 3, 1).reshape(h * w, channels)
        patch = model.visual.attnpool.c_proj(model.visual.attnpool.v_proj(patch))
        patch = F.normalize(patch.float(), dim=1)
    return patch, h, w, global_z


def display_transform(values):
    """Upstream get_patch_concept_acts + heat_for_display, numpy equivalent."""
    norm = values / (np.abs(values).max(axis=1, keepdims=True) + 1e-8)
    return np.maximum(norm - norm.mean(axis=1, keepdims=True), 0)
