

def weighted_response_loss(student, teacher, weights):
    import torch
    import torch.nn.functional as F

    student = student - student.mean(0, keepdim=True)
    teacher = teacher.detach() - teacher.detach().mean(0, keepdim=True)
    mask = teacher.norm(dim=0) > 1e-8
    if weights.shape != (teacher.shape[1],) or not bool(mask.any()):
        raise ValueError("Invalid teacher support/weight shape")
    w = weights.detach()[mask]
    if (
        not bool(torch.isfinite(w).all())
        or bool((w < 0).any())
        or not bool(w.sum() > 0)
    ):
        raise ValueError("No valid nonnegative weighted teacher support")
    losses = 1 - F.cosine_similarity(
        student[:, mask], teacher[:, mask], dim=0, eps=1e-8
    ).clamp(-1, 1)
    # Preserve the exact original reduction for the uniform control.
    return losses.mean() if bool((w == 1).all()) else (w * losses).sum() / w.sum()
