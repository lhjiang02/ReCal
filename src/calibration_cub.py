
FLOOR = 1e-4
MAX_STEPS = 2000


def project_simplex(v, floor=FLOOR):
    """Euclidean projection: d>=floor and sum(d)=M (a convex feasible set)."""
    import torch

    if v.ndim != 1 or not 0 <= floor < 1:
        raise ValueError("Expected vector and floor in [0,1)")
    dtype = v.dtype
    v = v.double()  # Stable threshold/sum even when backtracking trials start large.
    mass = len(v) * (1 - floor)
    values, _ = torch.sort(v - floor, descending=True)
    shifted = values.cumsum(0) - mass
    ranks = torch.arange(1, len(v) + 1, device=v.device, dtype=v.dtype)
    mask = values - shifted / ranks > 0
    rho = torch.nonzero(mask, as_tuple=False)[-1, 0]
    theta = shifted[rho] / (rho + 1)
    return ((v - floor - theta).clamp_min(0) + floor).to(dtype)


def objective(d, features, class_features, teacher_logp, eta):
    import torch.nn.functional as F

    # High precision probability reduction reduces cancellation for tiny KL;
    # frozen feature products retain original float32 precision in real runs.
    logits = (features * d) @ class_features.T
    logq = F.log_softmax(logits.double(), dim=1)
    kl = (teacher_logp.exp() * (teacher_logp - logq)).sum(1).mean()
    regularizer = (d - 1).double().square().mean()
    return 5 * kl + eta * regularizer, kl, regularizer


def optimize(
    features, class_features, teacher_logp, eta, max_steps=MAX_STEPS, progress=True
):
    import torch

    d = features.new_ones(features.shape[1])
    step = 1000.0
    history = []
    current = objective(d, features, class_features, teacher_logp, eta)
    history.append(
        {
            "iteration": 0,
            "total": float(current[0]),
            "KL": float(current[1]),
            "regularizer": 0.0,
            "step": 0.0,
            "backtracks": 0,
        }
    )
    stop = "max_steps"
    stalls = 0
    for iteration in range(1, max_steps + 1):
        variable = d.detach().requires_grad_(True)
        total, _, _ = objective(variable, features, class_features, teacher_logp, eta)
        gradient = torch.autograd.grad(total, variable)[0]
        if not torch.isfinite(total) or not torch.isfinite(gradient).all():
            raise ValueError("Nonfinite loss/gradient")
        accepted = False
        trial_step = min(step * 1.5, 1e8)
        for backtracks in range(30):
            with torch.no_grad():
                trial = project_simplex(d - trial_step * gradient)
                delta = trial - d
                directional = float((gradient.double() * delta.double()).sum())
                candidate = objective(
                    trial, features, class_features, teacher_logp, eta
                )
                # Actual loss decrease required; numerical roundoff cannot be
                # accepted as improvement or used to overwrite the best model.
                if (
                    bool(torch.isfinite(candidate[0]))
                    and float(candidate[0]) < float(total)
                    and float(candidate[0]) <= float(total) + 1e-4 * directional
                ):
                    accepted = True
                    break
            trial_step *= 0.5
        if not accepted:
            stop = "backtracking_no_further_decrease"
            break
        previous = float(total)
        d = trial.detach()
        step = trial_step
        history.append(
            {
                "iteration": iteration,
                "total": float(candidate[0]),
                "KL": float(candidate[1]),
                "regularizer": float(candidate[2]),
                "step": step,
                "backtracks": backtracks,
                "d_min": float(d.min()),
                "d_max": float(d.max()),
            }
        )
        stalls = stalls + 1 if previous - float(candidate[0]) < 1e-12 else 0
        if progress and (iteration == 1 or iteration % 100 == 0):
            print(
                f"Iteration {iteration}/{max_steps}: KL={float(candidate[1]):.10g}, total={float(candidate[0]):.10g}, d=[{float(d.min()):.4f},{float(d.max()):.4f}]",
                flush=True,
            )
        if stalls >= 10:
            stop = "ten_improvements_below_1e-12"
            break
    return d, history, stop
