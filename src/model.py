
from src.response_loss import weighted_response_loss


def make_model(original, phi, anchor, weights, lam, beta, alpha=1.0):
    import torch
    import torch.nn.functional as F
    from src.response_loss import weighted_response_loss

    teacher = (anchor @ phi.T).detach()

    class Model(original.EZPC):
        def __init__(self):
            super().__init__(phi, lam)
            self.calls = 0
            self.diagnostics = []

        def forward(self, x, t):
            self.calls += 1
            raw, kl, _ = super().forward(x, t)
            response = (
                weighted_response_loss(anchor @ self.A, teacher, weights)
                if beta
                else self.A.new_zeros(())
            )
            matching = alpha * raw
            total = matching + lam * kl + beta * response
            if not torch.isfinite(total):
                raise ValueError("Nonfinite alpha1 loss")
            if self.calls == 1 or self.calls % 100 == 0:
                self.diagnostics.append(
                    {
                        "epoch": self.calls,
                        "raw_matching": float(raw.detach()),
                        "weighted_matching": float(matching.detach()),
                        "KL": float(kl.detach()),
                        "response": float(response.detach()),
                        "weighted_response": float((beta * response).detach()),
                        "total": float(total.detach()),
                    }
                )
            return matching, kl, total

    return Model()
