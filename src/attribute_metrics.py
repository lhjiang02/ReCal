

def binary_metrics(labels, scores):
    """AUROC with averaged tie ranks, AP with tied thresholds grouped."""
    import numpy as np

    y, s = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    if not np.isfinite(s).all() or not set(y.tolist()).issubset({0, 1}):
        raise ValueError("Invalid labels/scores")
    positives, negatives = int(y.sum()), len(y) - int(y.sum())
    if not positives or not negatives:
        return None
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s), dtype=float)
    start = 0
    while start < len(s):
        end = start + 1
        while end < len(s) and s[order[end]] == s[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    auc = (ranks[y == 1].sum() - positives * (positives + 1) / 2) / (
        positives * negatives
    )
    order = np.argsort(-s, kind="stable")
    sy, ss = y[order], s[order]
    ends = np.r_[np.flatnonzero(ss[:-1] != ss[1:]), len(ss) - 1]
    tp = np.cumsum(sy)[ends]
    ap = np.sum(np.diff(np.r_[0, tp]) / positives * tp / (ends + 1))
    return {
        "AUROC": float(auc),
        "AP": float(ap),
        "positives": positives,
        "negatives": negatives,
    }
