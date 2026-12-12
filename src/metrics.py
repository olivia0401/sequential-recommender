import numpy as np


def rank_of_true(scores, true_index):
    # 1-based position of the true item once candidates are sorted by score.
    # ties break against us (true item goes after equal-scoring ones).
    scores = np.asarray(scores)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("ranking scores must be a finite one-dimensional array")
    true_score = scores[true_index]
    return int((scores >= true_score).sum())


def recall_at_k(rank, k):
    return 1.0 if rank <= k else 0.0


def ndcg_at_k(rank, k):
    return 1.0 / np.log2(rank + 1) if rank <= k else 0.0


def mrr(rank):
    return 1.0 / rank


def aggregate(ranks, ks=(5, 10, 20)):
    ranks = np.asarray(ranks, dtype=np.float64)
    out = {}
    for k in ks:
        out[f"Recall@{k}"] = float(np.mean(ranks <= k))
        gains = np.where(ranks <= k, 1.0 / np.log2(ranks + 1), 0.0)
        out[f"NDCG@{k}"] = float(np.mean(gains))
    out["MRR"] = float(np.mean(1.0 / ranks))
    return out


def paired_bootstrap(a, b, n_boot=10_000, seed=42, confidence=0.95):
    """Percentile CI for mean paired difference (a - b)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or not len(a):
        raise ValueError("paired samples must be non-empty 1D arrays of equal length")
    if n_boot < 1 or not 0 < confidence < 1:
        raise ValueError("n_boot must be positive and confidence must be in (0, 1)")
    delta = a - b
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    means = delta[indices].mean(axis=1)
    alpha = (1 - confidence) / 2
    return {"mean_difference": float(delta.mean()),
            "ci_low": float(np.quantile(means, alpha)),
            "ci_high": float(np.quantile(means, 1 - alpha)),
            "n": int(len(delta)), "confidence": confidence}
