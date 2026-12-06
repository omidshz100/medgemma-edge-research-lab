"""Question-level statistics. Runs inside a question are aggregated first."""

from __future__ import annotations

import numpy as np


def summarize(values: list[float]) -> dict:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return {"n": 0, "mean": None, "median": None, "std": None}
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
    }


def bootstrap_mean_ci(values: list[float], n_boot: int = 2000, seed: int = 20251205, alpha: float = 0.05) -> dict:
    """Percentile interval for the mean, resampling questions with replacement."""
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return {"n": 0, "mean": None, "low": None, "high": None, "method": "question bootstrap"}
    rng = np.random.default_rng(seed)
    draws = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "low": float(low),
        "high": float(high),
        "alpha": alpha,
        "n_boot": n_boot,
        "seed": seed,
        "method": "percentile bootstrap of the unweighted question mean",
    }


def group_means(rows: list[dict], group_key: str, value_key: str) -> list[dict]:
    buckets: dict[str, list[float]] = {}
    for row in rows:
        group = row.get(group_key) or "unspecified"
        value = row.get(value_key)
        if value is None:
            continue
        buckets.setdefault(str(group), []).append(float(value))
    out = []
    for group, vals in sorted(buckets.items(), key=lambda kv: (-(sum(kv[1]) / len(kv[1])), kv[0])):
        stats = summarize(vals)
        ci = bootstrap_mean_ci(vals)
        out.append({"group": group, **stats, "ci_low": ci["low"], "ci_high": ci["high"]})
    return out


def paired_wilcoxon(a: list[float], b: list[float]) -> dict:
    """Paired test on per-question scores. Requires SciPy and at least one nonzero difference."""
    from scipy import stats

    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    if xa.shape != xb.shape or xa.size < 5:
        return {"test": "wilcoxon", "n": int(xa.size), "statistic": None, "pvalue": None, "note": "fewer than 5 paired questions"}
    diff = xa - xb
    if np.allclose(diff, 0):
        return {"test": "wilcoxon", "n": int(xa.size), "statistic": 0.0, "pvalue": 1.0, "note": "all paired differences are zero"}
    result = stats.wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided")
    return {
        "test": "wilcoxon signed-rank on per-question scores",
        "n": int(xa.size),
        "statistic": float(result.statistic),
        "pvalue": float(result.pvalue),
        "note": "questions are the paired unit; repeated runs were aggregated first",
    }
