"""Bootstrap confidence intervals (episode-paired and layout-clustered)."""

from __future__ import annotations

import numpy as np


def bootstrap_ci(values, n_boot: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap CI over independent episodes."""
    x = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def cluster_bootstrap_ci(values, clusters, n_boot: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% cluster-bootstrap CI (resamples layouts, keeping nested episodes together)."""
    x = np.asarray(values, dtype=np.float64)
    c = np.asarray(clusters)
    uniq = np.unique(c)
    cluster_means = np.array([x[c == u].mean() for u in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = cluster_means[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(cluster_means.mean()), float(lo), float(hi)


def fmt_pct(mean: float, lo: float, hi: float, signed: bool = False) -> str:
    """Format a proportion (0..1) as percentage points with 95% CI."""
    s = "+" if signed else ""
    return f"{100 * mean:{s}.1f}% [{100 * lo:{s}.1f}, {100 * hi:{s}.1f}]"
