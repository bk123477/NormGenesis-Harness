"""Statistical utilities: paired bootstrap CIs, Wilcoxon + Holm-Bonferroni, Two-Way ANOVA eta^2, agreement."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 4000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Paired bootstrap CI for mean(a - b) and mean(a), mean(b)."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    mask = np.isfinite(arr_a) & np.isfinite(arr_b)
    arr_a = arr_a[mask]
    arr_b = arr_b[mask]
    n = len(arr_a)
    if n == 0:
        return {"n": 0, "diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    diffs = arr_a - arr_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "n": int(n),
        "mean_a": round(float(arr_a.mean()), 4),
        "mean_b": round(float(arr_b.mean()), 4),
        "diff": round(float(diffs.mean()), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
    }


def single_bootstrap_ci(
    x: Sequence[float], *, n_boot: int = 4000, seed: int = 42, alpha: float = 0.05
) -> Dict[str, float]:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = arr[idx].mean(axis=1)
    return {
        "n": int(n),
        "mean": round(float(arr.mean()), 4),
        "sd": round(float(arr.std(ddof=1)) if n > 1 else 0.0, 4),
        "ci_low": round(float(np.quantile(bm, alpha / 2.0)), 4),
        "ci_high": round(float(np.quantile(bm, 1.0 - alpha / 2.0)), 4),
    }


def wilcoxon_paired_p(a: Sequence[float], b: Sequence[float]) -> float:
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    mask = np.isfinite(arr_a) & np.isfinite(arr_b)
    diffs = arr_a[mask] - arr_b[mask]
    diffs = diffs[diffs != 0]
    if len(diffs) < 2:
        return 1.0
    try:
        res = stats.wilcoxon(diffs, zero_method="wilcox")
        return float(res.pvalue)
    except ValueError:
        return 1.0


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = round(float(running_max), 6)
    return adj


def two_way_anova_eta_sq(
    values: Sequence[float],
    factor_model: Sequence[str],
    factor_harness: Sequence[str],
) -> Dict[str, Any]:
    """Balanced/general Type-I/OLS Two-Way ANOVA variance decomposition (partial & total eta^2)."""
    y = np.asarray(values, dtype=float)
    models = sorted(set(factor_model))
    harnesses = sorted(set(factor_harness))
    fm = np.asarray(factor_model)
    fh = np.asarray(factor_harness)

    grand_mean = float(y.mean())
    ss_total = float(((y - grand_mean) ** 2).sum())
    if ss_total <= 1e-12:
        return {"eta_sq_model": 0.0, "eta_sq_harness": 0.0, "eta_sq_interaction": 0.0, "eta_sq_residual": 0.0}

    n_total = len(y)
    ss_model = 0.0
    for m in models:
        sub = y[fm == m]
        ss_model += len(sub) * (float(sub.mean()) - grand_mean) ** 2

    ss_harness = 0.0
    for h in harnesses:
        sub = y[fh == h]
        ss_harness += len(sub) * (float(sub.mean()) - grand_mean) ** 2

    ss_cell = 0.0
    for m in models:
        for h in harnesses:
            sub = y[(fm == m) & (fh == h)]
            if len(sub) > 0:
                ss_cell += len(sub) * (float(sub.mean()) - grand_mean) ** 2

    ss_inter = max(0.0, ss_cell - ss_model - ss_harness)
    ss_resid = max(0.0, ss_total - ss_cell)

    df_m = max(1, len(models) - 1)
    df_h = max(1, len(harnesses) - 1)
    df_i = max(1, df_m * df_h)
    df_r = max(1, n_total - len(models) * len(harnesses))

    ms_r = ss_resid / df_r if df_r > 0 else 1e-12
    f_m = (ss_model / df_m) / max(ms_r, 1e-12)
    f_h = (ss_harness / df_h) / max(ms_r, 1e-12)
    f_i = (ss_inter / df_i) / max(ms_r, 1e-12)
    p_m = float(1.0 - stats.f.cdf(f_m, df_m, df_r))
    p_h = float(1.0 - stats.f.cdf(f_h, df_h, df_r))
    p_i = float(1.0 - stats.f.cdf(f_i, df_i, df_r))

    return {
        "n": int(n_total),
        "ss_total": round(ss_total, 4),
        "eta_sq_model": round(ss_model / ss_total, 4),
        "eta_sq_harness": round(ss_harness / ss_total, 4),
        "eta_sq_interaction": round(ss_inter / ss_total, 4),
        "eta_sq_residual": round(ss_resid / ss_total, 4),
        "harness_to_model_ratio": round((ss_harness / ss_model) if ss_model > 1e-12 else float("inf"), 3),
        "F_model": round(float(f_m), 3),
        "p_model": round(p_m, 6),
        "F_harness": round(float(f_h), 3),
        "p_harness": round(p_h, 6),
        "F_interaction": round(float(f_i), 3),
        "p_interaction": round(p_i, 6),
    }


def spearman_corr(a: Sequence[float], b: Sequence[float]) -> float:
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    mask = np.isfinite(arr_a) & np.isfinite(arr_b)
    if mask.sum() < 3:
        return float("nan")
    rho, _ = stats.spearmanr(arr_a[mask], arr_b[mask])
    return round(float(rho), 4) if math.isfinite(rho) else float("nan")


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n == 0:
        return float("nan")
    labels = sorted(set(x for x, _ in pairs) | set(y for _, y in pairs))
    po = sum(1 for x, y in pairs if x == y) / n
    pe = sum(
        (sum(1 for x, _ in pairs if x == lab) / n) * (sum(1 for _, y in pairs if y == lab) / n)
        for lab in labels
    )
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def krippendorff_alpha_ordinal(ratings_a: Sequence[float], ratings_b: Sequence[float]) -> float:
    """Two-rater interval/ordinal Krippendorff's alpha approximation for paired continuous scores."""
    pairs = [(float(a), float(b)) for a, b in zip(ratings_a, ratings_b) if math.isfinite(a) and math.isfinite(b)]
    n = len(pairs)
    if n < 2:
        return float("nan")
    do = sum((a - b) ** 2 for a, b in pairs) / n
    vals = [v for p in pairs for v in p]
    mu = sum(vals) / len(vals)
    de = 2.0 * sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)
    if de < 1e-12:
        return 1.0 if do < 1e-12 else 0.0
    return round(1.0 - (do / de), 4)
