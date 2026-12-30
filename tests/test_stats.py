from normgenesis_harness.stats import (
    cohen_kappa,
    holm_bonferroni,
    krippendorff_alpha_ordinal,
    paired_bootstrap_ci,
    two_way_anova_eta_sq,
    wilcoxon_paired_p,
)


def test_stats_basic():
    a = [4.0, 4.5, 4.2, 4.8, 4.1, 4.6, 4.3, 4.7]
    b = [2.5, 3.0, 2.8, 3.1, 2.4, 2.9, 2.6, 3.0]
    ci = paired_bootstrap_ci(a, b, n_boot=500, seed=0)
    assert ci["diff"] > 1.0 and ci["ci_low"] > 0.5
    p = wilcoxon_paired_p(a, b)
    assert p < 0.05
    adj = holm_bonferroni([0.001, 0.02, 0.04])
    assert adj[0] <= adj[1] <= adj[2] <= 1.0
    assert cohen_kappa([0, 1, 1, 0], [0, 1, 1, 0]) == 1.0
    assert krippendorff_alpha_ordinal([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0


def test_anova_eta_sq():
    # Pure harness effect
    vals = [1, 1, 5, 5, 1, 1, 5, 5]
    fm = ["m1", "m1", "m1", "m1", "m2", "m2", "m2", "m2"]
    fh = ["h0", "h0", "h1", "h1", "h0", "h0", "h1", "h1"]
    res = two_way_anova_eta_sq(vals, fm, fh)
    assert res["eta_sq_harness"] == 1.0
    assert res["eta_sq_model"] == 0.0
