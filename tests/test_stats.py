from evaluation.stats import bootstrap_mean_ci, paired_wilcoxon, summarize


def test_summarize_known_values():
    stats = summarize([1, 2, 3, 4])
    assert stats["n"] == 4
    assert stats["mean"] == 2.5
    assert stats["median"] == 2.5


def test_bootstrap_contains_the_mean():
    ci = bootstrap_mean_ci([0.5, 0.5, 1.0, 0.0], n_boot=400, seed=1)
    assert ci["n"] == 4
    assert ci["low"] <= ci["mean"] <= ci["high"]


def test_wilcoxon_refuses_tiny_samples():
    result = paired_wilcoxon([0.1, 0.2], [0.1, 0.3])
    assert result["pvalue"] is None
