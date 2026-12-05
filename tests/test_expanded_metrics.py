"""Tests of the metric and bootstrap code (scripts/results/expanded_metrics.py)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path[:0] = [str(_SCRIPTS), str(_SCRIPTS / "results")]
_spec = importlib.util.spec_from_file_location(
    "expanded_metrics", _SCRIPTS / "results" / "expanded_metrics.py")
em = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(em)


def _data(n=60, d=5, seed=0):
    rng = np.random.default_rng(seed)
    shap = rng.normal(size=(n, d))
    return shap, shap + rng.normal(scale=0.7, size=(n, d))


def test_pearson_bootstrap_matches_naive_resampling():
    shap, pred = _data()
    counts = em.bootstrap_counts(len(shap), 20, seed=1)
    fast = em.pearson_bootstrap(shap, pred, counts)
    for b, c in enumerate(counts):
        idx = np.repeat(np.arange(len(shap)), c)
        np.testing.assert_allclose(
            fast[b], np.corrcoef(shap[idx].ravel(), pred[idx].ravel())[0, 1], atol=1e-10)


def test_spearman_bootstrap_matches_scipy():
    shap, pred = _data(seed=2)
    other = _data(seed=3)[1]
    counts = em.bootstrap_counts(len(shap), 10, seed=1)
    got = em.spearman_bootstrap(shap, [pred, other], counts)
    for b, c in enumerate(counts):
        idx = np.repeat(np.arange(len(shap)), c)
        for m, p in enumerate((pred, other)):
            np.testing.assert_allclose(
                got[m, b], spearmanr(shap[idx].ravel(), p[idx].ravel())[0], atol=1e-10)


def test_bootstrap_counts_are_valid_resamples():
    counts = em.bootstrap_counts(30, 8)
    assert counts.shape == (8, 30) and (counts.sum(1) == 30).all()
    np.testing.assert_array_equal(counts, em.bootstrap_counts(30, 8))  # deterministic


def test_constant_prediction_gives_nan_not_error():
    shap, _ = _data()
    counts = em.bootstrap_counts(len(shap), 5)
    assert np.isnan(em.pearson_bootstrap(shap, np.ones_like(shap), counts)).all()
    assert np.isnan(em.spearman_bootstrap(shap, [np.ones_like(shap)], counts)).all()


def test_pair_metrics_point_estimates_and_ci_order():
    shap, good = _data(seed=4)
    bad = np.random.default_rng(5).normal(size=shap.shape)
    rows = em.pair_metrics("logreg", "X", {"bucket": "[3,7)"}, shap,
                           {"ETFM": good, "RFR_n2": bad}, {"ETFM": 1.5}, n_boot=200)
    by = {r["method"]: r for r in rows}
    assert by["ETFM"]["pearson"] > by["RFR_n2"]["pearson"]
    assert by["ETFM"]["pearson"] == np.corrcoef(good.ravel(), shap.ravel())[0, 1]
    for r in rows:
        assert r["pearson_lo"] <= r["pearson"] <= r["pearson_hi"]
        assert r["spearman_lo"] <= r["spearman"] <= r["spearman_hi"]
    assert by["ETFM"]["time"] == 1.5 and np.isnan(by["RFR_n2"]["time"])


def _per_dataset(n_datasets=12):
    rng = np.random.default_rng(0)
    rows = []
    for fam in ("logreg", "knn"):
        for i in range(n_datasets):
            bucket = em.BUCKETS[i % 3]
            base = rng.uniform(0.3, 0.6)
            for method, shift in (("ETFM", 0.2), ("TABPFN_n10", 0.0)):
                v = base + shift + rng.normal(scale=0.02)
                rows.append({"family": fam, "dataset": f"d{i}", "bucket": bucket,
                             "method": method, "pearson": v, "spearman": v, "jaccard": v})
    return pd.DataFrame(rows)


def test_summary_and_paired_comparison():
    df = _per_dataset()
    summary = em.summarize(df, n_boot=300)
    row = summary[(summary.family == "logreg") & (summary.bucket == "all")
                  & (summary.method == "ETFM") & (summary.metric == "pearson")].iloc[0]
    expected = df[(df.family == "logreg") & (df.method == "ETFM")].pearson.mean()
    assert abs(row["mean"] - expected) < 1e-12 and row.lo <= row["mean"] <= row.hi
    assert row.n_datasets == 12
    vals = df[(df.family == "logreg") & (df.method == "ETFM")].pearson
    assert abs(row["sem"] - vals.std(ddof=1) / np.sqrt(12)) < 1e-12
    assert {"all", "logreg", "knn"} == set(summary.family)
    paired = em.paired_comparison(df, n_boot=300)
    p = paired[(paired.family == "all") & (paired.bucket == "all")
               & (paired.metric == "pearson") & (paired.method == "TABPFN_n10")].iloc[0]
    assert 0.15 < p.diff_mean < 0.25 and p.diff_lo > 0 and p.win_rate == 1.0
    assert "ETFM" not in set(paired.method)


def test_excluded_dataset_is_thoracic_surgery():
    assert em.excluded_slugs() == {"thoracicsurgerydata"}


def test_apply_passthrough_passes_through_linear_shap_only_when_fit_is_good():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    coef = np.array([1.0, -2.0, 0.5])
    etfm = rng.normal(size=(30, 3))
    pred, r2, used = em.apply_passthrough(X[:90], X[90:], X @ coef, etfm)
    assert used and r2 > 0.99
    np.testing.assert_allclose(pred, coef * (X[90:] - X.mean(0)), atol=1e-8)
    pred, r2, used = em.apply_passthrough(X[:90], X[90:], rng.normal(size=120), etfm)
    assert not used and r2 < 0.9
    np.testing.assert_array_equal(pred, etfm)


def test_load_cluster_etfm_reads_the_passthrough_run(tmp_path):
    import pickle
    folder = tmp_path / "predictions_passthrough_qt" / "logreg" / "etfm"
    folder.mkdir(parents=True)
    pred = np.arange(6.0).reshape(3, 2)
    with open(folder / "toy.pkl", "wb") as f:
        pickle.dump({"explainertfm_statistical+additive": pred, "passthrough_r2": 0.95,
                     "passthrough_active": True}, f)
    out, r2, active = em.load_cluster_etfm(tmp_path, "logreg", "toy")
    assert np.array_equal(out, pred) and r2 == 0.95 and active is True
    assert em.load_cluster_etfm(tmp_path, "logreg", "missing") is None
