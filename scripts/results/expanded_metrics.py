"""Metrics and confidence intervals of the expanded benchmark.

Reads the ground truth (``pickles/ground_truth/<family>/<dataset>.pkl``) and the
predictions (``pickles/predictions/<family>/{etfm,surrogates}/<dataset>.pkl``) and
writes, under ``notebooks/paper_results/csv/``:

``expanded_per_dataset.csv``
    one row per (family, dataset, method): point Pearson / Spearman (pooled over test rows and
    features, as in the paper), top-k Jaccard, runtime, and 95% percentile bootstrap CIs of
    Pearson and Spearman obtained by resampling test rows (the same resamples for every method
    of a pair, so methods are compared on paired resamples).
``expanded_summary.csv``
    mean over datasets of every metric per (family, bucket, method) with a 95% bootstrap CI
    obtained by resampling datasets.
``expanded_paired.csv``
    ``reference`` (ETFM) minus every other method, per (family, bucket, metric): mean
    difference, 95% CI (paired dataset bootstrap), win rate and a two-sided Wilcoxon p-value.

``ETFM`` is ``ExplainerTFM(r2_threshold=0.9)``, the main method; ``ETFM (no passthrough)`` is the
same model with ``r2_threshold=None`` and ``ETFM (raw)`` its uncorrected output. Here the passthrough
is applied offline to the stored ETFM (no passthrough) predictions: if a linear regression of the base-model scores on the features (fitted on the rows
ETFM sees, no labels or SHAP) reaches R^2 >= ``PASSTHROUGH_R2``, the exact SHAP of that regression,
``coef * (x - mean)``, replaces ETFM's output. The threshold was fixed before seeing the results.

Datasets in ``EXCLUDED`` fail the pre-registered non-degeneracy criterion (base-model AUC >= 0.55)
and are left out of every aggregate (``--include-excluded`` keeps them).

    python scripts/results/expanded_metrics.py [--n-jobs 20] [--n-boot 1000]
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import (  # noqa: E402
    CSV_DIR,
    PICKLES_DIR,
    add_repo_to_path,
    ensure_results_dirs,
    safe_corr,
    safe_spearman,
    top_k_jaccard_similarity,
)

add_repo_to_path()

from explainertfm.datasets import ExpandedDatasets  # noqa: E402
from explainertfm.utils import fit_linear_passthrough  # noqa: E402

FAMILIES = ["random_forest", "xgboost", "mlp", "logreg", "knn"]
# Pre-registered criterion: base-model test AUC >= 0.55. Only this dataset fails it
# (AUC 0.42-0.50 in every family); see .opencode/plans/phase1-expanded-benchmark.md.
EXCLUDED = {"THORACIC SURGERY DATA"}
BUCKETS = ["[3,7)", "[7,11)", "[11,15)"]
METRICS = ["pearson", "spearman", "jaccard"]
RANDOM_STATE = 42
JACCARD_PERC = 1.0 / 3.0
PASSTHROUGH_R2 = 0.9
PASSTHROUGH = "ETFM"
NO_PASSTHROUGH = "ETFM (no passthrough)"
REFERENCES = [PASSTHROUGH]

# Method label -> (file, key). Labels follow make_tables.py.
METHODS: dict[str, tuple[str, str]] = {
    NO_PASSTHROUGH: ("etfm", "explainertfm_statistical+additive"),
    "ETFM (raw)": ("etfm", "explainertfm"),
}
METHODS["ShapPFN"] = ("shappfn", "shappfn")  # optional: only if its predictions exist
for _p in ("mlp", "rfr", "tabpfn"):
    for _n in (2, 4, 6, 8, 10):
        METHODS[f"{_p.upper()}_n{_n}"] = ("surrogates", f"{_p}_n{_n}")


# --------------------------------------------------------------------- bootstrap helpers
def bootstrap_counts(n: int, n_boot: int, seed: int = RANDOM_STATE) -> np.ndarray:
    """``(n_boot, n)`` multiplicities of a row bootstrap (each row sums to ``n``)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot)


def pearson_bootstrap(shap: np.ndarray, pred: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Pooled Pearson of every row resample, from per-row sufficient statistics (exact)."""
    s, p = np.asarray(shap, float), np.asarray(pred, float)
    stats = np.stack(
        [np.full(len(s), s.shape[1], float), s.sum(1), p.sum(1), (s * s).sum(1),
         (p * p).sum(1), (s * p).sum(1)], axis=1)
    n_el, sx, sy, sxx, syy, sxy = (counts @ stats).T
    cov = sxy - sx * sy / n_el
    var = (sxx - sx**2 / n_el) * (syy - sy**2 / n_el)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(var > 0, cov / np.sqrt(var), np.nan)


def _ranks(a: np.ndarray) -> np.ndarray:
    return rankdata(a, method="average")


def spearman_bootstrap(shap: np.ndarray, preds: list[np.ndarray],
                       counts: np.ndarray) -> np.ndarray:
    """Pooled Spearman of every row resample for each prediction: ``(len(preds), n_boot)``.

    The ranks of the ground truth are shared by all methods of the resample.
    """
    out = np.full((len(preds), len(counts)), np.nan)
    rows = np.arange(shap.shape[0])
    for b, c in enumerate(counts):
        idx = np.repeat(rows, c)
        rs = _ranks(shap[idx].ravel())
        rs = rs - rs.mean()
        norm_s = np.sqrt((rs * rs).sum())
        for m, pred in enumerate(preds):
            rp = _ranks(pred[idx].ravel())
            rp = rp - rp.mean()
            den = norm_s * np.sqrt((rp * rp).sum())
            if den > 0:
                out[m, b] = (rs * rp).sum() / den
    return out


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval ignoring NaN resamples (constant predictions)."""
    alpha = 1 - level
    lo, hi = np.nanpercentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# ------------------------------------------------------------------------ per-pair metrics
def pair_metrics(family: str, dataset: str, meta: dict, shap: np.ndarray,
                 predictions: dict[str, np.ndarray], times: dict[str, float],
                 n_boot: int = 1000) -> list[dict]:
    """Rows of ``expanded_per_dataset.csv`` for one (family, dataset) pair."""
    shap = np.asarray(shap, float)
    k = max(1, int(shap.shape[1] * JACCARD_PERC))
    counts = bootstrap_counts(shap.shape[0], n_boot)
    labels = list(predictions)
    preds = [np.asarray(predictions[m], float) for m in labels]
    spear = spearman_bootstrap(shap, preds, counts)
    rows = []
    for i, label in enumerate(labels):
        pred = preds[i]
        p_lo, p_hi = percentile_ci(pearson_bootstrap(shap, pred, counts))
        s_lo, s_hi = percentile_ci(spear[i])
        rows.append({
            "family": family, "dataset": dataset, **meta, "method": label,
            "pearson": safe_corr(pred, shap), "pearson_lo": p_lo, "pearson_hi": p_hi,
            "spearman": safe_spearman(pred, shap), "spearman_lo": s_lo, "spearman_hi": s_hi,
            "jaccard": float(np.mean(top_k_jaccard_similarity(np.abs(pred), np.abs(shap), k=k))),
            "time": times.get(label, np.nan),
        })
    return rows


def apply_passthrough(X_train, X_test, scores, etfm_pred, threshold: float = PASSTHROUGH_R2):
    """``(prediction, r2, passed_through)``: what ``ExplainerTFM(r2_threshold=...)`` returns.

    Offline version used on the stored predictions: the linear fit uses the same rows ETFM is
    fitted on (``X_train`` and ``X_test`` with their scores).
    """
    X_fit = np.vstack([np.asarray(X_train, float), np.asarray(X_test, float)])
    coef, mean, r2 = fit_linear_passthrough(X_fit, scores)
    if not r2 >= threshold:
        return np.asarray(etfm_pred, float), r2, False
    return coef * (np.asarray(X_test, float) - mean), r2, True


def _load_pair(root: Path, family: str, slug: str):
    with open(root / "ground_truth" / family / f"{slug}.pkl", "rb") as f:
        gt = pickle.load(f)
    files = {}
    shappfn = root / "predictions_shappfn" / family / "shappfn" / f"{slug}.pkl"
    if shappfn.exists():
        with open(shappfn, "rb") as f:
            files["shappfn"] = pickle.load(f)
    # ETFM (raw model, quantile transform, no passthrough) and the surrogates come from
    # different runs: ``predictions_qt`` and ``predictions``.
    for kind, folder in (("etfm", "predictions_qt"), ("surrogates", "predictions")):
        with open(root / folder / family / kind / f"{slug}.pkl", "rb") as f:
            files[kind] = pickle.load(f)
    preds = {m: files[kind][key] for m, (kind, key) in METHODS.items()
             if kind in files and key in files[kind]}
    times = {}
    for m, (kind, key) in METHODS.items():
        if kind not in files:
            continue
        t = files[kind].get(f"{key}_time", files[kind].get("explainertfm_time") if kind == "etfm"
                            else None)
        if t is not None:
            times[m] = float(t)
    return gt, preds, times


def load_cluster_etfm(root: Path, family: str, slug: str):
    """Main ETFM prediction from the ``predictions_passthrough_qt`` run, or None if it is missing.

    The run uses the quantile transform and the linear passthrough.

    That run scores ``ExplainerTFM(r2_threshold=0.9)``: the corrected output, or the exact linear
    SHAP where the passthrough fired. Returns ``(prediction, r2, passthrough_active)``.
    """
    path = root / "predictions_passthrough_qt" / family / "etfm" / f"{slug}.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        rec = pickle.load(f)
    return (rec["explainertfm_statistical+additive"], float(rec["passthrough_r2"]),
            bool(rec["passthrough_active"]))


def _worker(root, family, slug, meta, n_boot):
    gt, preds, times = _load_pair(Path(root), family, slug)
    cluster = load_cluster_etfm(Path(root), family, slug)
    if cluster is not None:
        preds[PASSTHROUGH], r2, used = cluster
        source = "cluster"
    else:  # offline fallback: same rule applied to the stored corrected predictions
        preds[PASSTHROUGH], r2, used = apply_passthrough(
            gt["X_train"], gt["X_test"],
            np.concatenate([gt["y_train_scores"], gt["y_test_scores"]]), preds[NO_PASSTHROUGH])
        source = "offline"
    times[PASSTHROUGH] = times.get(NO_PASSTHROUGH, np.nan)  # the linear fit is negligible next to ETFM
    meta = {**meta, "n_test": int(gt["n_test"]), "test_auc": float(gt["test_auc"]),
            "passthrough_r2": r2, "passthrough_used": used, "passthrough_source": source}
    return pair_metrics(family, gt["dataset"], meta, gt["shap"], preds, times, n_boot)


def dataset_meta() -> dict[str, dict]:
    """``{slug: {bucket, d, n}}`` of the frozen registry."""
    from explainertfm.datasets.processing import normalize_name

    registry = ExpandedDatasets().registry
    return {normalize_name(r.dataset): {"bucket": r.bucket, "d": int(r.d), "n": int(r.n)}
            for r in registry.itertuples()}


# --------------------------------------------------------------------- dataset-level stats
def dataset_bootstrap(values: np.ndarray, n_boot: int = 10000, seed: int = RANDOM_STATE,
                      idx: np.ndarray | None = None):
    """Mean of ``values`` (datasets) with a percentile CI from resampling datasets."""
    values = np.asarray(values, float)
    if idx is None:
        idx = np.random.default_rng(seed).integers(0, len(values), size=(n_boot, len(values)))
    means = np.nanmean(values[idx], axis=1)
    lo, hi = percentile_ci(means)
    return float(np.nanmean(values)), lo, hi


def standard_error(values: np.ndarray) -> float:
    """Standard error of the mean across datasets (sample std / sqrt(n)), ignoring NaNs."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan


def summarize(per_dataset: pd.DataFrame, n_boot: int = 10000) -> pd.DataFrame:
    """Dataset-level means, CIs and standard errors per (family, bucket, method, metric).

    ``family == "all"`` averages the families of a dataset first (all five must be present).
    """
    df = per_dataset.copy()
    allf = df.groupby(["dataset", "bucket", "method"], as_index=False)[METRICS].mean()
    allf["family"] = "all"
    df = pd.concat([df, allf], ignore_index=True)
    rows = []
    for (family, bucket), group in _groups(df):
        wide = {m: group.pivot(index="dataset", columns="method", values=m) for m in METRICS}
        n = len(wide["pearson"])
        idx = np.random.default_rng(RANDOM_STATE).integers(0, n, size=(n_boot, n))
        for metric in METRICS:
            for method in wide[metric].columns:
                values = wide[metric][method].to_numpy()
                mean, lo, hi = dataset_bootstrap(values, idx=idx)
                rows.append({"family": family, "bucket": bucket, "method": method,
                             "metric": metric, "mean": mean, "lo": lo, "hi": hi,
                             "sem": standard_error(values), "n_datasets": n})
    return pd.DataFrame(rows)


def _groups(df: pd.DataFrame):
    for family, fam_df in df.groupby("family"):
        yield (family, "all"), fam_df
        for bucket in BUCKETS:
            sub = fam_df[fam_df.bucket == bucket]
            if len(sub):
                yield (family, bucket), sub


def paired_comparison(per_dataset: pd.DataFrame, n_boot: int = 10000,
                      reference: str = "ETFM") -> pd.DataFrame:
    """``reference`` minus every other method over datasets (paired)."""
    df = per_dataset.copy()
    allf = df.groupby(["dataset", "bucket", "method"], as_index=False)[METRICS].mean()
    allf["family"] = "all"
    df = pd.concat([df, allf], ignore_index=True)
    rows = []
    for (family, bucket), group in _groups(df):
        for metric in METRICS:
            wide = group.pivot(index="dataset", columns="method", values=metric)
            n = len(wide)
            idx = np.random.default_rng(RANDOM_STATE).integers(0, n, size=(n_boot, n))
            for method in wide.columns:
                if method == reference:
                    continue
                diff = (wide[reference] - wide[method]).to_numpy()
                ok = np.isfinite(diff)
                mean, lo, hi = dataset_bootstrap(diff, idx=idx)
                try:
                    p = float(wilcoxon(diff[ok]).pvalue) if ok.sum() > 5 and np.any(diff[ok]) \
                        else np.nan
                except ValueError:
                    p = np.nan
                rows.append({
                    "family": family, "bucket": bucket, "metric": metric, "method": method,
                    "diff_mean": mean, "diff_lo": lo, "diff_hi": hi,
                    "win_rate": float(np.mean(np.where(diff[ok] > 0, 1.0,
                                                       np.where(diff[ok] == 0, 0.5, 0.0)))),
                    "wilcoxon_p": p, "n_datasets": int(ok.sum()),
                })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--pickles", default=str(PICKLES_DIR))
    ap.add_argument("--families", nargs="+", default=FAMILIES, choices=FAMILIES)
    ap.add_argument("--datasets", nargs="*", default=None, help="slugs (default: all)")
    ap.add_argument("--include-excluded", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--n-boot", type=int, default=1000, help="row-bootstrap resamples per pair")
    ap.add_argument("--n-boot-datasets", type=int, default=10000)
    ap.add_argument("--out-dir", default=str(CSV_DIR))
    args = ap.parse_args(argv)

    ensure_results_dirs()
    root = Path(args.pickles)
    meta = dataset_meta()
    skip = set() if args.include_excluded else excluded_slugs()
    jobs = []
    for family in args.families:
        for path in sorted((root / "ground_truth" / family).glob("*.pkl")):
            slug = path.stem
            if slug not in meta or slug in skip or (args.datasets and slug not in args.datasets):
                continue
            jobs.append((family, slug))
    print(f"{len(jobs)} (family, dataset) pairs, {args.n_boot} row resamples each", flush=True)
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(_worker)(root, f, s, meta[s], args.n_boot) for f, s in jobs)
    per_dataset = pd.DataFrame([row for rows in results for row in rows])

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_dataset.to_csv(out / "expanded_per_dataset.csv", index=False)
    summarize(per_dataset, args.n_boot_datasets).to_csv(out / "expanded_summary.csv", index=False)
    pd.concat([paired_comparison(per_dataset, args.n_boot_datasets, reference=ref)
               .assign(reference=ref) for ref in REFERENCES], ignore_index=True).to_csv(
        out / "expanded_paired.csv", index=False)
    print(f"wrote {len(per_dataset)} rows to {out}")
    return 0


def excluded_slugs() -> set[str]:
    """Slugs (artifact file stems) of the excluded datasets."""
    from explainertfm.datasets.processing import normalize_name

    return {normalize_name(d) for d in
            (r.dataset for r in ExpandedDatasets().registry.itertuples())
            if ExpandedDatasets.display_name(d) in EXCLUDED}


if __name__ == "__main__":
    sys.exit(main())
