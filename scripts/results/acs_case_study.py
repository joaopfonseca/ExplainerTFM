"""ACS Public Coverage case study.

Fits a tuned XGBoost classifier on 13 of the 19 ACSPublicCoverage features (Alabama, 2018 1-Year),
computes exact TreeSHAP values and ExplainerTFM attributions for 2,000 test rows, and draws:

* ``case_study_shap_vs_explainertfm.pdf``   SHAP vs ExplainerTFM, top-5 features coloured
* ``case_study_featurewise_comparison.pdf`` dependence plots of the same 5 features
* ``acs_waterfall_{high,low}_agreement.pdf`` vertical waterfalls of two test instances
* ``acs_per_instance_correlation_distribution.pdf``
* ``csv/acs_case_study.csv``                overall and per-feature agreement

Total income (PINCP) is heavy-tailed, and the raw column makes ExplainerTFM disagree with SHAP
(Pearson ~0.2 on these 13 features). The income column is therefore mapped to its training-set
quantile (uniform on [0, 1], fitted on the training rows only) before the classifier is trained, so
SHAP and ExplainerTFM explain the same transformed input (trees are invariant to it, but
ExplainerTFM is not). The dependence plots show the
original dollar values on the x-axis (the transform is monotone).

    python scripts/results/acs_case_study.py [--recompute] [--income-transform quantile|none]
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.model_selection import GridSearchCV, train_test_split  # noqa: E402
from sklearn.preprocessing import QuantileTransformer  # noqa: E402

from _common import (  # noqa: E402
    CACHES_DIR,
    CSV_DIR,
    FIGURES_DIR,
    add_repo_to_path,
    ensure_results_dirs,
    resolve_model_path,
    top_k_jaccard_similarity,
)

add_repo_to_path()

from explainertfm.base import ExplainerTFM  # noqa: E402

RANDOM_STATE = 42
N_TRAIN = N_TEST = 2000
CACHE_VERSION = "acs13-xgb-v1"
TOP_K = 5  # features shown individually in every figure

FEATURES = ["AGEP", "SCHL", "PINCP", "SEX", "DIS", "ESR", "DREM", "MAR", "DEYE", "MIL",
            "CIT", "ESP", "DEAR"]
# Feature meanings follow Ding et al. (2021), "Retiring Adult", appendix B.2.
LABELS = {
    "AGEP": "Age", "SCHL": "Education", "PINCP": "Income", "SEX": "Sex",
    "DIS": "Disability", "ESR": "Employment status", "DREM": "Cognitive difficulty",
    "MAR": "Marital status", "DEYE": "Vision difficulty", "MIL": "Military service",
    "CIT": "Citizenship", "ESP": "Parents' employment", "DEAR": "Hearing difficulty",
}
VALUE_LABELS = {
    "SEX": {1: "Male", 2: "Female"},
    "DIS": {1: "With", 2: "Without"},
    "DREM": {1: "Yes", 2: "No"}, "DEYE": {1: "Yes", 2: "No"}, "DEAR": {1: "Yes", 2: "No"},
    "MAR": {1: "Married", 2: "Widowed", 3: "Divorced", 4: "Separated", 5: "Never married"},
    "ESR": {0: "N/A", 1: "Employed", 2: "Employed, away", 3: "Unemployed", 4: "Armed forces",
            5: "Armed forces, away", 6: "Not in labor force"},
    "MIL": {0: "N/A", 1: "Active duty", 2: "Past service", 3: "Training only", 4: "Never served"},
    "CIT": {1: "Born in U.S.", 2: "Born in territory", 3: "Born abroad, U.S. parent",
            4: "Naturalized", 5: "Not a citizen"},
}
BLUE, RED, ORANGE, GREY = "#1f77b4", "#d62728", "#ff7f0e", "#8c8c8c"


# ---------------------------------------------------------------------------- data and models
def load_acs_data():
    from folktables import ACSDataSource, ACSPublicCoverage
    data_source = ACSDataSource(survey_year="2018", horizon="1-Year", survey="person")
    acs_data = data_source.get_data(states=["AL"], download=True)
    df, y, _ = ACSPublicCoverage.df_to_pandas(acs_data)
    return df[FEATURES], y.values.squeeze()


def transform_income(X_train: pd.DataFrame, X_test: pd.DataFrame, kind: str = "quantile"):
    """Copies of the frames with PINCP mapped to its training quantile (``kind='none'``: as is)."""
    X_train, X_test = X_train.copy(), X_test.copy()
    if kind == "quantile":
        qt = QuantileTransformer(n_quantiles=200, output_distribution="uniform",
                                 random_state=0).fit(X_train[["PINCP"]])
        X_train["PINCP"] = qt.transform(X_train[["PINCP"]]).ravel()
        X_test["PINCP"] = qt.transform(X_test[["PINCP"]]).ravel()
    elif kind != "none":
        raise ValueError(f"unknown income transform {kind!r}")
    return X_train, X_test


def train_model(X_train, y_train):
    """Fit the XGBoost classifier of the case study (hyperparameters tuned by 3-fold CV)."""
    from xgboost import XGBClassifier
    search = GridSearchCV(
        estimator=XGBClassifier(random_state=RANDOM_STATE, n_jobs=1, enable_categorical=False),
        param_grid={
            "max_depth": [2, 3, 5],
            "n_estimators": [100, 300],
            "learning_rate": [0.05, 0.1],
        },
        cv=3,
        n_jobs=16,
        scoring="f1_macro",
    )
    search.fit(X_train, y_train)
    print(f"Best parameters: {search.best_params_}")
    return search.best_estimator_


def compute_shap(clf, X_train, X_test):
    """Exact interventional TreeSHAP of the predicted probability of the positive class.

    The background is the whole training set, so the values satisfy
    ``sum(SHAP) + base_value = predict_proba`` and the base value is the mean training score.
    """
    masker = shap.maskers.Independent(X_train, max_samples=len(X_train))
    explainer = shap.TreeExplainer(clf, data=masker, feature_perturbation="interventional",
                                   model_output="probability")
    values = explainer.shap_values(X_test)
    return np.asarray(values), float(np.ravel(explainer.expected_value)[0])


def compute_explainertfm(X_train, X_test, y_train_scores, y_test_scores):
    xai = ExplainerTFM(
        model_path=resolve_model_path(),
        random_state=RANDOM_STATE,
        inference_precision=torch.float32,
        r2_threshold=None,
    )
    xai.fit(pd.concat([X_train, X_test], axis=0).values,
            np.concatenate([y_train_scores, y_test_scores], axis=0))
    exp_values = xai.predict(X_test.values, y_test_scores)
    return xai.apply_correction(y_test_scores, exp_values, kind=["statistical", "additive"])


def compute_results(income_transform: str) -> dict:
    print("Loading ACS data...")
    df, y = load_acs_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=N_TEST, random_state=RANDOM_STATE)
    X_train, _, y_train, _ = train_test_split(
        X_train, y_train, train_size=N_TRAIN, random_state=RANDOM_STATE)
    X_test_raw = X_test.copy()
    X_train, X_test = transform_income(X_train, X_test, income_transform)

    print("Training model...")
    clf = train_model(X_train, y_train)
    train_scores = clf.predict_proba(X_train)[:, -1]
    test_scores = clf.predict_proba(X_test)[:, -1]

    print("Computing SHAP...")
    shap_values, base_value = compute_shap(clf, X_train, X_test)
    print("Computing ExplainerTFM...")
    etfm_values = compute_explainertfm(X_train, X_test, train_scores, test_scores)
    return {
        "version": CACHE_VERSION, "income_transform": income_transform,
        "X_test": X_test, "X_test_raw": X_test_raw, "scores": test_scores,
        "shap_values": shap_values, "etfm_values": etfm_values, "base_value": base_value,
    }


# ---------------------------------------------------------------------------- analysis helpers
def top_features(shap_values: np.ndarray, k: int = TOP_K) -> list[int]:
    """Column indices of the ``k`` features with the largest mean |SHAP| (descending)."""
    return list(np.argsort(-np.abs(shap_values).mean(axis=0))[:k])


def select_instances(shap_vals, etfm_vals, n_high=1, n_low=1):
    """Select high- and low-agreement instances.

    High agreement: maximum positive Pearson r among instances with >50% sign agreement.
    Low agreement: minimum Pearson r among instances with <=50% sign agreement.
    This ensures the selected instances are visually meaningful extremes rather than
    sign-inverted cases that still correlate strongly in absolute terms.
    """
    per_instance_corr, sign_agreement_frac = [], []
    for i in range(len(shap_vals)):
        r, _ = pearsonr(shap_vals[i], etfm_vals[i])
        per_instance_corr.append(r)
        signs_match = (np.sign(shap_vals[i]) == np.sign(etfm_vals[i])) | (
            (shap_vals[i] == 0) & (etfm_vals[i] == 0))
        sign_agreement_frac.append(signs_match.mean())
    per_instance_corr = np.array(per_instance_corr)
    sign_agreement_frac = np.array(sign_agreement_frac)

    high_candidates = np.where(sign_agreement_frac > 0.5)[0]
    if len(high_candidates) == 0:
        high_candidates = np.arange(len(per_instance_corr))
    high_idx = high_candidates[np.argsort(per_instance_corr[high_candidates])[-n_high:][::-1]]

    low_candidates = np.where(sign_agreement_frac <= 0.5)[0]
    if len(low_candidates) == 0:
        low_candidates = np.arange(len(per_instance_corr))
    low_idx = low_candidates[np.argsort(per_instance_corr[low_candidates])[:n_low]]
    return high_idx, low_idx, per_instance_corr


def waterfall_steps(base: float, values: np.ndarray, order: list[int], k: int = TOP_K):
    """Bars of a vertical waterfall: ``[(column, delta, start)]`` for the top ``k`` features of
    ``order``, then ``(None, sum of the rest, start)``; the final level is ``base + sum(values)``.
    """
    steps, level = [], float(base)
    for j in order[:k]:
        steps.append((int(j), float(values[j]), level))
        level += float(values[j])
    rest = [j for j in range(len(values)) if j not in set(order[:k])]
    if rest:
        delta = float(np.sum(values[rest]))
        steps.append((None, delta, level))
        level += delta
    return steps, level


def format_value(feature: str, value: float) -> str:
    """Short text of a feature value for the waterfall tick labels."""
    if feature == "PINCP":
        return f"${value / 1000:.0f}k"
    if feature == "SCHL":
        v = int(value)
        return ("< HS" if v <= 15 else "HS" if v == 16 else "GED" if v == 17
                else "Some college" if v <= 19 else "Associate" if v == 20
                else "Bachelor" if v == 21 else "Graduate")
    if feature in VALUE_LABELS:
        return VALUE_LABELS[feature].get(int(value), str(int(value)))
    return str(int(value))


# ---------------------------------------------------------------------------- figures
def plot_scatter(shap_values, etfm_values, top, path):
    with plt.rc_context({"font.family": "serif", "font.size": 18, "axes.labelsize": 18,
                         "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 15,
                         "axes.grid": False}):
        fig, ax = plt.subplots(figsize=(7.5, 5))
        rest = [j for j in range(shap_values.shape[1]) if j not in top]
        for j in rest:  # greyed features: fainter than the highlighted ones
            ax.scatter(shap_values[:, j], etfm_values[:, j], s=20, alpha=0.06, color=GREY,
                       linewidths=0, rasterized=True)
        handles = []
        for rank, j in enumerate(top):
            color = f"C{rank}"
            ax.scatter(shap_values[:, j], etfm_values[:, j], s=20, alpha=0.25, color=color,
                       linewidths=0, rasterized=True)
            handles.append(Line2D([0], [0], marker="o", color=color, linestyle="", markersize=6,
                                  label=LABELS[FEATURES[j]]))
        handles.append(Line2D([0], [0], marker="o", color=GREY, linestyle="", markersize=6,
                              alpha=0.5, label=f"Other features ({len(rest)})"))
        reg = LinearRegression().fit(shap_values.reshape(-1, 1), etfm_values.reshape(-1, 1))
        x = np.linspace(shap_values.min(), shap_values.max(), 100).reshape(-1, 1)
        ax.plot(x.ravel(), reg.predict(x).ravel(), color="C5", linestyle="--", linewidth=1.5)
        ax.legend(handles=handles, frameon=False, bbox_to_anchor=(0.97, 0.5), loc="center left")
        ax.set_xlabel("SHAP")
        ax.set_ylabel("ExplainerTFM")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    print("Saved", path)


def binned_mean(x: np.ndarray, y: np.ndarray, n_bins: int = 40, max_unique: int = 30):
    """Mean of ``y`` per distinct ``x`` (few distinct values) or per quantile bin of ``x``."""
    if len(np.unique(x)) <= max_unique:
        keys = np.unique(x)
        return keys, np.array([y[x == k].mean() for k in keys])
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    which = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    used = [b for b in range(len(edges) - 1) if np.any(which == b)]
    return (np.array([x[which == b].mean() for b in used]),
            np.array([y[which == b].mean() for b in used]))


def plot_featurewise(X_raw, shap_values, etfm_values, top, path, sigma=1.0):
    n = len(top)
    with plt.rc_context({"font.family": "serif", "font.size": 15, "axes.labelsize": 15,
                         "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 15}):
        fig, axes = plt.subplots(1, n, figsize=(3.9 * n, 3.9), sharey=False)
        for ax, j in zip(axes, top):
            name = FEATURES[j]
            xv = X_raw[name].to_numpy(float)
            categorical = len(np.unique(xv)) <= 10
            for off, vals, color, label in ((-0.12, shap_values, BLUE, "SHAP"),
                                            (0.12, etfm_values, ORANGE, "ExplainerTFM")):
                if categorical:
                    codes = np.unique(xv)
                    pos = np.searchsorted(codes, xv)
                    rng = np.random.default_rng(0)
                    ax.scatter(pos + off + rng.normal(0, 0.03, len(pos)), vals[:, j], s=8,
                               alpha=0.15, color=color, linewidths=0, rasterized=True)
                    means = [vals[pos == p, j].mean() for p in range(len(codes))]
                    ax.plot(np.arange(len(codes)) + off, means, "o-", color=color, markersize=6,
                            linewidth=1.5, label=label)
                else:
                    ax.scatter(xv, vals[:, j], s=8, alpha=0.12, color=color, linewidths=0,
                               rasterized=True)
                    gx, gy = binned_mean(xv, vals[:, j])
                    ax.plot(gx, gaussian_filter1d(gy, sigma=sigma), color=color, linewidth=2,
                            label=label)
            if categorical:
                codes = np.unique(xv)
                ax.set_xticks(np.arange(len(codes)))
                ax.set_xticklabels([VALUE_LABELS.get(name, {}).get(int(c), str(int(c)))
                                    for c in codes], rotation=30, ha="right")
            ax.set_xlabel(LABELS[name])
            if name == "PINCP":
                ax.xaxis.set_major_formatter(FuncFormatter(
                    lambda v, _: f"${v / 1000:.0f}k"))
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Attribution")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 1.03))
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(path)
        plt.close(fig)
    print("Saved", path)


def plot_waterfall(idx, shap_values, etfm_values, X_raw, base, score, path):
    """Vertical waterfall of one instance: base value -> top-5 features -> other features -> sum.

    Both panels use the feature order of the SHAP values; the dashed line is the model's score.
    """
    order = list(np.argsort(-np.abs(shap_values[idx])))
    names_x = []
    for j in order[:TOP_K]:
        f = FEATURES[j]
        names_x.append(f"{LABELS[f]}\n({format_value(f, X_raw.iloc[idx][f])})")
    names_x.append(f"Other features\n({len(FEATURES) - TOP_K})")
    panels = []
    for vals in (shap_values[idx], etfm_values[idx]):
        panels.append(waterfall_steps(base, vals, order))
    lo = min(0.0, min(min(s[2], s[2] + s[1]) for steps, _ in panels for s in steps),
             min(end for _, end in panels))
    hi = max(max(max(s[2], s[2] + s[1]) for steps, _ in panels for s in steps),
             max(end for _, end in panels), base, score)
    pad = 0.06 * (hi - lo)
    with plt.rc_context({"font.family": "serif", "font.size": 13, "axes.labelsize": 14,
                         "xtick.labelsize": 11, "ytick.labelsize": 12}):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
        for ax, (steps, end), title in zip(axes, panels, ["SHAP", "ExplainerTFM"]):
            xs = np.arange(len(steps) + 2)
            ax.bar(0, base, color="#b0b0b0", edgecolor="black", linewidth=0.5, width=0.7)
            ax.text(0, base + pad * 0.25, f"{base:.2f}", ha="center", va="bottom", fontsize=11)
            level = base
            for x, (_, delta, start) in zip(xs[1:], steps):
                ax.bar(x, delta, bottom=start, color=BLUE if delta >= 0 else RED,
                       edgecolor="black", linewidth=0.5, width=0.7)
                ax.plot([x - 1 + 0.35, x - 0.35], [start, start], color="black", linewidth=0.6)
                ax.text(x, max(start, start + delta) + pad * 0.25, f"{delta:+.2f}",
                        ha="center", va="bottom", fontsize=11)
                level = start + delta
            ax.plot([xs[-2] + 0.35, xs[-1] - 0.35], [level, level], color="black", linewidth=0.6)
            ax.bar(xs[-1], end, color="#b0b0b0", edgecolor="black", linewidth=0.5, width=0.7)
            ax.text(xs[-1], end + pad * 0.25, f"{end:.2f}", ha="center", va="bottom", fontsize=11)
            ax.axhline(score, color="black", linestyle="--", linewidth=0.9)
            ax.set_xticks(xs)
            ax.set_xticklabels(["E[f(X)]"] + names_x + ["Total"], rotation=35, ha="right")
            ax.set_title(title)
            ax.set_ylim(lo - pad, hi + 3 * pad)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Predicted probability of public coverage")
        fig.legend([Line2D([0], [0], color="black", linestyle="--", linewidth=0.9)],
                   ["Model prediction f(x)"], loc="upper center", frameon=False, ncol=1,
                   bbox_to_anchor=(0.5, 1.02))
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    print("Saved", path)


def plot_distribution(per_corr, high, low, path):
    plt.figure(figsize=(8, 4))
    plt.hist(per_corr, bins=50, edgecolor="black", alpha=0.7)
    plt.axvline(per_corr[high], color="green", linestyle="--", linewidth=2,
                label=f"High agreement (r={per_corr[high]:.2f})")
    plt.axvline(per_corr[low], color="red", linestyle="--", linewidth=2,
                label=f"Low agreement (r={per_corr[low]:.2f})")
    plt.xlabel("Per-Instance Pearson Correlation (SHAP vs. ExplainerTFM)")
    plt.ylabel("Count")
    plt.title("Distribution of Instance-Level Agreement on ACS Public Coverage")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved", path)


def summary_frame(shap_values, etfm_values, base_value) -> pd.DataFrame:
    k = max(1, int(len(FEATURES) / 3))
    rows = [{"scope": "overall", "feature": "all",
             "pearson": pearsonr(shap_values.ravel(), etfm_values.ravel())[0],
             "spearman": spearmanr(shap_values.ravel(), etfm_values.ravel())[0],
             "jaccard": float(np.mean(top_k_jaccard_similarity(shap_values, etfm_values, k=k))),
             "mean_abs_shap": float(np.abs(shap_values).mean()), "base_value": base_value}]
    for j, f in enumerate(FEATURES):
        rows.append({"scope": "feature", "feature": f,
                     "pearson": pearsonr(shap_values[:, j], etfm_values[:, j])[0],
                     "spearman": spearmanr(shap_values[:, j], etfm_values[:, j])[0],
                     "mean_abs_shap": float(np.abs(shap_values[:, j]).mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--recompute", action="store_true", help="ignore the cached results")
    ap.add_argument("--income-transform", default="quantile", choices=["quantile", "none"])
    args = ap.parse_args(argv)

    ensure_results_dirs()
    cache_path = CACHES_DIR / f"acs_case_study_{CACHE_VERSION}_{args.income_transform}.pkl"
    if cache_path.exists() and not args.recompute:
        print("Loading cached results...")
        with open(cache_path, "rb") as f:
            res = pickle.load(f)
    else:
        res = compute_results(args.income_transform)
        with open(cache_path, "wb") as f:
            pickle.dump(res, f)
        print(f"Cached results to {cache_path}")

    shap_values, etfm_values = res["shap_values"], res["etfm_values"]
    X_raw, base, scores = res["X_test_raw"], res["base_value"], res["scores"]
    print(f"max |sum(SHAP) + base - score| = "
          f"{np.abs(shap_values.sum(axis=1) + base - scores).max():.3f}")

    summary = summary_frame(shap_values, etfm_values, base)
    summary.to_csv(CSV_DIR / "acs_case_study.csv", index=False)
    print(summary.round(3).to_string(index=False))

    top = top_features(shap_values)
    print("Top features by mean |SHAP|:", [FEATURES[j] for j in top])

    plot_scatter(shap_values, etfm_values, top, FIGURES_DIR / "case_study_shap_vs_explainertfm.pdf")
    plot_featurewise(X_raw, shap_values, etfm_values, top,
                     FIGURES_DIR / "case_study_featurewise_comparison.pdf")

    high_idx, low_idx, per_corr = select_instances(shap_values, etfm_values)
    print(f"High agreement instance: idx={high_idx[0]}, r={per_corr[high_idx[0]]:.3f}")
    print(f"Low agreement instance:  idx={low_idx[0]}, r={per_corr[low_idx[0]]:.3f}")
    for tag, idx in (("high", high_idx[0]), ("low", low_idx[0])):
        plot_waterfall(idx, shap_values, etfm_values, X_raw, base, scores[idx],
                       FIGURES_DIR / f"acs_waterfall_{tag}_agreement.pdf")
    plot_distribution(per_corr, high_idx[0], low_idx[0],
                      FIGURES_DIR / "acs_per_instance_correlation_distribution.pdf")


if __name__ == "__main__":
    main()
