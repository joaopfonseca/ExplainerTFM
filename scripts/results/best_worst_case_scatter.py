"""Scatter of exact SHAP against ExplainerTFM attributions for single datasets.

One figure per dataset: every test row and feature is a point (SHAP on x, the ExplainerTFM
attribution on y, one colour per feature) with a least-squares line through all points. Used
for the best and worst cases of the main method (``r2_threshold=0.9`` run, the ``ETFM`` row of
the benchmark) with one base-model family.

    python scripts/results/best_worst_case_scatter.py \
        --family xgboost --datasets "WHOLESALE CUSTOMERS" "ECOLI"

Outputs ``notebooks/paper_results/figures/<dataset>_<family>_shap_vs_explainertfm.pdf``.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import FIGURES_DIR, PICKLES_DIR, add_repo_to_path, safe_corr  # noqa: E402

add_repo_to_path()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

from explainertfm.datasets import ExpandedDatasets  # noqa: E402
from explainertfm.datasets.processing import normalize_name  # noqa: E402

AXES_MARGINS = {"left": 0.15, "right": 0.60, "bottom": 0.17, "top": 0.97}
PRED_KEY = "explainertfm_statistical+additive"  # corrected output, or linear SHAP where passed through


# Datasets whose cached columns are anonymous (V1..V7, 0..3). Names follow the UCI attribute lists;
# the order was checked against the first rows and value ranges of the cached data.
FEATURE_NAMES = {
    "wholesalecustomers": ["Region", "Fresh", "Milk", "Grocery", "Frozen", "Detergents/Paper",
                           "Delicatessen"],
    "banknoteauthentication": ["Variance", "Skewness", "Curtosis", "Entropy"],
}


def feature_labels(dataset: str) -> list[str]:
    if normalize_name(dataset) in FEATURE_NAMES:
        return FEATURE_NAMES[normalize_name(dataset)]
    frame = ExpandedDatasets(names=[dataset]).download()[dataset]
    return [str(c).replace("_", " ") for c in frame.drop(columns="target").columns]


def load_pair(family: str, dataset: str):
    slug = normalize_name(dataset)
    with open(PICKLES_DIR / "ground_truth" / family / f"{slug}.pkl", "rb") as f:
        gt = pickle.load(f)
    with open(PICKLES_DIR / "predictions_passthrough_qt" / family / "etfm" / f"{slug}.pkl", "rb") as f:
        pred = pickle.load(f)
    return gt["shap"], pred[PRED_KEY], bool(pred["passthrough_active"])


def plot(dataset: str, family: str, out_dir: Path, font_size: int = 18) -> Path:
    shap_values, etfm, passthrough = load_pair(family, dataset)
    names = feature_labels(dataset)
    assert shap_values.shape == etfm.shape and shap_values.shape[1] == len(names)
    pearson = safe_corr(shap_values.ravel(), etfm.ravel())
    print(f"{dataset} / {family}: n_test={len(shap_values)} d={len(names)} passthrough={passthrough} "
          f"pooled Pearson={pearson:.3f} Spearman={spearmanr(shap_values.ravel(), etfm.ravel())[0]:.3f}")

    plt.rcParams.update({"font.family": "serif", "font.size": font_size})
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for i, name in enumerate(names):
        sns.scatterplot(x=shap_values[:, i], y=etfm[:, i], label=name, s=20, alpha=0.25, ax=ax)
    handles, labels = ax.get_legend_handles_labels()
    opaque = [Line2D([0], [0], marker="o", color=h.get_facecolor()[0], linestyle="", markersize=6)
              for h in handles]
    reg = LinearRegression().fit(shap_values.reshape(-1, 1), etfm.reshape(-1, 1))
    x = np.linspace(shap_values.min(), shap_values.max(), 100).reshape(-1, 1)
    sns.lineplot(x=x.ravel(), y=reg.predict(x).ravel(), color="C4", linestyle="--", ax=ax)
    ax.legend(opaque, labels, title=None, bbox_to_anchor=(0.95, 0.5), loc="center left", ncol=1,
              frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("SHAP")
    ax.set_ylabel("ExplainerTFM")
    # fixed layout (no tight_layout) so the plotting area has the same size in every figure,
    # whatever the width of the legend labels
    fig.subplots_adjust(**AXES_MARGINS)
    out = out_dir / f"{normalize_name(dataset)}_{family}_shap_vs_explainertfm.pdf"
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--family", default="xgboost")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--out-dir", default=str(FIGURES_DIR))
    ap.add_argument("--font-size", type=int, default=18)
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        plot(dataset, args.family, out_dir, args.font_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
