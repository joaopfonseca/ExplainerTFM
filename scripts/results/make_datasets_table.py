"""``datasets_summary.tex``: the datasets of the expanded benchmark, grouped by feature bucket.

Columns: observations ``n``, features ``d``, original number of classes, majority/minority counts
of the binary task actually explained (multiclass targets are binarised majority-vs-rest) and the
imbalance ratio, plus the number of test rows (70/30 split, test capped at 2,000). Class counts
come from the ground-truth artifacts, so they match the data the base models were trained on.
The dataset excluded from the analysis (base-model AUC below 0.55) is left out unless
``--include-excluded`` is given, in which case a dagger marks it; an asterisk marks the datasets
with median-imputed missing values.

    python scripts/results/make_datasets_table.py
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import PICKLES_DIR, TABLES_DIR, add_repo_to_path, pretty_name  # noqa: E402

add_repo_to_path()

from explainertfm.datasets import ExpandedDatasets  # noqa: E402
from explainertfm.datasets.processing import normalize_name  # noqa: E402

from expanded_metrics import EXCLUDED  # noqa: E402

BUCKETS = ["[3,7)", "[7,11)", "[11,15)"]
FAMILY = "logreg"  # any family: the labels are identical across the five artifacts


def tex_escape(text: str) -> str:
    for a, b in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"), ("%", r"\%"),
                 ("#", r"\#"), ("$", r"\$")]:
        text = text.replace(a, b)
    return text


def thousands(value: int) -> str:
    return f"{int(value):,}".replace(",", "{,}")


def dataset_rows(pickles: Path) -> pd.DataFrame:
    """One row per registry dataset with the binary class counts from its artifact."""
    registry = ExpandedDatasets().registry
    rows = []
    for r in registry.itertuples():
        path = pickles / "ground_truth" / FAMILY / f"{normalize_name(r.dataset)}.pkl"
        with open(path, "rb") as f:
            gt = pickle.load(f)
        y = np.concatenate([np.asarray(gt["y_train"]), np.asarray(gt["y_test"])])
        counts = np.sort(np.unique(y, return_counts=True)[1])[::-1]
        rows.append({
            "dataset": r.dataset, "n": int(r.n), "d": int(r.d), "bucket": r.bucket,
            "n_classes": int(r.n_classes), "maj": int(counts[0]), "min": int(counts[-1]),
            "n_test": int(gt["n_test"]), "imputed": bool(r.missing and r.missing > 0),
            "excluded": ExpandedDatasets.display_name(r.dataset) in EXCLUDED,
        })
    return pd.DataFrame(rows)


def summary_tex(df: pd.DataFrame) -> str:
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Dataset & $n$ & $d$ & Classes & Maj/Min & IR & $n_{\mathrm{test}}$ \\"]
    for bucket in BUCKETS:
        sub = df[df.bucket == bucket].sort_values("dataset", key=lambda s: s.map(pretty_name).str.lower())
        lines += [r"\midrule",
                  rf"\multicolumn{{7}}{{l}}{{\emph{{$d \in {bucket}$ ({len(sub)} datasets)}}}} \\"]
        for r in sub.itertuples():
            name = tex_escape(pretty_name(r.dataset))
            if r.excluded:
                name += r"$^\dagger$"
            if r.imputed:
                name += r"$^*$"
            lines.append(
                f"{name} & {thousands(r.n)} & {r.d} & {r.n_classes} & "
                f"{thousands(r.maj)}/{thousands(r.min)} & {r.maj / r.min:.2f} & "
                f"{thousands(r.n_test)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--pickles", default=str(PICKLES_DIR))
    ap.add_argument("--tables-dir", default=str(TABLES_DIR))
    ap.add_argument("--include-excluded", action="store_true")
    args = ap.parse_args(argv)
    df = dataset_rows(Path(args.pickles))
    if not args.include_excluded:
        df = df[~df.excluded]
    out = Path(args.tables_dir) / "datasets_summary.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(summary_tex(df))
    print(f"wrote {out}: {len(df)} datasets "
          f"({df.bucket.value_counts().reindex(BUCKETS).tolist()} per bucket), "
          f"{int(df.imputed.sum())} imputed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
