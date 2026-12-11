"""Average wall-clock seconds to estimate 1000 feature attributions, per method and base model.

One attribution is one (test row, feature) cell, so a dataset explained with ``n_test`` rows and
``d`` features produces ``n_test * d`` attributions. Per dataset and family::

    seconds_per_1000 = 1000 * time / (n_test * d)

then averaged over the datasets (SEM across datasets in the CSV). What each time covers:

- ETFM: fit on the background plus predict on the test rows (raw model).
- Surrogates (MLP, RF, TabPFN): SHAP labels of the n sampled rows plus fit and predict of the
  per-feature surrogates.
- ShapPFN: sampling the context, fitting and explaining the test rows (one forward pass).
- SHAP (exact): exact SHAP of the test rows.

Sources. The timing run is ``<PICKLES_DIR>/timing_lotus`` (every method on the lotus node:
``scripts/slurm/{evaluate_etfm,evaluate_surrogates,time_shap,time_shappfn}.SLURM``). A method is
read from it only when it is complete (all 45 datasets x 5 families); otherwise it falls back to
the earlier runs (ETFM/surrogates: ``expanded_per_dataset.csv``; SHAP: the ground-truth
artifacts; ShapPFN: ``predictions_shappfn``) and the CSV column ``source`` says ``legacy``.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import CSV_DIR, PICKLES_DIR, TABLES_DIR, ensure_results_dirs  # noqa: E402

FAMILIES = ["random_forest", "xgboost", "mlp", "logreg", "knn"]
LABELS = {"random_forest": "RF", "xgboost": "XGB", "mlp": "MLP", "logreg": "LR", "knn": "k-NN"}
SURROGATES = {"MLP": "mlp", "RFR": "rfr", "TABPFN": "tabpfn"}
METHODS = ([("SHAP (exact)", "SHAP"), ("ETFM", "ETFM (raw)")]
           + [(f"{name} ($n={n}$)", f"{key}_n{n}")
              for name, key in (("MLP", "MLP"), ("RF", "RFR"), ("TabPFN", "TABPFN"))
              for n in (2, 6, 10)]
           + [("ShapPFN", "ShapPFN")])
LOTUS = PICKLES_DIR / "timing_lotus"


def slug(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


def _read(path: Path, key: str):
    if not path.exists():
        return np.nan
    with open(path, "rb") as f:
        return float(pickle.load(f).get(key, np.nan))


def lotus_times(family: str, dataset: str) -> dict:
    s = slug(dataset)
    out = {"SHAP": _read(LOTUS / "ground_truth" / family / f"{s}.pkl", "shap_time"),
           "ETFM (raw)": _read(LOTUS / family / "etfm" / f"{s}.pkl", "explainertfm_time"),
           "ShapPFN": _read(LOTUS / "shappfn_dir" / family / "shappfn" / f"{s}.pkl",
                            "shappfn_time")}
    path = LOTUS / "surrogates_dir" / family / "surrogates" / f"{s}.pkl"
    for label, key in SURROGATES.items():
        for n in (2, 6, 10):
            out[f"{label}_n{n}"] = _read(path, f"{key}_n{n}_time")
    return out


def legacy_times(family: str, dataset: str, per_dataset: pd.DataFrame) -> dict:
    s = slug(dataset)
    out = {}
    with open(PICKLES_DIR / "ground_truth" / family / f"{s}.pkl", "rb") as f:
        out["SHAP"] = float(pickle.load(f)["shap_time"])
    out["ShapPFN"] = _read(PICKLES_DIR / "predictions_shappfn" / family / "shappfn" / f"{s}.pkl",
                           "shappfn_time")
    rows = per_dataset[(per_dataset.family == family) & (per_dataset.dataset == dataset)]
    out.update(dict(zip(rows.method, rows.time)))
    return out


def main():
    ensure_results_dirs()
    per_dataset = pd.read_csv(CSV_DIR / "expanded_per_dataset.csv")
    pairs = per_dataset[["family", "dataset", "n_test", "d"]].drop_duplicates()
    records = []
    for p in pairs.itertuples():
        lotus, legacy = lotus_times(p.family, p.dataset), legacy_times(p.family, p.dataset,
                                                                        per_dataset)
        for method in {m for _, m in METHODS}:
            records.append({"family": p.family, "dataset": p.dataset, "method": method,
                            "n_attr": p.n_test * p.d, "lotus": lotus.get(method, np.nan),
                            "legacy": legacy.get(method, np.nan)})
    df = pd.DataFrame(records)
    n_pairs = len(pairs)
    source = {m: ("lotus" if df[df.method == m].lotus.notna().sum() == n_pairs else "legacy")
              for _, m in METHODS}
    df["time"] = [r.lotus if source[r.method] == "lotus" else r.legacy for r in df.itertuples()]
    df["sec_per_1000"] = 1000.0 * df["time"] / df["n_attr"]

    rows = []
    for label, key in METHODS:
        sub = df[df.method == key]
        row = {"method": label, "source": source[key]}
        for fam in FAMILIES:
            row[LABELS[fam]] = sub[sub.family == fam].sec_per_1000.mean()
        row["All"] = sub.sec_per_1000.mean()
        row["All (SEM)"] = sub.groupby("dataset").sec_per_1000.mean().sem()
        row["datasets"] = sub.dataset.nunique()
        row["lotus_pairs"] = int(sub.lotus.notna().sum())
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(CSV_DIR / "runtime_per_1000_attributions.csv", index=False)

    cols = [LABELS[f] for f in FAMILIES] + ["All"]
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             "Method & " + " & ".join(cols) + r" \\", r"\midrule"]
    for _, r in out.iterrows():
        lines.append(f"{r['method']} & " + " & ".join(f"{r[c]:.2f}" for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES_DIR / "runtime_per_1000_attributions.tex").write_text("\n".join(lines) + "\n")
    print(out.drop(columns=["datasets"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
