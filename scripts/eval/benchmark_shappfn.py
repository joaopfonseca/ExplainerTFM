"""ShapPFN (Sena & Azevedo, arXiv 2603.29946) as a few-sample surrogate baseline.

ShapPFN is a self-explaining tabular classifier: its output is ``base + sum_j phi_j``. To use it
as an explainer of a black box it is fitted on the black box's predictions and its own
attributions are read as the estimate. The protocol is the one of ``benchmark_checkpoints.py``:

- the explained rows are the same ``X_test`` ExplainerTFM explains, scored against the same
  ground truth;
- ExplainerTFM is fitted on ``concat([X_train, X_test])`` with the black box scores; ShapPFN gets
  the same rows, sub-sampled to ``--context-size`` (200, the largest context it was trained
  on) and labelled with the black box's predicted class (``score >= 0.5``), because it is a
  classifier and takes integer labels. The sample is stratified so both classes appear when the
  pool has both, and it is drawn with ``--random-state``;
- no correction is applied to the output.

The attribution is the contribution to the log-odds of the positive class,
``phi[:, :, 1] - phi[:, :, 0]`` (the convention of the repository's own one-vs-all wrapper).
The code and weights are not redistributed here: clone https://github.com/kunumi/ShapPFN into
``third_party/ShapPFN`` and put ``shappfn.pth`` (Hugging Face ``Kunumi/ShapPFN``) next to it.

    python scripts/eval/benchmark_shappfn.py --results-pkl notebooks/paper_results/pickles/ground_truth/xgboost \
        --save-predictions notebooks/paper_results/pickles/predictions_shappfn/xgboost/shappfn
"""

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import (  # noqa: E402
    LOGS_DIR,
    REPO_ROOT,
    load_results,
    safe_corr,
    safe_spearman,
    shard_items,
    top_k_jaccard_similarity,
    write_pickle_atomic,
)

DEFAULT_DIR = REPO_ROOT / "third_party" / "ShapPFN"
# Architecture of the released checkpoint (the repository's defaults; verified on the state dict).
ARCH = dict(embedding_size=96, num_attention_heads=4, mlp_hidden_size=192, num_layers=3,
            num_outputs=2)


def load_shappfn(directory, device):
    """``ShapPFNClassifier`` class and the released model, loaded from ``directory``."""
    directory = Path(directory)
    spec = importlib.util.spec_from_file_location(
        "shappfn_model", directory / "src" / "models" / "shappfn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.ShapPFNModel(**ARCH)
    state = torch.load(directory / "shappfn.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return module.ShapPFNClassifier, model.eval(), device


def sample_context(X, labels, size, seed):
    """Up to ``size`` rows, stratified by label so that both classes are present if possible."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    if n <= size:
        return np.arange(n)
    idx = []
    classes = [c for c in (0, 1) if (labels == c).any()]
    for c in classes:
        pool = np.flatnonzero(labels == c)
        idx.extend(rng.choice(pool, size=min(len(pool), max(1, size * len(pool) // n)),
                              replace=False))
    rest = np.setdiff1d(np.arange(n), idx)
    idx.extend(rng.choice(rest, size=size - len(idx), replace=False))
    return np.sort(np.asarray(idx))


def explain(classifier_cls, model, device, X_fit, y_fit, X_test, context_size, seed):
    """Attributions of ``X_test`` (log-odds of the positive class); ``None`` if undefined."""
    labels = (np.asarray(y_fit) >= 0.5).astype(int)
    idx = sample_context(X_fit, labels, context_size, seed)
    if len(np.unique(labels[idx])) < 2:  # the black box predicts a single class: no task to fit
        return None, int(len(idx))
    clf = classifier_cls(model, device).fit(np.asarray(X_fit, float)[idx], labels[idx])
    values = clf.explain(np.asarray(X_test, float)).values  # (n_test, d, 2)
    return values[:, :, 1] - values[:, :, 0], int(len(idx))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-pkl", required=True,
                        help="Ground-truth artifact directory (one pickle per dataset).")
    parser.add_argument("--shappfn-dir", default=str(DEFAULT_DIR))
    parser.add_argument("--output", default=str(LOGS_DIR / "shappfn_benchmark.csv"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--context-size", type=int, default=200)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--jaccard-perc", type=float, default=1.0 / 3.0)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--shard", default=None, help="i/N: every N-th dataset.")
    parser.add_argument("--save-predictions", default=None, metavar="DIR",
                        help="Store DIR/<dataset>.pkl with keys shappfn and shappfn_time.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    results = load_results(args.results_pkl)
    device = torch.device(args.device)
    classifier_cls, model, _ = load_shappfn(args.shappfn_dir, device)
    names = shard_items(args.datasets or sorted(results.keys()), args.shard)

    rows = []
    print(f"{'dataset':26s} {'ctx':>4s} {'corr':>7s} {'jaccard':>8s}", flush=True)
    for name in names:
        slug = "".join(c for c in name.lower() if c.isalnum())
        path = Path(args.save_predictions) / f"{slug}.pkl" if args.save_predictions else None
        if path is not None and args.resume and path.exists():
            print(f"skip {name} (predictions exist)", flush=True)
            continue
        r = results[name]
        X_test, y_test = r["X_test"], r["y_test_scores"]
        X_fit = np.concatenate([r["X_train"], X_test], axis=0)
        y_fit = np.concatenate([r["y_train_scores"], y_test], axis=0)
        shap_ref = r["shap"]
        k = max(1, int(X_test.shape[1] * args.jaccard_perc))

        corr = spearman = jac = float("nan")
        t0 = time.time()
        try:
            phi, ctx = explain(classifier_cls, model, device, X_fit, y_fit, X_test,
                               args.context_size, args.random_state)
            elapsed = time.time() - t0
            degenerate = phi is None
            if degenerate:
                phi = np.zeros_like(shap_ref, dtype=float)
            if path is not None:
                write_pickle_atomic(path, {"dataset": name, "shappfn": phi,
                                           "shappfn_time": elapsed, "context_size": ctx,
                                           "degenerate": degenerate})
            corr = safe_corr(phi, shap_ref)
            spearman = safe_spearman(phi, shap_ref)
            jac = float(np.mean(top_k_jaccard_similarity(np.abs(phi), np.abs(shap_ref), k=k)))
        except Exception as exc:  # noqa: BLE001
            ctx, elapsed, degenerate = 0, float("nan"), False
            print(f"  !! {name} failed: {type(exc).__name__}: {exc}", flush=True)
        rows.append({"dataset": name, "corr": corr, "spearman": spearman, "jaccard": jac,
                     "context": ctx, "degenerate": degenerate, "time": elapsed})
        print(f"{name:26s} {ctx:4d} {corr:7.3f} {jac:8.3f}"
              + ("  (single-class context)" if degenerate else ""), flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["dataset"])
        writer.writeheader()
        writer.writerows(rows)
    corrs = [x["corr"] for x in rows if np.isfinite(x["corr"])]
    print(f"\nWrote {len(rows)} rows to {out}; mean corr {np.mean(corrs):.3f} over {len(corrs)}")


if __name__ == "__main__":
    main()
