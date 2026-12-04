"""Tests of the helper functions of the ACS case study (scripts/results/acs_case_study.py)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path[:0] = [str(_SCRIPTS), str(_SCRIPTS / "results")]
_spec = importlib.util.spec_from_file_location(
    "acs_case_study", _SCRIPTS / "results" / "acs_case_study.py")
acs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(acs)


def test_top_features_orders_by_mean_abs_shap():
    shap = np.zeros((4, 6))
    shap[:, 2], shap[:, 5], shap[:, 0] = 3.0, -2.0, 1.0
    assert acs.top_features(shap, k=3) == [2, 5, 0]


def test_waterfall_steps_end_at_base_plus_sum_and_group_the_rest():
    values = np.array([0.1, -0.3, 0.05, 0.2, -0.02, 0.01, 0.04])
    order = list(np.argsort(-np.abs(values)))
    steps, end = acs.waterfall_steps(0.3, values, order, k=3)
    assert [s[0] for s in steps[:3]] == order[:3] and steps[3][0] is None
    assert len(steps) == 4
    assert np.isclose(end, 0.3 + values.sum())
    # every bar starts where the previous one ended
    for prev, nxt in zip(steps[:-1], steps[1:]):
        assert np.isclose(prev[2] + prev[1], nxt[2])
    assert np.isclose(steps[3][1], values[order[3:]].sum())


def test_income_quantile_uses_training_rows_only():
    train = pd.DataFrame({"PINCP": np.arange(100.0), "AGEP": 30})
    test = pd.DataFrame({"PINCP": [-5.0, 50.0, 500.0], "AGEP": 40})
    tr, te = acs.transform_income(train, test, "quantile")
    assert tr["PINCP"].between(0, 1).all() and te["PINCP"].between(0, 1).all()
    assert te["PINCP"].iloc[0] == 0.0 and te["PINCP"].iloc[2] == 1.0  # clipped to the train range
    assert 0.4 < te["PINCP"].iloc[1] < 0.6
    assert (tr["AGEP"] == 30).all()  # other columns untouched
    same_tr, _ = acs.transform_income(train, test, "none")
    assert same_tr["PINCP"].equals(train["PINCP"])


def test_binned_mean_groups_by_value_or_by_quantile():
    x = np.repeat(np.arange(5.0), 20)
    gx, gy = acs.binned_mean(x, x * 2)
    assert list(gx) == [0, 1, 2, 3, 4] and np.allclose(gy, 2 * gx)
    xc = np.linspace(0, 1, 1000)
    gx, gy = acs.binned_mean(xc, xc)
    assert len(gx) <= 40 and np.allclose(gx, gy) and np.all(np.diff(gx) > 0)
