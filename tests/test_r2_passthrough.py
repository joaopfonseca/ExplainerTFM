"""Tests for the ``r2_threshold`` linear passthrough of ExplainerPFN."""

import numpy as np
import pytest

from explainerpfn.base import ExplainerPFN


def _data(noise=0.0, n=80, d=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    coef = np.array([1.0, -2.0, 0.5])[:d]
    return X, X @ coef + noise * rng.normal(size=n), coef


def test_default_threshold_is_point_nine_and_validated():
    assert ExplainerPFN().r2_threshold == 0.9
    assert ExplainerPFN(r2_threshold=None).r2_threshold is None
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="r2_threshold"):
            ExplainerPFN(r2_threshold=bad)


@pytest.mark.parametrize("threshold", [None, 1.0])
def test_threshold_none_or_one_disables_the_passthrough(threshold):
    X, y, _ = _data()
    xai = ExplainerPFN(r2_threshold=threshold)
    xai._fit_passthrough(X, y)
    assert not xai.passthrough_active_ and xai.passthrough_r2_ is None


def test_passthrough_returns_exact_linear_shap_and_warns():
    X, y, coef = _data()
    xai = ExplainerPFN()
    xai._fit_passthrough(X, y)
    assert xai.passthrough_active_ and xai.passthrough_r2_ > 0.99
    with pytest.warns(UserWarning, match="set `r2_threshold` to 1.0 or None"):
        out = xai.predict(X[:10], y[:10])
    np.testing.assert_allclose(out, coef * (X[:10] - X.mean(0)), atol=1e-8)


def test_poor_linear_fit_does_not_trigger_the_passthrough():
    X, _, _ = _data()
    y = np.random.default_rng(1).normal(size=len(X))
    xai = ExplainerPFN()
    xai._fit_passthrough(X, y)
    assert not xai.passthrough_active_ and xai.passthrough_r2_ < 0.9


def test_constant_scores_do_not_trigger_the_passthrough():
    X, _, _ = _data()
    xai = ExplainerPFN()
    xai._fit_passthrough(X, np.ones(len(X)))
    assert not xai.passthrough_active_
