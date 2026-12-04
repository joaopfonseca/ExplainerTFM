"""Tests for the ``quantile_transform`` option of ExplainerTFM."""

from pathlib import Path

import numpy as np
import pytest

from explainertfm.base import ExplainerTFM

CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "final_model.ckp"


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    heavy = np.exp(3 * rng.normal(size=n))  # heavy-tailed numeric
    cont = rng.normal(size=n)
    binary = rng.integers(0, 2, size=n).astype(float)
    cat = rng.integers(0, 4, size=n).astype(float)
    return np.column_stack([heavy, cont, binary, cat])


def _fitted_helper(X, **kw):
    xai = ExplainerTFM(**kw)
    xai.inferred_categorical_indices_ = [3]
    return xai, xai._fit_quantile_transform(X)


def test_default_is_on():
    assert ExplainerTFM().quantile_transform is True
    assert ExplainerTFM(quantile_transform=False).quantile_transform is False


def test_only_numeric_columns_are_mapped_to_uniform_quantiles():
    X = _data()
    xai, Xq = _fitted_helper(X)
    assert list(xai.quantile_columns_) == [0, 1]  # not the binary or the categorical one
    np.testing.assert_array_equal(Xq[:, 2:], X[:, 2:])
    for j in (0, 1):
        assert Xq[:, j].min() == 0.0 and Xq[:, j].max() == 1.0
        assert abs(Xq[:, j].mean() - 0.5) < 0.02
    # monotone: ranks are preserved
    assert np.array_equal(np.argsort(Xq[:, 0], kind="stable"), np.argsort(X[:, 0], kind="stable"))


def test_new_rows_use_the_fitted_map_and_are_clipped():
    X = _data()
    xai, _ = _fitted_helper(X)
    new = np.array([[X[:, 0].max() * 10, X[:, 1].min() - 5, 1.0, 2.0]])
    out = xai._apply_quantile_transform(new)
    assert out[0, 0] == 1.0 and out[0, 1] == 0.0
    np.testing.assert_array_equal(out[0, 2:], new[0, 2:])
    assert new[0, 0] > 1  # input untouched


def test_disabled_leaves_the_data_alone():
    X = _data()
    xai, Xq = _fitted_helper(X, quantile_transform=False)
    np.testing.assert_array_equal(Xq, X)
    assert xai.quantile_transformer_ is None
    np.testing.assert_array_equal(xai._apply_quantile_transform(X), X)


def test_no_numeric_columns_is_a_no_op():
    X = _data()[:, 2:]
    xai = ExplainerTFM()
    xai.inferred_categorical_indices_ = [1]
    np.testing.assert_array_equal(xai._fit_quantile_transform(X), X)
    assert xai.quantile_transformer_ is None


@pytest.mark.skipif(not CKPT.exists(), reason="final checkpoint not available")
def test_fit_transforms_the_model_input_but_the_passthrough_stays_linear_in_raw_features():
    rng = np.random.default_rng(0)
    X = np.exp(2 * rng.normal(size=(120, 3)))
    y = X @ np.array([1.0, -2.0, 0.5])
    xai = ExplainerTFM(model_path=str(CKPT), device="cpu", random_state=0).fit(X, y)
    assert xai.X_.max() <= 1.0 + 1e-9  # the executor sees quantiles
    np.testing.assert_allclose(xai.X_raw_, X)
    assert xai.passthrough_active_
    with pytest.warns(UserWarning):
        out = xai.predict(X[:10], y[:10])
    np.testing.assert_allclose(out, np.array([1.0, -2.0, 0.5]) * (X[:10] - X.mean(0)), atol=1e-6)
