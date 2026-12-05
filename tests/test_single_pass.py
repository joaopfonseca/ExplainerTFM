"""Tests for the attribution head variants and the training-data permutation."""

import numpy as np
import pytest
import torch

from explainertfm.base import ExplainerTFM
from explainertfm.model.attribution_head import AttributionHead
from explainertfm.train.synthetic_data import _permute_columns






def _scalar_head(emb_dim=8, max_features=15) -> AttributionHead:
    return AttributionHead(
        emb_dim=emb_dim,
        n_buckets=4,
        hidden_dim=8,
        nhead=2,
        n_layers=1,
        max_features=max_features,
        output="scalar",
    )


# ── Head output modes ─────────────────────────────────────────────────


def test_head_scalar_output_shape():
    head = _scalar_head(emb_dim=8)
    n, d = 5, 4
    out = head(
        torch.randn(n, d, 8), torch.randn(n, d), torch.randn(n)
    )
    assert out.shape == (n, d)


def test_head_scalar_config_roundtrip():
    head = _scalar_head()
    cfg = head.config()
    assert cfg["output"] == "scalar"
    clone = AttributionHead.from_config(cfg)
    assert clone.config() == cfg
    clone.load_state_dict(head.state_dict())
    emb, feats, score = torch.randn(3, 2, 8), torch.randn(3, 2), torch.randn(3)
    assert torch.allclose(head(emb, feats, score), clone(emb, feats, score))


def test_head_scalar_gradient_flow():
    head = _scalar_head()
    out = head(torch.randn(4, 3, 8), torch.randn(4, 3), torch.randn(4))
    out.sum().backward()
    grads = [p.grad for p in head.parameters()]
    assert all(g is not None for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_head_distribution_output_unchanged():
    head = AttributionHead(
        emb_dim=8, n_buckets=16, hidden_dim=8, nhead=2, n_layers=1
    )
    out = head(torch.randn(2, 3, 8), torch.randn(2, 3), torch.randn(2))
    assert out.shape == (2, 3, 16)


# ── Order augmentation (permutation with aligned labels) ──────────────


def test_permute_columns_keeps_alignment():
    X = np.arange(4 * 5, dtype=float).reshape(4, 5)
    shap = X * 10.0
    Xp, sp, perm = _permute_columns(X, shap, seed=123)
    assert Xp.shape == X.shape
    # Slot j of the permuted arrays is original column perm[j] in both.
    assert np.array_equal(Xp, X[:, perm])
    assert np.array_equal(sp, shap[:, perm])
    assert sorted(perm.tolist()) == list(range(X.shape[1]))


def test_permute_columns_is_deterministic():
    X = np.random.default_rng(0).normal(size=(10, 6))
    shap = np.random.default_rng(1).normal(size=(10, 6))
    _, _, p1 = _permute_columns(X, shap, seed=42)
    _, _, p2 = _permute_columns(X, shap, seed=42)
    assert np.array_equal(p1, p2)


# ── Checkpoint task-mode plumbing ─────────────────────────────────────






# ── predict path ──────────────────────────────────────────────────────










# ── LinearSHAP prior channel (v3) ─────────────────────────────────────


def _prior_head(emb_dim=8) -> AttributionHead:
    return AttributionHead(
        emb_dim=emb_dim,
        n_buckets=4,
        hidden_dim=8,
        nhead=2,
        n_layers=1,
        max_features=15,
        output="scalar",
        use_prior=True,
    )


def test_head_prior_channel_shape_and_config_roundtrip():
    head = _prior_head()
    n, d = 5, 4
    emb, feat, score, prior = (
        torch.randn(n, d, 8),
        torch.randn(n, d),
        torch.randn(n),
        torch.randn(n, d),
    )
    out = head(emb, feat, score, prior)
    assert out.shape == (n, d)

    cfg = head.config()
    assert cfg["use_prior"] is True
    clone = AttributionHead.from_config(cfg)
    assert clone.config() == cfg
    clone.load_state_dict(head.state_dict())
    assert torch.allclose(
        head(emb, feat, score, prior), clone(emb, feat, score, prior)
    )


def test_head_prior_validation():
    emb, feat, score = (
        torch.randn(3, 2, 8),
        torch.randn(3, 2),
        torch.randn(3),
    )
    with pytest.raises(ValueError, match="no prior"):
        _prior_head()(emb, feat, score)
    with pytest.raises(ValueError, match="use_prior=False"):
        _scalar_head()(emb, feat, score, torch.randn(3, 2))


def test_old_head_config_without_prior_still_loads():
    # A v1/v2 checkpoint has no ``use_prior`` key in its head config.
    cfg = {
        "emb_dim": 8,
        "n_buckets": 4,
        "hidden_dim": 8,
        "n_layers": 1,
        "nhead": 2,
        "dropout": 0.0,
        "max_features": 15,
        "output": "scalar",
    }
    head = AttributionHead.from_config(cfg)
    assert head.use_prior is False
    assert head.config()["use_prior"] is False


def test_linear_prior_matches_ols_and_is_permutation_aligned():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 5))
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + 0.5 * X[:, 4] + 1.0

    xai = ExplainerTFM()
    xai._fit_linear_prior(X, y)
    np.testing.assert_allclose(
        xai.linear_prior_coef_[[0, 1, 4]], [3.0, -2.0, 0.5], atol=1e-6
    )
    np.testing.assert_allclose(
        xai.linear_prior_coef_[[2, 3]], [0.0, 0.0], atol=1e-6
    )

    shap = X * 10.0  # labels only used for permutation alignment
    Xp, _, perm = _permute_columns(X, shap, seed=7)
    prior = xai._linear_prior(X)
    # Computing the prior on the permuted X equals permuting the prior.
    xai._fit_linear_prior(Xp, y)
    np.testing.assert_allclose(
        xai._linear_prior(Xp), prior[:, perm], atol=1e-8
    )




# ── v4: item states, confidence, residual ─────────────────────────────


def _v4_head(emb_dim=8) -> AttributionHead:
    return AttributionHead(
        emb_dim=emb_dim,
        n_buckets=4,
        hidden_dim=8,
        nhead=2,
        n_layers=1,
        max_features=15,
        output="scalar",
        use_prior=True,
        use_confidence=True,
        residual=True,
    )


def test_head_residual_starts_exactly_at_prior():
    head = _v4_head()
    n, d = 4, 3
    emb = torch.randn(n, d, 8)
    feat = torch.randn(n, d)
    score = torch.randn(n)
    prior = torch.randn(n, d)
    conf = torch.rand(n)
    out = head(emb, feat, score, prior, conf)
    # Zero-initialised output layer => the correction is exactly zero at init.
    assert torch.allclose(out, prior)


def test_head_residual_and_confidence_config_roundtrip():
    head = _v4_head()
    cfg = head.config()
    assert cfg["residual"] is True
    assert cfg["use_confidence"] is True
    clone = AttributionHead.from_config(cfg)
    assert clone.config() == cfg
    clone.load_state_dict(head.state_dict())
    emb, feat, score = torch.randn(3, 2, 8), torch.randn(3, 2), torch.randn(3)
    prior, conf = torch.randn(3, 2), torch.rand(3)
    assert torch.allclose(
        head(emb, feat, score, prior, conf),
        clone(emb, feat, score, prior, conf),
    )


def test_head_residual_requires_prior_and_scalar():
    with pytest.raises(ValueError, match="requires use_prior"):
        AttributionHead(output="scalar", residual=True)
    with pytest.raises(ValueError, match="scalar"):
        AttributionHead(output="distribution", residual=True, use_prior=True)


def test_head_confidence_validation():
    emb, feat, score = torch.randn(3, 2, 8), torch.randn(3, 2), torch.randn(3)
    prior = torch.randn(3, 2)
    with pytest.raises(ValueError, match="no confidence"):
        _v4_head()(emb, feat, score, prior)
    with pytest.raises(ValueError, match="use_confidence=False"):
        _scalar_head()(emb, feat, score, None, torch.zeros(3))
