"""Tests of the ExplainerTFM wrapper: head loading and saving, the architecture check, predict."""

from dataclasses import dataclass

import numpy as np
import pytest
import torch
from tabpfn.model.bar_distribution import FullSupportBarDistribution

import explainertfm.base as base_mod
from explainertfm.base import ExplainerTFM
from explainertfm.model.attribution_head import AttributionHead

LAYOUT = {
    "task_mode": "single-pass",
    "features_per_group": 1,
    "use_item_states": True,
    "strict_item_layout": True,
}


@dataclass
class _FakeConfig:
    emsize: int = 8


class _FakeModel(torch.nn.Module):
    def __init__(self, emsize: int = 8):
        super().__init__()
        self.proj = torch.nn.Linear(emsize, emsize)

    def empty_trainset_representation_cache(self):
        return None


def _bardist() -> FullSupportBarDistribution:
    return FullSupportBarDistribution(torch.linspace(-3.0, 3.0, 513))


def _head(emb_dim=8, **kw) -> AttributionHead:
    cfg = dict(emb_dim=emb_dim, n_buckets=4, hidden_dim=8, nhead=2, n_layers=1, max_features=15,
               output="scalar", use_prior=True, use_confidence=True, residual=True)
    return AttributionHead(**{**cfg, **kw})


def _head_checkpoint(path, **extra):
    head = _head()
    torch.save({"state_dict": {}, "config": {}, "head_state_dict": head.state_dict(),
                "head_config": head.config(), **LAYOUT, **extra}, path)
    return head


SMALL = {"hidden_dim": 8, "nhead": 2, "n_layers": 1}


def _bare(**kw) -> ExplainerTFM:
    kw["head_kwargs"] = {**SMALL, **kw.get("head_kwargs", {})}
    xai = ExplainerTFM(**kw)
    xai.config_ = _FakeConfig(8)
    xai.bardist_ = _bardist()
    xai.device_ = torch.device("cpu")
    return xai


def _patch_model_loading(monkeypatch):
    monkeypatch.setattr(base_mod, "initialize_explainertfm_model",
                        lambda **kwargs: (_FakeModel(8), _FakeConfig(8), _bardist()))
    monkeypatch.setattr(base_mod, "update_encoder_params", lambda **kwargs: None)
    monkeypatch.setattr(base_mod, "determine_precision", lambda *a, **k: (False, None, 8))


# ── constructor ───────────────────────────────────────────────────────


@pytest.mark.parametrize("removed", ["n_estimators", "task_mode", "joint_head", "use_linear_prior",
                                     "features_per_group", "use_item_states",
                                     "strict_item_layout", "fresh_head", "correction_clamp"])
def test_options_of_older_architectures_are_gone(removed):
    with pytest.raises(TypeError):
        ExplainerTFM(**{removed: 1})


def test_defaults():
    xai = ExplainerTFM()
    assert xai.r2_threshold == 0.9 and xai.quantile_transform is True


# ── head initialisation, loading and saving ──────────────────────────


def test_fresh_head_has_the_current_architecture():
    head = _bare().initialize_attribution_head()
    assert head.output == "scalar" and head.use_prior and head.use_confidence and head.residual


def test_fresh_head_rejects_other_architectures():
    with pytest.raises(ValueError, match="current head architecture"):
        _bare().initialize_attribution_head({"output": "distribution"})
    with pytest.raises(ValueError, match="current head architecture"):
        _bare().initialize_attribution_head({"use_prior": False})


def test_load_attribution_head_uses_the_saved_config(tmp_path):
    head = _head_checkpoint(tmp_path / "ok.ckp")
    xai = _bare(head_kwargs={"hidden_dim": 999})  # overridden by the checkpoint
    assert xai.load_attribution_head(tmp_path / "ok.ckp") is True
    assert xai.head_.config() == head.config()


def test_load_attribution_head_without_head_returns_false(tmp_path):
    torch.save({"state_dict": {}, "config": {}}, tmp_path / "plain.ckp")
    xai = _bare()
    assert xai.load_attribution_head(tmp_path / "plain.ckp") is False and xai.head_ is None


@pytest.mark.parametrize("override", [{"task_mode": "explanation"}, {"features_per_group": 2},
                                      {"use_item_states": False}, {"strict_item_layout": False}])
def test_checkpoints_of_other_architectures_are_rejected(tmp_path, override):
    _head_checkpoint(tmp_path / "old.ckp", **override)
    with pytest.raises(ValueError, match="older architecture"):
        _bare().load_attribution_head(tmp_path / "old.ckp")


def test_checkpoint_without_layout_keys_is_rejected(tmp_path):
    head = _head()
    torch.save({"state_dict": {}, "config": {}, "head_state_dict": head.state_dict(),
                "head_config": head.config()}, tmp_path / "v1.ckp")
    with pytest.raises(ValueError, match="older architecture"):
        _bare().load_attribution_head(tmp_path / "v1.ckp")


def test_save_and_load_roundtrip(tmp_path):
    xai = _bare()
    xai.model_ = _FakeModel(8)
    xai.head_ = _head()
    xai.head_config_ = xai.head_.config()
    xai.save_foundation_model(tmp_path / "m.ckp")
    ckpt = torch.load(tmp_path / "m.ckp", weights_only=False)
    assert {k: ckpt[k] for k in LAYOUT} == LAYOUT
    assert ckpt["head_config"] == xai.head_.config()
    restored = _bare()
    assert restored.load_attribution_head(tmp_path / "m.ckp") is True
    for k, v in xai.head_.state_dict().items():
        assert torch.equal(restored.head_.state_dict()[k], v)


def test_initialize_model_variables_loads_or_builds_the_head(tmp_path, monkeypatch):
    _patch_model_loading(monkeypatch)
    saved = _head_checkpoint(tmp_path / "head.ckp")
    xai = ExplainerTFM(model_path=str(tmp_path / "head.ckp"))
    xai._initialize_model_variables()
    assert xai.head_.config() == saved.config()
    assert xai.model_.features_per_group == 1

    torch.save({"state_dict": {}, "config": {}}, tmp_path / "plain.ckp")
    plain = ExplainerTFM(model_path=str(tmp_path / "plain.ckp"),
                         head_kwargs={"emb_dim": 8, **SMALL})
    plain._initialize_model_variables()
    assert plain.head_ is not None and plain.head_.residual  # a fresh, current-architecture head

    auto = ExplainerTFM(model_path="auto", head_kwargs={"emb_dim": 8, **SMALL})
    auto._initialize_model_variables()
    assert auto.head_ is not None


# ── predict ───────────────────────────────────────────────────────────


class _FakeExecutor:
    def __init__(self, items):
        self._items = items

    def iter_outputs(self, X, y, *, device, autocast, only_return_standard_out=False):
        yield {"test_item_embeddings": self._items}, None


def _predictor(monkeypatch, d=3):
    xai = _bare()
    xai.head_ = _head()
    xai.use_autocast_ = False
    xai.model_ = _FakeModel(8)
    xai.n_features_in_ = d
    xai.feature_exp_std_ = 2.0
    xai.linear_prior_coef_ = np.array([1.0, -2.0, 0.5])
    xai.linear_prior_mean_ = np.array([0.5, 0.0, -1.0])
    xai.linear_prior_r2_ = 0.42
    monkeypatch.setattr(base_mod, "check_is_fitted", lambda *a, **k: None)
    return xai


def test_item_states_are_the_executor_items_in_column_order():
    xai = _bare()
    n, f, e = 5, 3, 8
    items = torch.arange(n * f * e, dtype=torch.float32).reshape(n, 1, f, e)
    xai.executor_ = [_FakeExecutor(items)]
    xai.use_autocast_ = False
    out = xai._item_states(np.zeros((n, f)), np.zeros(n))
    assert out.shape == (n, f, e) and torch.equal(out, items[:, 0])


def test_predict_passes_item_states_prior_and_confidence(monkeypatch):
    xai = _predictor(monkeypatch)
    calls = {"n": 0}

    def fake_items(X, y):
        calls["n"] += 1
        return torch.zeros(len(X), 3, 8)

    monkeypatch.setattr(xai, "_item_states", fake_items)
    captured = {}
    original = xai.head_.forward

    def wrapped(emb, feat, score, prior=None, confidence=None):
        captured.update(emb=tuple(emb.shape), prior=prior.clone(), conf=confidence.clone())
        return original(emb, feat, score, prior, confidence)

    monkeypatch.setattr(xai.head_, "forward", wrapped)
    X = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    out = xai.predict(X, np.array([0.1, 0.2]))

    assert out.shape == (2, 3) and np.all(np.isfinite(out)) and calls["n"] == 1  # one forward
    assert captured["emb"] == (2, 3, 8)
    expected = ((X - xai.linear_prior_mean_) * xai.linear_prior_coef_) / xai.feature_exp_std_
    np.testing.assert_allclose(captured["prior"].numpy(), expected.astype(np.float32), atol=1e-6)
    assert float(captured["conf"][0]) == pytest.approx(0.42)


def test_predict_rescales_the_head_output(monkeypatch):
    xai = _predictor(monkeypatch)
    monkeypatch.setattr(xai, "_item_states", lambda X, y: torch.zeros(len(X), 3, 8))
    monkeypatch.setattr(xai.head_, "forward", lambda *a, **k: torch.ones(2, 3))
    out = xai.predict(np.zeros((2, 3)), np.zeros(2))
    np.testing.assert_allclose(out, 2.0)  # feature_exp_std_


def test_predict_without_a_head_raises(monkeypatch):
    xai = _predictor(monkeypatch)
    xai.head_ = None
    with pytest.raises(ValueError, match="AttributionHead"):
        xai.predict(np.zeros((2, 3)), np.zeros(2))


def test_predict_returns_the_linear_shap_when_the_passthrough_is_active(monkeypatch):
    xai = _predictor(monkeypatch)
    xai.passthrough_active_ = True
    xai.passthrough_coef_ = np.array([1.0, 2.0, 3.0])
    xai.passthrough_mean_ = np.zeros(3)
    xai.passthrough_r2_ = 0.99
    monkeypatch.setattr(xai, "_item_states", lambda *a: pytest.fail("network must not run"))
    with pytest.warns(UserWarning, match="r2_threshold"):
        out = xai.predict(np.ones((2, 3)), np.zeros(2))
    np.testing.assert_allclose(out, np.tile([1.0, 2.0, 3.0], (2, 1)))
