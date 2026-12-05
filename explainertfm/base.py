import logging
import typing
import warnings
from typing import Any, List, Literal, Union
from typing_extensions import TypeAlias
from collections.abc import Sequence
from pathlib import Path
from dataclasses import asdict

import numpy as np
import torch
from torch.types import _dtype
from sklearn import config_context
from sklearn.base import TransformerMixin, check_is_fitted
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer


# from tabpfn import TabPFNRegressor
from tabpfn.base import check_cpu_warning, determine_precision
from explainertfm.preprocessing import (
    ExplainerEnsembleConfig,
    ReshapeFeatureDistributionsStep,
    EnsembleConfig,
    PreprocessorConfig,
    strict_item_preprocessor_configs,
)
from tabpfn.model.bar_distribution import FullSupportBarDistribution
from tabpfn.utils import (
    validate_Xy_fit,
    # validate_X_predict,
    infer_categorical_features,
    update_encoder_params,
    _fix_dtypes,
    _get_ordinal_encoder,
)
from explainertfm.config import ModelInterfaceConfig

from explainertfm.inference import InferenceEngineCachePreprocessing
from explainertfm.model.attribution_head import AttributionHead
from explainertfm.model_loading import load_model_criterion_config
from explainertfm.utils import (
    process_text_na_dataframe,
    linear_correction,
    additive_correction,
    multiplicative_correction,
    statistical_correction,
    fit_linear_passthrough,
)


logger = logging.getLogger(__name__)


XType: TypeAlias = Any
SampleWeightType: TypeAlias = Any
YType: TypeAlias = Any
# TODO: Define ArchitectureConfig
ArchitectureConfig: TypeAlias = (
    Any  # Placeholder for the actual architecture config type
)




class BaseModelSpecs:
    """Base class for model specifications."""

    def __init__(self, model: torch.nn.Module, config: ArchitectureConfig):
        self.model = model
        self.config = config


class RegressorModelSpecs(BaseModelSpecs):
    """Model specs for regressors."""

    def __init__(
        self,
        model: torch.nn.Module,
        config: ArchitectureConfig,
        norm_criterion: FullSupportBarDistribution,
    ):
        super().__init__(model, config)
        self.norm_criterion = norm_criterion


def initialize_explainertfm_model(
    model_path: Union[str, Path, Literal["auto"], RegressorModelSpecs],
    fit_mode: Literal["low_memory", "fit_preprocessors", "fit_with_cache"],
) -> RegressorModelSpecs:
    """Initializes a TabPFN model based on the provided configuration.

    Args:
        model_path: Path or directive ("auto") to load the pre-trained model
            from. Trainer checkpoints written by
            ``scripts/train/train_explainertfm.py`` (``checkpoint_*.pt``) are also
            accepted: only the model weights are used, with the bar
            distribution and architecture config taken from the foundation
            model the run was fine-tuned from. If the checkpoint carries a
            attribution head (top-level ``head_state_dict``/``head_config``),
            it is loaded automatically during ``fit``.
        which: Which TabPFN model to load.
        fit_mode: Determines caching behavior.

    Returns:
        model: The loaded TabPFN model.
        config: The configuration object associated with the loaded model.
        bar_distribution: The BarDistribution for regression (`None` if classifier).
    """
    model, config, norm_criterion = None, None, None
    if isinstance(model_path, RegressorModelSpecs):
        model = model_path.model
        config = model_path.config
        norm_criterion = model_path.norm_criterion
    elif model_path is None or isinstance(model_path, (str, Path)):
        # (after processing 'auto')
        download = True
        if isinstance(model_path, str) and model_path == "auto":
            model_path = None  # type: ignore

        # Load model with potential caching
        # The regressor's bar distribution is required
        model, bardist, config = load_model_criterion_config(
            model_path=model_path,  # type: ignore
            check_bar_distribution_criterion=True,
            cache_trainset_representation=(fit_mode == "fit_with_cache"),
            which="regressor",
            version="v2",
            download=download,
        )
        norm_criterion = bardist

    return model, config, norm_criterion






class ExplainerTFM:
    """Zero-shot local feature attributions for a black-box model's scores.

    ``fit(X, y)`` takes background data and the black box's scores on it; ``predict(X, y)`` then
    returns, in one forward pass, an ``(n, d)`` array of attributions for the rows of ``X``. The
    network is a TabPFN-style backbone with one encoder item per feature and an attribution head
    that corrects the linear-SHAP prior of an OLS surrogate.

    Parameters
    ----------
    model_path : str | Path | "auto" | RegressorModelSpecs
        Checkpoint to load. A checkpoint with a head (``head_state_dict``) is used as it is;
        a plain backbone checkpoint (for training) gets a freshly initialised head built from
        ``head_kwargs``.
    r2_threshold : float | None
        Linear passthrough: if an OLS fit of the scores on the (original) features reaches this
        R^2, ``predict`` returns the exact SHAP values of that fit instead of the network's
        output. ``None`` or ``1.0`` disables it.
    quantile_transform : bool
        Map the numeric features (not categorical, more than ``QUANTILE_MIN_UNIQUE`` distinct
        values) to their quantile in the background data before the network sees them.
    head_kwargs : dict | None
        Overrides for a freshly initialised head (training only).
    """

    # Architecture of the current model (see ``load_attribution_head``).
    TASK_MODE = "single-pass"
    FEATURES_PER_GROUP = 1
    QUANTILE_MIN_UNIQUE = 10

    def __init__(
        self,
        categorical_features_indices: Sequence[int] | None = None,
        model_path="auto",
        device=None,
        fit_mode: Literal[
            "low_memory",
            "fit_preprocessors",
            "fit_with_cache",
            "batched",
        ] = "fit_with_cache",
        inference_precision: _dtype | Literal["autocast", "auto"] = "auto",
        memory_saving_mode: bool | Literal["auto"] | float | int = "auto",
        random_state=None,
        n_jobs: int = -1,
        head_kwargs: dict | None = None,
        r2_threshold: float | None = 0.9,
        quantile_transform: bool = True,
    ):
        self.categorical_features_indices = categorical_features_indices
        self.model_path = model_path
        self.device = device
        self.fit_mode = fit_mode
        self.inference_precision = inference_precision
        self.memory_saving_mode = memory_saving_mode
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.head_kwargs = dict(head_kwargs or {})
        if r2_threshold is not None and not 0.0 < float(r2_threshold) <= 1.0:
            raise ValueError("r2_threshold must be in (0, 1] or None")
        self.r2_threshold = None if r2_threshold is None else float(r2_threshold)
        self.quantile_transform = bool(quantile_transform)
        # Populated by ``initialize_attribution_head`` / ``_initialize_model_variables``.
        self.head_ = None
        self.head_config_ = None

    def _initialize_dataset_preprocessing(
        self, X: XType, y: YType, rng: np.random.Generator
    ) -> tuple[list[ExplainerEnsembleConfig], XType, YType, FullSupportBarDistribution]:
        """
        NOTE: This will need to be entirely rewritten.
        """
        X, y, feature_names_in, n_features_in = validate_Xy_fit(
            X,
            y,
            estimator=self,
            ensure_y_numeric=False,
            max_num_samples=self.interface_config_.MAX_NUMBER_OF_SAMPLES,
            max_num_features=self.interface_config_.MAX_NUMBER_OF_FEATURES,
            ignore_pretraining_limits=True,
        )

        assert isinstance(X, np.ndarray)
        check_cpu_warning(self.device, X, allow_cpu_override=True)

        if feature_names_in is not None:
            self.feature_names_in_ = feature_names_in
        self.n_features_in_ = n_features_in

        self.inferred_categorical_indices_ = infer_categorical_features(
            X=X,
            provided=self.categorical_features_indices,
            min_samples_for_inference=self.interface_config_.MIN_NUMBER_SAMPLES_FOR_CATEGORICAL_INFERENCE,  # noqa: E501
            max_unique_for_category=self.interface_config_.MAX_UNIQUE_FOR_CATEGORICAL_FEATURES,
            min_unique_for_numerical=self.interface_config_.MIN_UNIQUE_FOR_NUMERICAL_FEATURES,
        )

        # Will convert inferred categorical indices to category dtype,
        # to be picked up by the ord_encoder, as well
        # as handle `np.object` arrays or otherwise `object` dtype pandas columns.
        X = _fix_dtypes(X, cat_indices=self.inferred_categorical_indices_)
        # Ensure categories are ordinally encoded
        ord_encoder = _get_ordinal_encoder()

        X = process_text_na_dataframe(
            X,
            ord_encoder=ord_encoder,
            fit_encoder=True,  # type: ignore
        )
        self.preprocessor_ = ord_encoder
        self.X_raw_ = X
        X = self._fit_quantile_transform(X)

        possible_target_transforms = (
            ReshapeFeatureDistributionsStep.get_all_preprocessors(
                num_examples=y.shape[0],  # Use length of validated y
                random_state=rng,  # Use the provided rng
            )
        )
        target_preprocessors: list[TransformerMixin | Pipeline | None] = []
        for y_target_preprocessor in (
            self.interface_config_.EXPLANATION_Y_PREPROCESS_TRANSFORMS
        ):
            if y_target_preprocessor is not None:
                preprocessor = possible_target_transforms[y_target_preprocessor]
            else:
                preprocessor = None
            target_preprocessors.append(preprocessor)

        # One encoder item per feature: no appended/fingerprint/SVD columns, no
        # constant-column removal, plain ordinal encoding (see
        # ``strict_item_preprocessor_configs``). The encoder input width then
        # equals the number of raw features, so item ``j`` is feature ``j``.
        if self.interface_config_.POLYNOMIAL_FEATURES != "no":
            raise ValueError(
                "the one-item-per-feature layout requires POLYNOMIAL_FEATURES='no'"
            )

        ensemble_configs = EnsembleConfig.generate_for_explainability(
            n=1,  # a single estimator
            subsample_size=self.interface_config_.SUBSAMPLE_SAMPLES,
            add_fingerprint_feature=False,
            # The task is a plain dataset, so the order of the features is the identity.
            feature_shift_decoder=None,
            polynomial_features=self.interface_config_.POLYNOMIAL_FEATURES,
            max_index=len(X),
            preprocessor_configs=typing.cast(
                "Sequence[PreprocessorConfig]", strict_item_preprocessor_configs()
            ),
            target_transforms=target_preprocessors,
            random_state=rng,
            remove_constant_features=False,
        )

        self.bardist_ = self.bardist_.to(self.device_)

        assert len(ensemble_configs) == 1

        return ensemble_configs, X, y, self.bardist_

    def _initialize_model_variables(self) -> tuple[int, np.random.Generator]:
        """
        TODO: refactor to use the new model.
        """
        rng = np.random.default_rng(self.random_state)
        static_seed = (
            int(self.random_state)
            if isinstance(self.random_state, int)
            else rng.integers(0, 2**31 - 1)
        )

        self.model_, self.config_, self.bardist_ = initialize_explainertfm_model(
            model_path=self.model_path,
            fit_mode=self.fit_mode,
        )

        # Get the device type and ensure it's a valid torch device
        if (self.device is None) or (
            isinstance(self.device, str) and self.device == "auto"
        ):
            device_type_ = (
                "cuda"
                if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available() else "cpu"
            )
            self.device_ = torch.device(device_type_)
        elif isinstance(self.device, str):
            self.device_ = torch.device(self.device)
        elif isinstance(self.device, torch.device):
            self.device_ = self.device
        else:
            raise ValueError(f"Invalid device: {self.device}")

        (
            self.use_autocast_,
            self.forced_inference_dtype_,
            byte_size,
        ) = determine_precision(self.inference_precision, self.device_)
        self.model_.to(self.device_)
        # One encoder item per feature (no grouping).
        self.model_.features_per_group = self.FEATURES_PER_GROUP

        # Build the interface_config
        _config = ModelInterfaceConfig.from_user_input(
            inference_config=None,  # self.inference_config,
        )  # shorter alias

        self.interface_config_ = _config
        outlier_removal_std = _config._REGRESSION_DEFAULT_OUTLIER_REMOVAL_STD

        update_encoder_params(  # Use the renamed function if available, or original one
            model=self.model_,
            remove_outliers_std=outlier_removal_std,
            seed=static_seed,
            inplace=True,
            differentiable_input=False,
        )
        if self.head_ is None:
            loaded_head = False
            if isinstance(self.model_path, (str, Path)) and Path(self.model_path).is_file():
                # Trainer ``.pt`` files and ``*.ckp`` files saved with an embedded head both
                # store top-level ``head_state_dict``/``head_config``.
                loaded_head = self.load_attribution_head(self.model_path)
                if loaded_head:
                    logger.info("Loaded attribution head from %s", self.model_path)
            if not loaded_head:
                self.initialize_attribution_head()
        return byte_size, rng

    # ------------------------------------------------------------------
    # Joint attribution head
    # ------------------------------------------------------------------

    def initialize_attribution_head(self, head_config: dict | None = None):
        """Construct the :class:`AttributionHead`.

        Args:
            head_config: Optional constructor kwargs; merged over ``self.head_kwargs``.
                Defaults are the current architecture: scalar output, linear-SHAP prior,
                prior confidence and a residual correction around the prior.
        """
        kwargs = dict(self.head_kwargs)
        if head_config is not None:
            kwargs = {**kwargs, **head_config}
        kwargs.setdefault("emb_dim", self.config_.emsize)
        kwargs.setdefault("n_buckets", 256)
        kwargs.setdefault("max_features", 15)
        kwargs.setdefault("output", "scalar")
        kwargs.setdefault("use_prior", True)
        kwargs.setdefault("use_confidence", True)
        kwargs.setdefault("residual", True)
        if kwargs["output"] != "scalar" or not kwargs["use_prior"]:
            raise ValueError(
                "only the current head architecture is supported: output='scalar' "
                "with use_prior=True"
            )
        self.head_ = AttributionHead(**kwargs)
        self.head_config_ = self.head_.config()
        self.head_.to(self.device_)
        return self.head_

    def load_attribution_head(self, checkpoint_path) -> bool:
        """Load the head from a checkpoint (``head_state_dict``).

        Returns:
            True if a head was found and loaded, False for a checkpoint without a head.

        Raises:
            ValueError: if the checkpoint was written for another architecture (per-feature
                tasks, grouped encoder items or the legacy preprocessing layout).
        """
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict) or "head_state_dict" not in checkpoint:
            return False
        expected = {
            "task_mode": self.TASK_MODE,
            "features_per_group": self.FEATURES_PER_GROUP,
            "use_item_states": True,
            "strict_item_layout": True,
        }
        found = {k: checkpoint.get(k) for k in expected}
        if found != expected:
            raise ValueError(
                f"{checkpoint_path} was written for an older architecture ({found}); this "
                f"version supports only {expected}. Retrain, or use the version of the code "
                "that produced the checkpoint."
            )
        self.initialize_attribution_head(checkpoint.get("head_config"))
        self.head_.load_state_dict(checkpoint["head_state_dict"])
        self.head_.to(self.device_)
        return True

    def head_state_dict(self):
        """Backbone-independent head state for checkpointing."""
        if self.head_ is None:
            return None
        return self.head_.state_dict()

    QUANTILE_MIN_UNIQUE = 10

    def _fit_quantile_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit the per-feature quantile maps on the background data and apply them to it."""
        self.quantile_columns_ = np.array([], dtype=int)
        self.quantile_transformer_ = None
        if not self.quantile_transform:
            return X
        X = np.asarray(X, dtype=np.float64)
        categorical = set(self.inferred_categorical_indices_ or [])
        cols = np.array(
            [
                j
                for j in range(X.shape[1])
                if j not in categorical
                and len(np.unique(X[:, j][~np.isnan(X[:, j])])) > self.QUANTILE_MIN_UNIQUE
            ],
            dtype=int,
        )
        if len(cols) == 0:
            return X
        self.quantile_columns_ = cols
        self.quantile_transformer_ = QuantileTransformer(
            n_quantiles=min(1000, len(X)),
            output_distribution="uniform",
            random_state=0,
        ).fit(X[:, cols])
        return self._apply_quantile_transform(X)

    def _apply_quantile_transform(self, X: np.ndarray) -> np.ndarray:
        if getattr(self, "quantile_transformer_", None) is None:
            return X
        X = np.array(X, dtype=np.float64, copy=True)
        X[:, self.quantile_columns_] = self.quantile_transformer_.transform(
            X[:, self.quantile_columns_]
        )
        return X

    def _fit_linear_prior(self, X, y):
        """Fit the OLS surrogate used as the per-slot prior.

        The resulting attribution is ``beta_j * (x_ij - mean_j)``, i.e. the
        LinearSHAP value of the linear surrogate fitted on ``(X, y)``.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        design = np.column_stack([X, np.ones(len(X))])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        self.linear_prior_coef_ = coef[:-1]
        self.linear_prior_mean_ = X.mean(axis=0)

    def _linear_prior(self, X) -> np.ndarray:
        """LinearSHAP prior for ``X`` (target units, ``(n, d)``)."""
        X = np.asarray(X, dtype=np.float64)
        return (X - self.linear_prior_mean_) * self.linear_prior_coef_

    def _fit_passthrough(self, X, y):
        """Fit the OLS used by the ``r2_threshold`` passthrough and decide whether it applies."""
        self.passthrough_coef_ = self.passthrough_mean_ = self.passthrough_r2_ = None
        self.passthrough_active_ = False
        if self.r2_threshold is None or self.r2_threshold >= 1.0:
            return
        coef, mean, r2 = fit_linear_passthrough(X, y)
        self.passthrough_coef_, self.passthrough_mean_, self.passthrough_r2_ = coef, mean, r2
        self.passthrough_active_ = bool(np.isfinite(r2) and r2 >= self.r2_threshold)

    def _predict_passthrough(self, X) -> np.ndarray:
        """Exact SHAP of the linear fit for ``X``; warns because it replaces the model."""
        warnings.warn(
            f"The linear fit of the scores on the features has R^2 = "
            f"{self.passthrough_r2_:.3f} >= r2_threshold = {self.r2_threshold}, so "
            "ExplainerTFM returns the exact SHAP values of that linear fit instead of the "
            "model's predictions. To disable this passthrough, set `r2_threshold` to 1.0 "
            "or None.",
            UserWarning,
            stacklevel=3,
        )
        X = np.asarray(self._encode_input(X), dtype=np.float64)
        return (X - self.passthrough_mean_) * self.passthrough_coef_

    @staticmethod
    def _linear_r2_cv(X, y, n_splits: int = 5, random_state: int = 0) -> float:
        """Cross-validated R^2 of the OLS surrogate (the prior's confidence)."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        n = len(X)
        if n < 2 * n_splits:
            return float("nan")
        rng = np.random.default_rng(random_state)
        folds = np.array_split(rng.permutation(n), n_splits)
        sse = sst = 0.0
        for k in range(n_splits):
            te = folds[k]
            tr = np.concatenate(
                [folds[j] for j in range(n_splits) if j != k]
            )
            design = np.column_stack([X[tr], np.ones(len(tr))])
            coef, *_ = np.linalg.lstsq(design, y[tr], rcond=None)
            pred = X[te] @ coef[:-1] + coef[-1]
            sse += float(((y[te] - pred) ** 2).sum())
            sst += float(((y[te] - y[tr].mean()) ** 2).sum())
        if sst <= 0:
            return float("nan")
        return 1.0 - sse / sst

    def _item_states(self, X, y) -> torch.Tensor:
        """Per-feature encoder-item states ``(n, d, emb)`` of one forward over the task.

        The encoder emits one item per feature, in raw column order.
        """
        X = self._prepare_predict_input(X)
        embeddings = []
        for output, _config in self.executor_[0].iter_outputs(
            X,
            y,
            device=self.device_,
            autocast=self.use_autocast_,
            only_return_standard_out=False,
        ):
            items = output["test_item_embeddings"]
            if items.ndim == 4:
                items = items[:, 0, :, :]  # (s, b, f, e) -> (s, f, e)
            embeddings.append(items)
        return embeddings[0]  # a single estimator

    @config_context(transform_output="default")  # type: ignore
    def fit(self, X, y):
        """
        Feed background data to ExplainerTFM.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Background data for the explainer.
        y : array-like, shape (n_samples,)
            Scores of the black box on the background data.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        byte_size, rng = self._initialize_model_variables()
        ensemble_configs, X, y, self.bardist_ = self._initialize_dataset_preprocessing(
            X, y, rng
        )

        self.X_ = X
        self.y_ = y

        self._fit_linear_prior(X, y)
        self._fit_passthrough(self.X_raw_, y)
        # Confidence scalar attached to the prior (CV R^2 of the OLS fit).
        self.linear_prior_r2_ = self._linear_r2_cv(X, y)

        # The prior is an explanation in target units, so its std is a direct estimate of the
        # attribution scale (unlike std(y), which overstates it by roughly sqrt(d)); it also
        # makes the prior channel scale-consistent between training and inference.
        self.feature_exp_std_ = float(np.std(self._linear_prior(X))) + 1e-20
        self.base_value_ = np.mean(y).item()

        # The inference engine holds one executor for the plain score-regression task.
        self.executor_ = InferenceEngineCachePreprocessing.prepare(
            X_train=X,
            y_train=y,
            cat_ix=self.inferred_categorical_indices_,
            ensemble_configs=ensemble_configs,
            n_workers=self.n_jobs,
            model=self.model_,
            rng=rng,
            dtype_byte_size=byte_size,
            force_inference_dtype=self.forced_inference_dtype_,
            save_peak_mem=self.memory_saving_mode,
            inference_mode=True,  # set to False if backprop is needed
        )
        n_preprocessed = int(np.asarray(self.executor_[0].X_trains[0]).shape[1])
        if n_preprocessed != self.n_features_in_:
            raise ValueError(
                "expected one preprocessed column per feature, got "
                f"{n_preprocessed} for {self.n_features_in_} features"
            )
        return self

    def _prepare_predict_input(self, X: XType) -> np.ndarray:
        """Model input for ``X``: the ``fit``-time encoding plus the quantile transform."""
        return self._apply_quantile_transform(self._encode_input(X))

    def _encode_input(self, X: XType) -> np.ndarray:
        """Apply the same dtype and text/NA handling used during ``fit``.

        Fitting ordinal-encodes text/categorical columns. The same encoding
        must be applied to the data passed to ``predict``/``get_embeddings``/
        ``finetune``, otherwise the model receives raw strings or mismatched
        dtypes.

        When this instance was not fitted itself but borrows pre-fitted
        ``executor_`` objects (the notebook 6 training-loop pattern, where the
        executors come from a throwaway ``ExplainerTFM.fit`` call), the
        fit-time encoding attributes are absent. The executors were built from
        already-encoded data, so the numeric query features only need a dtype
        coercion.
        """
        if not hasattr(self, "inferred_categorical_indices_"):
            return np.asarray(X, dtype=np.float64)
        X = _fix_dtypes(X, cat_indices=self.inferred_categorical_indices_)
        X = process_text_na_dataframe(X, ord_encoder=self.preprocessor_)
        return X

    def predict(self, X: XType, y: YType) -> np.ndarray:
        """Attributions ``(n, d)`` of the rows of ``X`` for the black-box scores ``y``.

        One forward pass. If the linear passthrough applies (see ``r2_threshold``), the exact
        SHAP values of the linear fit are returned instead of the network's output.
        """
        check_is_fitted(self)
        if getattr(self, "passthrough_active_", False):
            return self._predict_passthrough(X)
        if self.head_ is None:
            raise ValueError("predict requires an AttributionHead; load a checkpoint with one")

        embeddings = self._item_states(X, y)  # (n, d, emb)
        features = np.asarray(self._prepare_predict_input(X), dtype=np.float32)
        score = np.asarray(y, dtype=np.float32).reshape(-1)
        features_t = torch.as_tensor(features, dtype=torch.float32, device=self.device_)
        score_t = torch.as_tensor(score, dtype=torch.float32, device=self.device_)
        prior_t = torch.as_tensor(
            self._linear_prior(features) / self.feature_exp_std_,
            dtype=torch.float32,
            device=self.device_,
        )
        confidence_t = None
        if getattr(self.head_, "use_confidence", False):
            confidence_t = torch.full(
                (features.shape[0],),
                float(self.linear_prior_r2_),
                dtype=torch.float32,
                device=self.device_,
            )
        self.model_.eval()
        with torch.inference_mode():
            out = self.head_(embeddings, features_t, score_t, prior_t, confidence_t)
        return out.cpu().numpy() * self.feature_exp_std_  # (n, d)

    def save_foundation_model(self, path: Union[str, Path]):
        """
        Save the underlying model to the specified path.

        This writes the base pre-trained weights and configuration. It does
        **not** store a fitted :class:`TabPFNRegressor`/``Classifier`` instance.
        The resulting file is merely a checkpoint consumed by
        :func:`load_model_criterion_config` to build a new estimator.

        When an attribution head is present on this estimator, its weights
        and config are embedded as additive ``head_state_dict``/``head_config``
        keys. These are ignored by older loaders, and are picked up
        automatically by :meth:`load_attribution_head` (and hence by
        ``ExplainerTFM(model_path=...)``) so the file is self-contained.

        Args:
            model:
                The internal model object of a ``TabPFN`` estimator.
            save_path:
                Path to save the checkpoint to.
        """
        # Clear trainset representation cache if it exists
        self.model_.empty_trainset_representation_cache()

        # Get model state dict
        model_state = self.model_.state_dict()

        # Get bardist state dict and prefix with 'criterion.'
        if hasattr(self.model_, "bardist_") and self.model_.bardist_ is not None:
            bardist_state = {
                f"criterion.{k}": v
                for k, v in self.model_.bardist_.state_dict().items()
            }
            # Combine model and bardist states
            state_dict = {**model_state, **bardist_state}
        elif hasattr(self, "bardist_") and self.bardist_ is not None:
            bardist_state = {
                f"criterion.{k}": v for k, v in self.bardist_.state_dict().items()
            }
            # Combine model and bardist states
            state_dict = {**model_state, **bardist_state}
        else:
            state_dict = model_state

        # Create checkpoint with correct structure
        checkpoint = {"state_dict": state_dict, "config": asdict(self.config_)}

        # Optionally embed the attribution head. These keys are additive:
        # ``load_model`` only requires ``state_dict``/``config`` and ignores
        # unknown keys, so foundation checkpoints stay backward-compatible.
        if self.head_ is not None:
            checkpoint["head_state_dict"] = self.head_state_dict()
            checkpoint["head_config"] = self.head_config_
        # Record the backbone task construction so the file is self-describing.
        checkpoint["task_mode"] = self.TASK_MODE
        checkpoint["features_per_group"] = self.FEATURES_PER_GROUP
        checkpoint["use_item_states"] = True
        checkpoint["strict_item_layout"] = True

        # Save the checkpoint
        torch.save(checkpoint, path)

        return self

    def apply_correction(
        self,
        y: np.ndarray,
        explanations: np.ndarray,
        kind: Union[List[str], str] = "statistical",
    ) -> np.ndarray:
        """
        Apply mean/std correction to the explanations.

        Parameters
        ----------
        explanations : array-like, shape (n_samples, n_features)
            Raw explanations to be corrected.

        kind : str or list of str, optional
            Type of correction to apply. Options are:
            - "statistical": Adjust explanations to match the expected mean
              and standard deviation of standard Shapley values.
            - "multiplicative": Scale explanations multiplicatively based on
              the target variable.
            - "additive": Adjust explanations additively based on the target
              variable.
            - "linear": Apply a linear correction based on the target variable.
            Can also be a list of these strings to apply multiple corrections
            sequentially. Default is "statistical".

        Returns
        -------
        corrected_explanations : array-like, shape (n_samples, n_features)
            Corrected explanations.
        """
        explanations = explanations.copy()
        if isinstance(kind, list):
            for k in kind:
                explanations = self.apply_correction(
                    y,
                    explanations,
                    kind=k,
                )
            return explanations

        if kind == "statistical":
            corrected_explanations = statistical_correction(
                explanations,
                y,
            )
        elif kind == "multiplicative":
            corrected_explanations = multiplicative_correction(
                explanations,
                y,
                base_value=self.base_value_,
            )
        elif kind == "additive":
            corrected_explanations = additive_correction(
                explanations,
                y,
                base_value=self.base_value_,
            )
        elif kind == "linear":
            corrected_explanations = linear_correction(
                explanations,
                y,
                base_value=self.base_value_,
            )
        else:
            raise NotImplementedError(
                f"Explanation correction of kind '{kind}' is not implemented "
                "yet."
            )

        return corrected_explanations
