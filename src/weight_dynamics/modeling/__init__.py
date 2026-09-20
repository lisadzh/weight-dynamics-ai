"""Machine-learning preparation, training, evaluation, and explanation."""

from weight_dynamics.modeling.baseline import (
    DEFAULT_RIDGE_ALPHAS,
    RidgeAlphaEvaluation,
    WeightForecastBaselineResult,
    train_weight_forecast_baselines,
)
from weight_dynamics.modeling.evaluation import (
    WeightForecastModelEvaluation,
    WeightForecastRegressionMetrics,
)
from weight_dynamics.modeling.model_matrix import (
    WEIGHT_FORECAST_FEATURE_NAMES,
    ForecastMatrixSample,
    WeightForecastModelMatrix,
    build_weight_forecast_model_matrix,
)
from weight_dynamics.modeling.preprocessing import (
    PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES,
    FittedWeightForecastPreprocessor,
    PreprocessedWeightForecastSplit,
    fit_weight_forecast_preprocessor,
    preprocess_weight_forecast_split,
    transform_weight_forecast_matrix,
)
from weight_dynamics.modeling.temporal_split import (
    WeightForecastTemporalSplit,
    split_weight_forecast_matrix,
)

__all__ = [
    "DEFAULT_RIDGE_ALPHAS",
    "FittedWeightForecastPreprocessor",
    "ForecastMatrixSample",
    "PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES",
    "PreprocessedWeightForecastSplit",
    "RidgeAlphaEvaluation",
    "WEIGHT_FORECAST_FEATURE_NAMES",
    "WeightForecastBaselineResult",
    "WeightForecastModelEvaluation",
    "WeightForecastModelMatrix",
    "WeightForecastRegressionMetrics",
    "WeightForecastTemporalSplit",
    "build_weight_forecast_model_matrix",
    "fit_weight_forecast_preprocessor",
    "preprocess_weight_forecast_split",
    "split_weight_forecast_matrix",
    "train_weight_forecast_baselines",
    "transform_weight_forecast_matrix",
]
