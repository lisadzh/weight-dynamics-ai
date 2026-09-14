"""Machine-learning preparation, training, evaluation, and explanation."""

from weight_dynamics.modeling.model_matrix import (
    WEIGHT_FORECAST_FEATURE_NAMES,
    ForecastMatrixSample,
    WeightForecastModelMatrix,
    build_weight_forecast_model_matrix,
)
from weight_dynamics.modeling.temporal_split import (
    WeightForecastTemporalSplit,
    split_weight_forecast_matrix,
)

__all__ = [
    "ForecastMatrixSample",
    "WEIGHT_FORECAST_FEATURE_NAMES",
    "WeightForecastModelMatrix",
    "WeightForecastTemporalSplit",
    "build_weight_forecast_model_matrix",
    "split_weight_forecast_matrix",
]
