"""Machine-learning preparation, training, evaluation, and explanation."""

from weight_dynamics.modeling.artifact import (
    WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION,
    WeightForecastModelArtifact,
    build_weight_forecast_model_artifact,
    load_weight_forecast_model_artifact,
    save_weight_forecast_model_artifact,
    validate_weight_forecast_model_artifact,
)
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
from weight_dynamics.modeling.explanation import (
    DEFAULT_WEIGHT_FORECAST_EXPLANATION_TOP_N,
    WeightForecastExplanationResult,
    WeightForecastFeatureImpact,
    WeightForecastPredictionExplanation,
    explain_weight_forecast,
    validate_weight_forecast_explanation_result,
)
from weight_dynamics.modeling.inference import (
    WeightForecastInferenceResult,
    WeightForecastPrediction,
    predict_weight_forecast,
    validate_weight_forecast_inference_result,
)
from weight_dynamics.modeling.model_matrix import (
    WEIGHT_FORECAST_FEATURE_NAMES,
    ForecastMatrixSample,
    WeightForecastModelMatrix,
    build_weight_forecast_model_matrix,
)
from weight_dynamics.modeling.model_selection import (
    WeightForecastCandidateComparison,
    WeightForecastModelKind,
    WeightForecastModelSelectionResult,
    select_weight_forecast_model,
)
from weight_dynamics.modeling.preprocessing import (
    PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES,
    FittedWeightForecastPreprocessor,
    PreprocessedWeightForecastSplit,
    fit_weight_forecast_preprocessor,
    preprocess_weight_forecast_split,
    transform_weight_forecast_matrix,
)
from weight_dynamics.modeling.random_forest import (
    DEFAULT_RANDOM_FOREST_CONFIGURATIONS,
    RANDOM_FOREST_RANDOM_STATE,
    RandomForestCandidateEvaluation,
    RandomForestConfiguration,
    WeightForecastRandomForestResult,
    train_weight_forecast_random_forest,
)
from weight_dynamics.modeling.temporal_split import (
    WeightForecastTemporalSplit,
    split_weight_forecast_matrix,
)
from weight_dynamics.modeling.training_contract import (
    UnsupportedWeightForecastHorizonError,
    WeightForecastContractRequiredError,
    WeightForecastTrainingContract,
    require_weight_forecast_training_contract,
    validate_weight_forecast_horizon,
    validate_weight_forecast_training_contract,
)

__all__ = [
    "UnsupportedWeightForecastHorizonError",
    "WeightForecastContractRequiredError",
    "WeightForecastTrainingContract",
    "require_weight_forecast_training_contract",
    "validate_weight_forecast_horizon",
    "validate_weight_forecast_training_contract",
    "DEFAULT_RANDOM_FOREST_CONFIGURATIONS",
    "DEFAULT_RIDGE_ALPHAS",
    "FittedWeightForecastPreprocessor",
    "ForecastMatrixSample",
    "PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES",
    "RANDOM_FOREST_RANDOM_STATE",
    "RandomForestCandidateEvaluation",
    "RandomForestConfiguration",
    "PreprocessedWeightForecastSplit",
    "RidgeAlphaEvaluation",
    "WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION",
    "WEIGHT_FORECAST_FEATURE_NAMES",
    "WeightForecastBaselineResult",
    "WeightForecastCandidateComparison",
    "WeightForecastModelArtifact",
    "WeightForecastModelEvaluation",
    "WeightForecastModelKind",
    "WeightForecastModelMatrix",
    "WeightForecastModelSelectionResult",
    "WeightForecastRandomForestResult",
    "WeightForecastRegressionMetrics",
    "WeightForecastTemporalSplit",
    "WeightForecastInferenceResult",
    "WeightForecastPrediction",
    "DEFAULT_WEIGHT_FORECAST_EXPLANATION_TOP_N",
    "WeightForecastExplanationResult",
    "WeightForecastFeatureImpact",
    "WeightForecastPredictionExplanation",
    "build_weight_forecast_model_artifact",
    "build_weight_forecast_model_matrix",
    "fit_weight_forecast_preprocessor",
    "load_weight_forecast_model_artifact",
    "preprocess_weight_forecast_split",
    "save_weight_forecast_model_artifact",
    "select_weight_forecast_model",
    "split_weight_forecast_matrix",
    "train_weight_forecast_baselines",
    "train_weight_forecast_random_forest",
    "transform_weight_forecast_matrix",
    "validate_weight_forecast_model_artifact",
    "predict_weight_forecast",
    "validate_weight_forecast_inference_result",
    "explain_weight_forecast",
    "validate_weight_forecast_explanation_result",
]
