"""Train and evaluate a deterministic Random Forest weight model."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from math import isfinite
from numbers import Real

from sklearn.ensemble import RandomForestRegressor

from weight_dynamics.modeling.evaluation import (
    WeightForecastModelEvaluation,
    WeightForecastRegressionMetrics,
    build_weight_forecast_predictions,
    calculate_weight_forecast_metrics,
    evaluate_weight_forecast_regressor,
    validate_preprocessed_weight_forecast_split,
)
from weight_dynamics.modeling.preprocessing import (
    FittedWeightForecastPreprocessor,
    PreprocessedWeightForecastSplit,
)

RANDOM_FOREST_RANDOM_STATE = 42


@dataclass(frozen=True, slots=True)
class RandomForestConfiguration:
    """Hyperparameters for one Random Forest candidate."""

    n_estimators: int
    max_depth: int | None
    min_samples_leaf: int
    max_features: float


DEFAULT_RANDOM_FOREST_CONFIGURATIONS = (
    RandomForestConfiguration(
        n_estimators=200,
        max_depth=4,
        min_samples_leaf=2,
        max_features=0.5,
    ),
    RandomForestConfiguration(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=2,
        max_features=0.75,
    ),
    RandomForestConfiguration(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=1,
        max_features=1.0,
    ),
)


@dataclass(frozen=True, slots=True)
class RandomForestCandidateEvaluation:
    """Validation result for one Random Forest configuration."""

    configuration: RandomForestConfiguration
    validation_metrics: WeightForecastRegressionMetrics


@dataclass(frozen=True, slots=True, eq=False)
class WeightForecastRandomForestResult:
    """Selected Random Forest and its chronological evaluation."""

    validation_start_date: date
    test_start_date: date
    preprocessor: FittedWeightForecastPreprocessor
    selected_configuration: RandomForestConfiguration
    candidates: tuple[RandomForestCandidateEvaluation, ...]
    model: RandomForestRegressor
    evaluation: WeightForecastModelEvaluation


def _validate_configuration(
    configuration: RandomForestConfiguration,
) -> RandomForestConfiguration:
    """Validate and normalize one candidate configuration."""

    if not isinstance(
        configuration,
        RandomForestConfiguration,
    ):
        raise TypeError(
            "Each configuration must be a RandomForestConfiguration.",
        )

    if type(configuration.n_estimators) is not int or configuration.n_estimators < 1:
        raise ValueError(
            "n_estimators must be an integer greater than zero.",
        )

    if configuration.max_depth is not None and (
        type(configuration.max_depth) is not int or configuration.max_depth < 1
    ):
        raise ValueError(
            "max_depth must be None or an integer greater than zero.",
        )

    if type(configuration.min_samples_leaf) is not int or configuration.min_samples_leaf < 1:
        raise ValueError(
            "min_samples_leaf must be an integer greater than zero.",
        )

    if isinstance(configuration.max_features, bool) or not isinstance(
        configuration.max_features, Real
    ):
        raise TypeError(
            "max_features must be a real number.",
        )

    normalized_max_features = float(configuration.max_features)

    if not isfinite(normalized_max_features) or not 0 < normalized_max_features <= 1:
        raise ValueError(
            "max_features must be finite and greater than zero and at most one.",
        )

    return RandomForestConfiguration(
        n_estimators=configuration.n_estimators,
        max_depth=configuration.max_depth,
        min_samples_leaf=configuration.min_samples_leaf,
        max_features=normalized_max_features,
    )


def _normalize_configurations(
    configurations: Iterable[RandomForestConfiguration],
) -> tuple[RandomForestConfiguration, ...]:
    """Validate candidates while preserving their input order."""

    if isinstance(configurations, (str, bytes)):
        raise TypeError(
            "configurations must be an iterable of RandomForestConfiguration objects.",
        )

    try:
        candidate_values = tuple(configurations)
    except TypeError as error:
        raise TypeError(
            "configurations must be an iterable of RandomForestConfiguration objects.",
        ) from error

    if not candidate_values:
        raise ValueError(
            "configurations must contain at least one candidate.",
        )

    normalized_configurations = tuple(
        _validate_configuration(configuration) for configuration in candidate_values
    )

    if len(set(normalized_configurations)) != len(normalized_configurations):
        raise ValueError(
            "Random Forest configurations must be unique.",
        )

    return normalized_configurations


def _build_model(
    configuration: RandomForestConfiguration,
) -> RandomForestRegressor:
    """Create a reproducible Random Forest regressor."""

    return RandomForestRegressor(
        n_estimators=configuration.n_estimators,
        criterion="squared_error",
        max_depth=configuration.max_depth,
        min_samples_split=2,
        min_samples_leaf=configuration.min_samples_leaf,
        max_features=configuration.max_features,
        bootstrap=True,
        oob_score=False,
        n_jobs=1,
        random_state=RANDOM_FOREST_RANDOM_STATE,
    )


def train_weight_forecast_random_forest(
    split: PreprocessedWeightForecastSplit,
    *,
    configurations: Iterable[RandomForestConfiguration] = DEFAULT_RANDOM_FOREST_CONFIGURATIONS,
) -> WeightForecastRandomForestResult:
    """Select Random Forest hyperparameters by validation MAE."""

    validate_preprocessed_weight_forecast_split(split)
    normalized_configurations = _normalize_configurations(configurations)

    candidates: list[RandomForestCandidateEvaluation] = []

    for configuration in normalized_configurations:
        candidate_model = _build_model(configuration)
        candidate_model.fit(
            split.train.features,
            split.train.targets,
        )
        validation_predictions = build_weight_forecast_predictions(
            candidate_model,
            split.validation,
        )
        validation_metrics = calculate_weight_forecast_metrics(
            split.validation.targets,
            validation_predictions,
        )

        candidates.append(
            RandomForestCandidateEvaluation(
                configuration=configuration,
                validation_metrics=validation_metrics,
            )
        )

    selected_index = min(
        range(len(candidates)),
        key=lambda index: (
            candidates[index].validation_metrics.mean_absolute_error_kg,
            index,
        ),
    )
    selected_configuration = candidates[selected_index].configuration

    selected_model = _build_model(
        selected_configuration,
    )
    selected_model.fit(
        split.train.features,
        split.train.targets,
    )

    return WeightForecastRandomForestResult(
        validation_start_date=split.validation_start_date,
        test_start_date=split.test_start_date,
        preprocessor=split.preprocessor,
        selected_configuration=selected_configuration,
        candidates=tuple(candidates),
        model=selected_model,
        evaluation=evaluate_weight_forecast_regressor(
            selected_model,
            split,
        ),
    )
