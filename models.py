from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA

DEFAULT_CANDIDATE_MODELS_WITH_MEAN = (
    "Mean",
    "AR(1)",
    "AR(2)",
    "AR(4)",
    "MA(1)",
    "MA(2)",
    "ARMA(1,1)",
    "ARMA(2,1)",
    "ARMA(1,2)",
    "ARMA(2,2)",
)
DEFAULT_CANDIDATE_MODELS_WITHOUT_MEAN = tuple(
    model for model in DEFAULT_CANDIDATE_MODELS_WITH_MEAN if model != "Mean"
)


def candidate_model_family(include_mean: bool = True) -> tuple[str, ...]:
    """Return the final ARMA-family candidate set with optional mean-only model."""
    if include_mean:
        return DEFAULT_CANDIDATE_MODELS_WITH_MEAN
    return DEFAULT_CANDIDATE_MODELS_WITHOUT_MEAN


def _validate_non_empty_series(series: pd.Series, name: str = "series") -> pd.Series:
    clean_series = series.dropna()
    if clean_series.empty:
        raise ValueError(f"{name} is empty after removing missing values.")
    return clean_series


def significant_lags(series: pd.Series, max_lag: int = 12, alpha: float = 0.05) -> tuple[pd.DataFrame, float]:
    series = _validate_non_empty_series(series)
    n = len(series)
    z_score = NormalDist().inv_cdf(1 - alpha / 2)
    critical_value = z_score / np.sqrt(n)

    rows = []
    for lag in range(1, max_lag + 1):
        acf_value = series.autocorr(lag=lag)
        rows.append(
            {
                "lag": lag,
                "autocorrelation": acf_value,
                "significant": abs(acf_value) > critical_value,
            }
        )

    return pd.DataFrame(rows), critical_value


def lag_significance_by_asset(
    returns: pd.DataFrame, max_lag: int = 12, alpha: float = 0.05
) -> dict[str, pd.DataFrame]:
    results: dict[str, pd.DataFrame] = {}
    for asset in returns.columns:
        result, critical_value = significant_lags(returns[asset], max_lag=max_lag, alpha=alpha)
        result["critical_value"] = critical_value
        results[asset] = result
    return results


def fit_ar_model(series: pd.Series, lags: int = 1, trend: str = "c"):
    clean_series = _validate_non_empty_series(series)
    if len(clean_series) <= lags:
        raise ValueError(f"Not enough observations to fit AR({lags}).")
    return AutoReg(clean_series, lags=lags, trend=trend, old_names=False).fit()


def fit_arma_family_model(
    series: pd.Series,
    model_name: str,
    trend: str = "c",
):
    clean_series = _validate_non_empty_series(series)
    model_orders = {
        "Mean": (0, 0, 0),
        "AR(1)": (1, 0, 0),
        "AR(2)": (2, 0, 0),
        "AR(4)": (4, 0, 0),
        "MA(1)": (0, 0, 1),
        "MA(2)": (0, 0, 2),
        "ARMA(1,1)": (1, 0, 1),
        "ARMA(2,1)": (2, 0, 1),
        "ARMA(1,2)": (1, 0, 2),
        "ARMA(2,2)": (2, 0, 2),
    }
    if model_name not in model_orders:
        raise ValueError(f"Unsupported model_name '{model_name}'.")

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Non-stationary starting autoregressive parameters found. Using zeros as starting parameters.",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="Non-invertible starting MA parameters found. Using zeros as starting parameters.",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="Maximum Likelihood optimization failed to converge. Check mle_retvals",
            category=ConvergenceWarning,
        )
        return ARIMA(clean_series, order=model_orders[model_name], trend=trend).fit()


def select_ar_lag(series: pd.Series, max_lag: int = 12, ic: str = "bic") -> tuple[int, pd.DataFrame]:
    clean_series = _validate_non_empty_series(series)
    feasible_max_lag = min(max_lag, len(clean_series) - 1)
    if feasible_max_lag < 1:
        raise ValueError("At least two observations are required to select an AR lag.")

    scores = []
    for lag in range(1, feasible_max_lag + 1):
        fitted = fit_ar_model(clean_series, lags=lag)
        scores.append({"lag": lag, "aic": fitted.aic, "bic": fitted.bic, "hqic": fitted.hqic})

    score_table = pd.DataFrame(scores)
    best_lag = int(score_table.sort_values(ic).iloc[0]["lag"])
    return best_lag, score_table


def select_best_arma_family_model(
    series: pd.Series,
    ic: str = "bic",
    trend: str = "c",
    candidate_models: tuple[str, ...] = DEFAULT_CANDIDATE_MODELS_WITH_MEAN,
) -> tuple[str, pd.DataFrame]:
    clean_series = _validate_non_empty_series(series)
    if len(clean_series) < 5:
        raise ValueError("At least five observations are required to compare AR/MA/ARMA models.")

    scores = []
    for model_name in candidate_models:
        try:
            fitted = fit_arma_family_model(clean_series, model_name=model_name, trend=trend)
            scores.append(
                {
                    "model_name": model_name,
                    "aic": fitted.aic,
                    "bic": fitted.bic,
                    "hqic": fitted.hqic,
                    "fit_success": True,
                }
            )
        except Exception as exc:
            scores.append(
                {
                    "model_name": model_name,
                    "aic": np.inf,
                    "bic": np.inf,
                    "hqic": np.inf,
                    "fit_success": False,
                    "error": str(exc),
                }
            )

    score_table = pd.DataFrame(scores).sort_values([ic, "model_name"]).reset_index(drop=True)
    if not np.isfinite(score_table.iloc[0][ic]):
        raise ValueError("No candidate model could be fitted successfully.")
    best_model_name = str(score_table.iloc[0]["model_name"])
    return best_model_name, score_table


def arma_family_backtest(
    series: pd.Series,
    training_window: int = 260,
    initial_window: int = 260,
    window_type: str = "rolling",
    ic: str = "bic",
    model_selection_frequency: int = 26,
    trend: str = "c",
    candidate_models: tuple[str, ...] = DEFAULT_CANDIDATE_MODELS_WITH_MEAN,
    show_progress: bool = False,
    progress_label: str | None = None,
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Run a one-step-ahead ARMA-family backtest with periodic BIC model selection.

    The model is selected using only observations before the forecast date. Rolling
    windows use the latest ``training_window`` observations; expanding windows use
    all observations from the start through the split date after ``initial_window``.
    """
    clean_series = _validate_non_empty_series(series)
    if window_type not in {"rolling", "expanding"}:
        raise ValueError("window_type must be either 'rolling' or 'expanding'.")
    if model_selection_frequency < 1:
        raise ValueError("model_selection_frequency must be at least 1.")

    start_index = training_window if window_type == "rolling" else initial_window
    if start_index < 5:
        raise ValueError("The estimation window must be at least 5 observations.")
    if start_index >= len(clean_series):
        raise ValueError("The estimation window must be smaller than the sample size.")

    records = []
    model_diagnostics: dict[int, pd.DataFrame] = {}
    selected_model: str | None = None
    total_steps = len(clean_series) - start_index
    progress_interval = max(1, total_steps // 20)

    for step_number, split_end in enumerate(range(start_index, len(clean_series)), start=1):
        if window_type == "rolling":
            train = clean_series.iloc[split_end - training_window : split_end]
        else:
            train = clean_series.iloc[:split_end]

        is_reselection_step = selected_model is None or (step_number - 1) % model_selection_frequency == 0

        if show_progress and (
            step_number == 1 or step_number == total_steps or step_number % progress_interval == 0
        ):
            label = progress_label or str(series.name or "series")
            current_date = clean_series.index[split_end]
            date_label = current_date.date() if hasattr(current_date, "date") else current_date
            print(f"{label}: {step_number}/{total_steps} ({date_label})", flush=True)

        if is_reselection_step:
            selected_model, score_table = select_best_arma_family_model(
                train,
                ic=ic,
                trend=trend,
                candidate_models=candidate_models,
            )
            model_diagnostics[split_end] = score_table

        fitted_model = fit_arma_family_model(train, model_name=selected_model, trend=trend)
        forecast = float(np.asarray(fitted_model.forecast(steps=1))[0])
        actual = float(clean_series.iloc[split_end])

        records.append(
            {
                "date": clean_series.index[split_end],
                "actual": actual,
                "forecast": forecast,
                "error": actual - forecast,
                "selected_model": selected_model,
                "model_reselected": is_reselection_step,
                "training_size": len(train),
                "window_type": window_type,
            }
        )

    result = pd.DataFrame(records).set_index("date")
    return result, model_diagnostics


def arma_family_backtest_panel(
    returns: pd.DataFrame,
    training_window: int = 260,
    initial_window: int = 260,
    window_type: str = "rolling",
    ic: str = "bic",
    model_selection_frequency: int = 26,
    trend: str = "c",
    candidate_models: tuple[str, ...] = DEFAULT_CANDIDATE_MODELS_WITH_MEAN,
    show_progress: bool = False,
    progress_label: str = "ARMA-family panel backtest",
    show_step_progress: bool = False,
) -> dict[str, pd.DataFrame]:
    """Run the unified ARMA-family backtest for every asset in a return panel."""
    results: dict[str, pd.DataFrame] = {}
    total_assets = len(returns.columns)
    for asset_number, asset in enumerate(returns.columns, start=1):
        if show_progress:
            print(f"{progress_label}: {asset_number}/{total_assets} - {asset}", flush=True)
        asset_result, _ = arma_family_backtest(
            returns[asset],
            training_window=training_window,
            initial_window=initial_window,
            window_type=window_type,
            ic=ic,
            model_selection_frequency=model_selection_frequency,
            trend=trend,
            candidate_models=candidate_models,
            show_progress=show_step_progress,
            progress_label=f"{progress_label} | {asset}",
        )
        results[asset] = asset_result
    return results


def forecast_panel_matrices(backtest_results: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convert per-asset backtest results into forecast, actual, and selected-model matrices."""
    forecast_matrix = pd.DataFrame({asset: result["forecast"] for asset, result in backtest_results.items()})
    actual_matrix = pd.DataFrame({asset: result["actual"] for asset, result in backtest_results.items()})
    selected_model_history = pd.DataFrame(
        {asset: result["selected_model"] for asset, result in backtest_results.items()}
    )
    return forecast_matrix, actual_matrix, selected_model_history


def expanding_window_ar_backtest(
    series: pd.Series,
    initial_window: int,
    max_lag: int = 12,
    ic: str = "bic",
    lag_selection_frequency: int = 4,
    trend: str = "c",
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    clean_series = _validate_non_empty_series(series)
    if initial_window < 3:
        raise ValueError("initial_window must be at least 3 observations.")
    if initial_window >= len(clean_series):
        raise ValueError("initial_window must be smaller than the sample size.")
    if lag_selection_frequency < 1:
        raise ValueError("lag_selection_frequency must be at least 1.")

    records = []
    lag_diagnostics: dict[int, pd.DataFrame] = {}
    selected_lag: int | None = None

    for split_end in range(initial_window, len(clean_series)):
        train = clean_series.iloc[:split_end]
        is_reselection_step = selected_lag is None or (split_end - initial_window) % lag_selection_frequency == 0

        if is_reselection_step:
            selected_lag, score_table = select_ar_lag(train, max_lag=max_lag, ic=ic)
            lag_diagnostics[split_end] = score_table

        fitted_model = fit_ar_model(train, lags=selected_lag, trend=trend)
        forecast = float(np.asarray(fitted_model.forecast(steps=1))[0])
        actual = float(clean_series.iloc[split_end])

        records.append(
            {
                "date": clean_series.index[split_end],
                "actual": actual,
                "forecast": forecast,
                "error": actual - forecast,
                "selected_lag": selected_lag,
                "lag_reselected": is_reselection_step,
                "training_size": len(train),
            }
        )

    result = pd.DataFrame(records).set_index("date")
    return result, lag_diagnostics


def expanding_window_arma_family_backtest(
    series: pd.Series,
    initial_window: int,
    ic: str = "bic",
    model_selection_frequency: int = 4,
    trend: str = "c",
    candidate_models: tuple[str, ...] = DEFAULT_CANDIDATE_MODELS_WITH_MEAN,
    show_progress: bool = False,
    progress_label: str | None = None,
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    clean_series = _validate_non_empty_series(series)
    if initial_window < 5:
        raise ValueError("initial_window must be at least 5 observations.")
    if initial_window >= len(clean_series):
        raise ValueError("initial_window must be smaller than the sample size.")
    if model_selection_frequency < 1:
        raise ValueError("model_selection_frequency must be at least 1.")

    records = []
    model_diagnostics: dict[int, pd.DataFrame] = {}
    selected_model: str | None = None
    total_steps = len(clean_series) - initial_window
    progress_interval = max(1, total_steps // 20)

    for step_number, split_end in enumerate(range(initial_window, len(clean_series)), start=1):
        train = clean_series.iloc[:split_end]
        is_reselection_step = selected_model is None or (split_end - initial_window) % model_selection_frequency == 0

        if show_progress and (
            step_number == 1 or step_number == total_steps or step_number % progress_interval == 0
        ):
            label = progress_label or str(series.name or "series")
            current_date = clean_series.index[split_end]
            date_label = current_date.date() if hasattr(current_date, "date") else current_date
            print(f"{label}: {step_number}/{total_steps} ({date_label})", flush=True)

        if is_reselection_step:
            selected_model, score_table = select_best_arma_family_model(
                train,
                ic=ic,
                trend=trend,
                candidate_models=candidate_models,
            )
            model_diagnostics[split_end] = score_table

        fitted_model = fit_arma_family_model(train, model_name=selected_model, trend=trend)
        forecast = float(np.asarray(fitted_model.forecast(steps=1))[0])
        actual = float(clean_series.iloc[split_end])

        records.append(
            {
                "date": clean_series.index[split_end],
                "actual": actual,
                "forecast": forecast,
                "error": actual - forecast,
                "selected_model": selected_model,
                "model_reselected": is_reselection_step,
                "training_size": len(train),
            }
        )

    result = pd.DataFrame(records).set_index("date")
    return result, model_diagnostics


def expanding_window_ar_backtest_panel(
    returns: pd.DataFrame,
    initial_window: int,
    max_lag: int = 12,
    ic: str = "bic",
    lag_selection_frequency: int = 4,
    trend: str = "c",
) -> dict[str, pd.DataFrame]:
    results: dict[str, pd.DataFrame] = {}
    for asset in returns.columns:
        asset_result, _ = expanding_window_ar_backtest(
            returns[asset],
            initial_window=initial_window,
            max_lag=max_lag,
            ic=ic,
            lag_selection_frequency=lag_selection_frequency,
            trend=trend,
        )
        results[asset] = asset_result
    return results


def expanding_window_arma_family_backtest_panel(
    returns: pd.DataFrame,
    initial_window: int,
    ic: str = "bic",
    model_selection_frequency: int = 4,
    trend: str = "c",
    candidate_models: tuple[str, ...] = DEFAULT_CANDIDATE_MODELS_WITH_MEAN,
    show_progress: bool = False,
    progress_label: str = "ARMA-family panel backtest",
    show_step_progress: bool = False,
) -> dict[str, pd.DataFrame]:
    results: dict[str, pd.DataFrame] = {}
    total_assets = len(returns.columns)
    for asset_number, asset in enumerate(returns.columns, start=1):
        if show_progress:
            print(f"{progress_label}: {asset_number}/{total_assets} - {asset}", flush=True)
        asset_result, _ = expanding_window_arma_family_backtest(
            returns[asset],
            initial_window=initial_window,
            ic=ic,
            model_selection_frequency=model_selection_frequency,
            trend=trend,
            candidate_models=candidate_models,
            show_progress=show_step_progress,
            progress_label=f"{progress_label} | {asset}",
        )
        results[asset] = asset_result
    return results


def forecast_metrics(backtest_result: pd.DataFrame) -> pd.Series:
    if backtest_result.empty:
        raise ValueError("Backtest result is empty.")

    evaluation = backtest_result.dropna(subset=["actual", "forecast"]).copy()
    if evaluation.empty:
        raise ValueError("Backtest result has no valid forecast/actual pairs.")

    errors = evaluation["error"]
    directional_hits = np.sign(evaluation["actual"]) == np.sign(evaluation["forecast"])
    correlation = evaluation["actual"].corr(evaluation["forecast"])

    return pd.Series(
        {
            "observations": len(evaluation),
            "mae": errors.abs().mean(),
            "rmse": float(np.sqrt((errors**2).mean())),
            "mean_error": errors.mean(),
            "hit_ratio": directional_hits.mean(),
            "actual_forecast_corr": correlation,
        }
    )


def forecast_metrics_by_asset(backtest_results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    metrics = {asset: forecast_metrics(result) for asset, result in backtest_results.items()}
    return pd.DataFrame(metrics).T


def save_backtest_results(
    backtest_results: dict[str, pd.DataFrame],
    filepath: str | Path,
) -> None:
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        pickle.dump(backtest_results, handle)


def load_backtest_results(filepath: str | Path) -> dict[str, pd.DataFrame]:
    source = Path(filepath)
    if not source.exists():
        raise FileNotFoundError(f"Saved file not found: {source}")

    with source.open("rb") as handle:
        backtest_results = pickle.load(handle)

    if not isinstance(backtest_results, dict):
        raise ValueError("Saved backtest results must be a dictionary keyed by asset.")

    for asset, result in backtest_results.items():
        if not isinstance(result, pd.DataFrame):
            raise ValueError(f"Backtest result for asset '{asset}' is not a pandas DataFrame.")

    return backtest_results
