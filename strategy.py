from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def equal_weight_portfolio(returns: pd.DataFrame) -> pd.Series:
    clean_returns = returns.dropna()
    if clean_returns.empty:
        raise ValueError("Returns data is empty after removing missing values.")
    weights = np.repeat(1 / clean_returns.shape[1], clean_returns.shape[1])
    portfolio = clean_returns @ weights
    portfolio.name = "equal_weight_portfolio"
    return portfolio


def equal_weight_weights(columns: pd.Index | list[str]) -> pd.Series:
    """Return equal weights for a list of assets."""
    assets = list(columns)
    if not assets:
        raise ValueError("At least one asset is required.")
    return pd.Series(np.repeat(1 / len(assets), len(assets)), index=assets, name="equal_weight_weights")


def _validate_non_empty_returns(returns: pd.DataFrame, name: str = "returns") -> pd.DataFrame:
    clean_returns = returns.dropna()
    if clean_returns.empty:
        raise ValueError(f"{name} is empty after removing missing values.")
    return clean_returns


def mean_variance_long_short_weights(
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    risk_aversion: float = 5.0,
    gross_exposure: float = 1.6,
    net_exposure: float = 1.0,
    covariance_ridge: float = 1e-6,
) -> pd.Series:
    aligned_means = expected_returns.dropna().copy()
    if aligned_means.empty:
        raise ValueError("Expected returns are empty after removing missing values.")
    if risk_aversion <= 0:
        raise ValueError("risk_aversion must be positive.")
    if gross_exposure < abs(net_exposure):
        raise ValueError("gross_exposure must be at least as large as abs(net_exposure).")

    covariance = covariance_matrix.reindex(index=aligned_means.index, columns=aligned_means.index).copy()
    if covariance.isna().any().any():
        raise ValueError("Covariance matrix contains missing values for the requested assets.")

    covariance_values = covariance.to_numpy(dtype=float)
    covariance_values = (covariance_values + covariance_values.T) / 2
    covariance_values = covariance_values + np.eye(len(aligned_means)) * covariance_ridge
    mean_values = aligned_means.to_numpy(dtype=float)

    short_exposure = (gross_exposure - net_exposure) / 2
    long_exposure = gross_exposure - short_exposure

    if short_exposure < 0 or long_exposure < 0:
        raise ValueError("Requested gross and net exposures imply invalid long/short exposures.")

    def objective(weights: np.ndarray) -> float:
        portfolio_mean = mean_values @ weights
        portfolio_variance = weights @ covariance_values @ weights
        return -(portfolio_mean - 0.5 * risk_aversion * portfolio_variance)

    asset_count = len(aligned_means)
    proxy_result = minimize(
        objective,
        np.repeat(net_exposure / asset_count, asset_count),
        method="SLSQP",
        constraints=[{"type": "eq", "fun": lambda weights: np.sum(weights) - net_exposure}],
        options={"maxiter": 1_000, "ftol": 1e-12},
    )
    if not proxy_result.success:
        raise ValueError(f"Proxy mean-variance optimization failed: {proxy_result.message}")

    proxy_weights = proxy_result.x
    short_count = int(np.sum(proxy_weights < 0))
    short_count = min(max(short_count, 1 if short_exposure > 0 else 0), asset_count - 1)

    ordered_assets = np.argsort(proxy_weights)
    short_mask = np.zeros(asset_count, dtype=bool)
    if short_count > 0:
        short_mask[ordered_assets[:short_count]] = True
    long_mask = ~short_mask

    bounds = [(None, 0.0) if is_short else (0.0, None) for is_short in short_mask]
    constraints = [
        {"type": "eq", "fun": lambda weights: np.sum(weights) - net_exposure},
        {"type": "eq", "fun": lambda weights, long_mask=long_mask: np.sum(weights[long_mask]) - long_exposure},
    ]

    initial_weights = np.where(long_mask, long_exposure / long_mask.sum(), 0.0)
    if short_count > 0:
        initial_weights[short_mask] = -short_exposure / short_count

    result = minimize(
        objective,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1_000, "ftol": 1e-12},
    )
    if not result.success:
        raise ValueError(f"Long/short optimization failed: {result.message}")

    leverage_label = f"{int(round(long_exposure * 100))}/{int(round(short_exposure * 100))}"
    weights = pd.Series(result.x, index=aligned_means.index, name=f"mean_variance_{leverage_label}_weights")
    realized_long_exposure = weights[weights > 0].sum()
    realized_short_exposure = weights[weights < 0].sum()

    if not np.isclose(weights.sum(), net_exposure, atol=1e-6):
        raise ValueError("Optimized weights do not satisfy the net exposure constraint.")
    if not np.isclose(realized_long_exposure, long_exposure, atol=1e-6):
        raise ValueError("Optimized weights do not satisfy the long exposure constraint.")
    if not np.isclose(realized_short_exposure, -short_exposure, atol=1e-6):
        raise ValueError("Optimized weights do not satisfy the short exposure constraint.")
    if not np.isclose(weights.abs().sum(), gross_exposure, atol=1e-6):
        raise ValueError("Optimized weights do not satisfy the gross exposure constraint.")

    return weights


def mean_variance_130_30_weights(
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    risk_aversion: float = 5.0,
    gross_exposure: float = 1.6,
    net_exposure: float = 1.0,
    covariance_ridge: float = 1e-6,
) -> pd.Series:
    return mean_variance_long_short_weights(
        expected_returns=expected_returns,
        covariance_matrix=covariance_matrix,
        risk_aversion=risk_aversion,
        gross_exposure=gross_exposure,
        net_exposure=net_exposure,
        covariance_ridge=covariance_ridge,
    )


def rolling_mean_variance_long_short_portfolio(
    returns: pd.DataFrame,
    training_weeks: int = 52 * 5,
    rebalance_frequency: int = 1,
    risk_aversion: float = 5.0,
    gross_exposure: float = 1.6,
    net_exposure: float = 1.0,
    covariance_ridge: float = 1e-6,
    portfolio_name: str = "mean_variance_long_short_portfolio",
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    clean_returns = _validate_non_empty_returns(returns)
    if training_weeks < 2:
        raise ValueError("training_weeks must be at least 2.")
    if len(clean_returns) <= training_weeks:
        raise ValueError("Not enough observations for the requested training window.")
    if rebalance_frequency < 1:
        raise ValueError("rebalance_frequency must be at least 1.")

    portfolio_records = []
    weight_history = []
    diagnostics = []

    for split_end in range(training_weeks, len(clean_returns), rebalance_frequency):
        train = clean_returns.iloc[split_end - training_weeks : split_end]
        next_date = clean_returns.index[split_end]
        next_returns = clean_returns.iloc[split_end]

        expected_returns = train.mean()
        covariance_matrix = train.cov()

        weights = mean_variance_long_short_weights(
            expected_returns=expected_returns,
            covariance_matrix=covariance_matrix,
            risk_aversion=risk_aversion,
            gross_exposure=gross_exposure,
            net_exposure=net_exposure,
            covariance_ridge=covariance_ridge,
        )
        weights.name = next_date
        portfolio_return = float(next_returns @ weights)

        portfolio_records.append({"date": next_date, "return": portfolio_return})
        weight_history.append(weights)
        diagnostics.append(
            {
                "date": next_date,
                "training_start": train.index[0],
                "training_end": train.index[-1],
                "training_size": len(train),
                "gross_exposure": weights.abs().sum(),
                "long_exposure": weights[weights > 0].sum(),
                "short_exposure": weights[weights < 0].sum(),
            }
        )

    portfolio = pd.Series(
        [record["return"] for record in portfolio_records],
        index=[record["date"] for record in portfolio_records],
        name=portfolio_name,
    )
    weights_df = pd.DataFrame(weight_history)
    diagnostics_df = pd.DataFrame(diagnostics).set_index("date")
    return portfolio, weights_df, diagnostics_df


def rolling_mean_variance_130_30_portfolio(
    returns: pd.DataFrame,
    training_weeks: int = 52 * 5,
    rebalance_frequency: int = 1,
    risk_aversion: float = 5.0,
    gross_exposure: float = 1.6,
    net_exposure: float = 1.0,
    covariance_ridge: float = 1e-6,
    portfolio_name: str = "mean_variance_130_30_portfolio",
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    return rolling_mean_variance_long_short_portfolio(
        returns=returns,
        training_weeks=training_weeks,
        rebalance_frequency=rebalance_frequency,
        risk_aversion=risk_aversion,
        gross_exposure=gross_exposure,
        net_exposure=net_exposure,
        covariance_ridge=covariance_ridge,
        portfolio_name=portfolio_name,
    )


def static_mean_variance_130_30_portfolio(
    returns: pd.DataFrame,
    initial_window: int = 52 * 5,
    risk_aversion: float = 5.0,
    gross_exposure: float = 1.6,
    net_exposure: float = 1.0,
    covariance_ridge: float = 1e-6,
    transaction_cost: float = 0.0,
    portfolio_name: str = "static_mean_variance_130_30_portfolio",
) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    """Estimate 130/30 mean-variance weights once and hold them through the OOS period."""
    clean_returns = _validate_non_empty_returns(returns)
    if initial_window < 2:
        raise ValueError("initial_window must be at least 2.")
    if len(clean_returns) <= initial_window:
        raise ValueError("Not enough observations for the requested initial window.")

    train = clean_returns.iloc[:initial_window]
    oos_returns = clean_returns.iloc[initial_window:]
    weights = mean_variance_130_30_weights(
        expected_returns=train.mean(),
        covariance_matrix=train.cov(),
        risk_aversion=risk_aversion,
        gross_exposure=gross_exposure,
        net_exposure=net_exposure,
        covariance_ridge=covariance_ridge,
    )

    weight_history = pd.DataFrame([weights.rename(date) for date in oos_returns.index])
    portfolio = (oos_returns * weight_history).sum(axis=1)
    turnover = pd.Series(0.0, index=oos_returns.index, name=f"{portfolio_name}_turnover")
    turnover.iloc[0] = weights.abs().sum()
    if transaction_cost > 0:
        portfolio = portfolio - transaction_cost * turnover
    portfolio.name = portfolio_name
    return portfolio, weight_history, turnover


def dynamic_mean_variance_130_30_portfolio(
    returns: pd.DataFrame,
    training_window: int = 52 * 5,
    rebalance_frequency: int = 26,
    risk_aversion: float = 5.0,
    gross_exposure: float = 1.6,
    net_exposure: float = 1.0,
    covariance_ridge: float = 1e-6,
    transaction_cost: float = 0.0,
    portfolio_name: str = "dynamic_mean_variance_130_30_portfolio",
) -> tuple[pd.Series, pd.DataFrame, pd.Series, pd.DataFrame]:
    """Run a rolling-window 130/30 mean-variance strategy with weights held between rebalances."""
    clean_returns = _validate_non_empty_returns(returns)
    if training_window < 2:
        raise ValueError("training_window must be at least 2.")
    if len(clean_returns) <= training_window:
        raise ValueError("Not enough observations for the requested training window.")
    if rebalance_frequency < 1:
        raise ValueError("rebalance_frequency must be at least 1.")

    portfolio_returns = []
    weight_history = []
    turnover_values = []
    diagnostics = []
    current_weights: pd.Series | None = None

    oos_returns = clean_returns.iloc[training_window:]
    for step, date in enumerate(oos_returns.index):
        split_end = training_window + step
        realized_returns = clean_returns.loc[date]
        is_rebalance_step = current_weights is None or step % rebalance_frequency == 0

        if is_rebalance_step:
            train = clean_returns.iloc[split_end - training_window : split_end]
            target_weights = mean_variance_130_30_weights(
                expected_returns=train.mean(),
                covariance_matrix=train.cov(),
                risk_aversion=risk_aversion,
                gross_exposure=gross_exposure,
                net_exposure=net_exposure,
                covariance_ridge=covariance_ridge,
            )
            turnover = target_weights.abs().sum() if current_weights is None else (target_weights - current_weights).abs().sum()
            current_weights = target_weights
            diagnostics.append(
                {
                    "date": date,
                    "training_start": train.index[0],
                    "training_end": train.index[-1],
                    "training_size": len(train),
                    "turnover": turnover,
                    "gross_exposure": current_weights.abs().sum(),
                    "long_exposure": current_weights[current_weights > 0].sum(),
                    "short_exposure": current_weights[current_weights < 0].sum(),
                }
            )
        else:
            turnover = 0.0

        current_weights = current_weights.copy()
        current_weights.name = date
        portfolio_return = float(realized_returns @ current_weights)
        if transaction_cost > 0:
            portfolio_return -= transaction_cost * turnover
        portfolio_returns.append(portfolio_return)
        weight_history.append(current_weights)
        turnover_values.append(turnover)

    portfolio = pd.Series(portfolio_returns, index=oos_returns.index, name=portfolio_name)
    weights_df = pd.DataFrame(weight_history)
    turnover = pd.Series(turnover_values, index=oos_returns.index, name=f"{portfolio_name}_turnover")
    diagnostics_df = pd.DataFrame(diagnostics).set_index("date")
    return portfolio, weights_df, turnover, diagnostics_df


def _project_bounded_simplex(
    values: pd.Series,
    lower_bound: float,
    upper_bound: float,
    target_sum: float = 1.0,
    tolerance: float = 1e-12,
    max_iterations: int = 10_000,
) -> pd.Series:
    if lower_bound > upper_bound:
        raise ValueError("lower_bound cannot be greater than upper_bound.")
    if lower_bound * len(values) - tolerance > target_sum or upper_bound * len(values) + tolerance < target_sum:
        raise ValueError("Bounds are infeasible for the requested target sum.")

    low = values.min() - upper_bound
    high = values.max() - lower_bound

    for _ in range(max_iterations):
        mid = (low + high) / 2
        projected = (values - mid).clip(lower=lower_bound, upper=upper_bound)
        total = projected.sum()

        if abs(total - target_sum) <= tolerance:
            return projected
        if total > target_sum:
            low = mid
        else:
            high = mid

    return (values - (low + high) / 2).clip(lower=lower_bound, upper=upper_bound)


def benchmark_tilt_long_only_weights(
    preds: pd.Series,
    benchmark_weights: pd.Series,
    alpha: float,
    max_weight: float = 0.20,
    max_short_weight: float = 0.0,
) -> pd.Series:
    aligned_preds, aligned_benchmark = preds.align(benchmark_weights, join="inner")
    if aligned_preds.empty:
        raise ValueError("Predictions and benchmark weights have no overlapping assets.")
    if max_weight <= 0:
        raise ValueError("max_weight must be positive.")
    if max_short_weight < 0:
        raise ValueError("max_short_weight must be non-negative.")

    centered_preds = aligned_preds - aligned_preds.mean()
    raw_weights = aligned_benchmark + alpha * centered_preds
    weights = _project_bounded_simplex(
        raw_weights,
        lower_bound=-max_short_weight,
        upper_bound=max_weight,
        target_sum=1.0,
    )
    weights.name = "benchmark_tilt_long_only_weights"
    return weights


def benchmark_tilt_long_only_portfolio(
    actual_returns: pd.DataFrame,
    forecast_returns: pd.DataFrame,
    benchmark_weights: pd.Series,
    alpha: float,
    max_weight: float = 0.20,
    max_short_weight: float = 0.0,
    use_previous_weights_as_benchmark: bool = False,
    portfolio_name: str = "benchmark_tilt_long_only_portfolio",
) -> tuple[pd.Series, pd.DataFrame]:
    aligned_actual, aligned_forecast = actual_returns.align(forecast_returns, join="inner", axis=0)
    aligned_actual, aligned_forecast = aligned_actual.align(aligned_forecast, join="inner", axis=1)

    if aligned_actual.empty:
        raise ValueError("Actual and forecast returns have no overlapping observations.")

    aligned_benchmark = benchmark_weights.reindex(aligned_actual.columns)
    if aligned_benchmark.isna().any():
        missing_assets = aligned_benchmark[aligned_benchmark.isna()].index.tolist()
        raise ValueError(f"Benchmark weights missing assets: {missing_assets}")

    weight_history = []
    current_benchmark = aligned_benchmark.copy()
    for date in aligned_forecast.index:
        weights = benchmark_tilt_long_only_weights(
            preds=aligned_forecast.loc[date],
            benchmark_weights=current_benchmark,
            alpha=alpha,
            max_weight=max_weight,
            max_short_weight=max_short_weight,
        )
        weights.name = date
        weight_history.append(weights)

        if use_previous_weights_as_benchmark:
            drifted_weights = weights * (1 + aligned_actual.loc[date])
            total_weight = drifted_weights.sum()
            if total_weight <= 0:
                raise ValueError("Drifted portfolio weights are not feasible after realized returns.")
            current_benchmark = drifted_weights / total_weight
        else:
            current_benchmark = aligned_benchmark.copy()

    weights_df = pd.DataFrame(weight_history)
    portfolio = (aligned_actual * weights_df).sum(axis=1)
    portfolio.name = portfolio_name
    return portfolio, weights_df


def _drift_portfolio_weights(weights: pd.Series, realized_returns: pd.Series) -> pd.Series:
    drifted_weights = weights * (1 + realized_returns.reindex(weights.index))
    total_weight = drifted_weights.sum()
    if total_weight <= 0:
        raise ValueError("Drifted portfolio weights are not feasible after realized returns.")
    return drifted_weights / total_weight


def forecast_magnitude_strategy(
    actual_returns: pd.DataFrame,
    forecast_returns: pd.DataFrame,
    alpha: float,
    initial_weights: pd.Series | None = None,
    lower_bound: float = -0.30,
    upper_bound: float = 0.30,
    net_exposure: float = 1.0,
    transaction_cost: float = 0.0,
    portfolio_name: str = "forecast_magnitude_strategy",
) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    """Tilt previous weights by centered forecasts and project weights back to feasible bounds."""
    aligned_actual, aligned_forecast = actual_returns.align(forecast_returns, join="inner", axis=0)
    aligned_actual, aligned_forecast = aligned_actual.align(aligned_forecast, join="inner", axis=1)
    if aligned_actual.empty:
        raise ValueError("Actual and forecast returns have no overlapping observations.")

    if initial_weights is None:
        current_weights = equal_weight_weights(aligned_actual.columns)
    else:
        current_weights = initial_weights.reindex(aligned_actual.columns)
        if current_weights.isna().any():
            raise ValueError("Initial weights are missing assets present in returns.")

    portfolio_returns = []
    weight_history = []
    turnover_values = []

    for date in aligned_actual.index:
        preds = aligned_forecast.loc[date].fillna(0.0)
        centered_preds = preds - preds.mean()
        raw_weights = current_weights + alpha * centered_preds
        target_weights = _project_bounded_simplex(
            raw_weights,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            target_sum=net_exposure,
        )
        turnover = (target_weights - current_weights).abs().sum()
        realized_return = float(aligned_actual.loc[date] @ target_weights)
        if transaction_cost > 0:
            realized_return -= transaction_cost * turnover

        target_weights.name = date
        portfolio_returns.append(realized_return)
        weight_history.append(target_weights)
        turnover_values.append(turnover)
        current_weights = target_weights

    portfolio = pd.Series(portfolio_returns, index=aligned_actual.index, name=portfolio_name)
    weights_df = pd.DataFrame(weight_history)
    turnover = pd.Series(turnover_values, index=aligned_actual.index, name=f"{portfolio_name}_turnover")
    return portfolio, weights_df, turnover


def _evaluate_portfolio_objective(returns: pd.Series, objective: str) -> float:
    clean_returns = returns.dropna()
    if clean_returns.empty:
        raise ValueError("Portfolio returns are empty after removing missing values.")

    if objective == "cumulative_return":
        return float((1 + clean_returns).prod() - 1)
    if objective == "sharpe_ratio":
        volatility = clean_returns.std()
        if volatility == 0 or np.isnan(volatility):
            return float("-inf")
        return float(clean_returns.mean() / volatility)

    raise ValueError("objective must be either 'sharpe_ratio' or 'cumulative_return'.")


def _simulate_benchmark_tilt_long_only_portfolio(
    actual_returns: pd.DataFrame,
    forecast_returns: pd.DataFrame,
    benchmark_weights: pd.Series,
    alpha: float,
    max_weight: float,
    max_short_weight: float,
    rebalance_frequency: int,
    use_previous_weights_as_benchmark: bool,
) -> tuple[pd.Series, pd.DataFrame]:
    aligned_actual, aligned_forecast = actual_returns.align(forecast_returns, join="inner", axis=0)
    aligned_actual, aligned_forecast = aligned_actual.align(aligned_forecast, join="inner", axis=1)

    if aligned_actual.empty:
        raise ValueError("Actual and forecast returns have no overlapping observations.")
    if rebalance_frequency < 1:
        raise ValueError("rebalance_frequency must be at least 1.")

    aligned_benchmark = benchmark_weights.reindex(aligned_actual.columns)
    if aligned_benchmark.isna().any():
        missing_assets = aligned_benchmark[aligned_benchmark.isna()].index.tolist()
        raise ValueError(f"Benchmark weights missing assets: {missing_assets}")

    weight_history: list[pd.Series] = []
    portfolio_returns: list[float] = []
    benchmark_reference = aligned_benchmark.copy()
    current_weights: pd.Series | None = None

    for step, date in enumerate(aligned_forecast.index):
        is_rebalance_step = current_weights is None or step % rebalance_frequency == 0

        if is_rebalance_step:
            current_weights = benchmark_tilt_long_only_weights(
                preds=aligned_forecast.loc[date],
                benchmark_weights=benchmark_reference,
                alpha=alpha,
                max_weight=max_weight,
                max_short_weight=max_short_weight,
            )

        current_weights = current_weights.copy()
        current_weights.name = date
        realized_returns = aligned_actual.loc[date]
        portfolio_returns.append(float(realized_returns @ current_weights))
        weight_history.append(current_weights)
        drifted_weights = _drift_portfolio_weights(current_weights, realized_returns)

        if is_rebalance_step:
            if use_previous_weights_as_benchmark:
                benchmark_reference = drifted_weights
            else:
                benchmark_reference = aligned_benchmark.copy()

        current_weights = drifted_weights

    portfolio = pd.Series(portfolio_returns, index=aligned_actual.index, name="benchmark_tilt_long_only_portfolio")
    weights_df = pd.DataFrame(weight_history)
    return portfolio, weights_df


def cumulative_returns(returns: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Convert log-return series or frames to cumulative simple returns."""
    return np.exp(returns.cumsum()) - 1


def portfolio_summary(
    returns: pd.Series,
    periods_per_year: int = 52,
    turnover: pd.Series | None = None,
    transaction_cost: float = 0.0,
) -> pd.Series:
    """Summarize a weekly log-return strategy with thesis reporting metrics."""
    clean_returns = returns.dropna()
    if clean_returns.empty:
        raise ValueError("Returns series is empty after removing missing values.")
    annualized_return = np.exp(clean_returns.mean() * periods_per_year) - 1
    annualized_volatility = clean_returns.std() * np.sqrt(periods_per_year)
    sharpe_ratio = np.nan
    if annualized_volatility != 0:
        sharpe_ratio = annualized_return / annualized_volatility
    cumulative = cumulative_returns(clean_returns)
    running_max = cumulative.add(1).cummax()
    drawdown = cumulative.add(1) / running_max - 1
    aligned_turnover = None
    if turnover is not None:
        aligned_turnover = turnover.reindex(clean_returns.index).fillna(0.0)

    summary = pd.Series(
        {
            "cumulative_return": cumulative.iloc[-1],
            "annualized_return": annualized_return,
            "annualized_volatility": annualized_volatility,
            "sharpe_ratio": sharpe_ratio,
            "maximum_drawdown": drawdown.min(),
            "turnover": np.nan if aligned_turnover is None else aligned_turnover.mean(),
            "transaction_cost_adjusted_return": (
                cumulative.iloc[-1] if transaction_cost > 0 else np.nan
            ),
        }
    )
    summary.name = clean_returns.name or "portfolio"
    return summary


def portfolio_vs_benchmark(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    portfolio_name: str,
    benchmark_name: str,
) -> pd.DataFrame:
    combined = pd.concat(
        [
            portfolio_returns.rename(portfolio_name),
            benchmark_returns.rename(benchmark_name),
        ],
        axis=1,
    ).dropna()
    if combined.empty:
        raise ValueError("Portfolio and benchmark have no overlapping observations.")
    return combined


def rolling_alpha_benchmark_tilt_portfolio(
    actual_returns: pd.DataFrame,
    forecast_returns: pd.DataFrame,
    benchmark_weights: pd.Series,
    alpha_grid: list[float] | tuple[float, ...] | np.ndarray,
    selection_window: int,
    objective: str = "sharpe_ratio",
    rebalance_frequency: int = 1,
    max_weight: float = 0.20,
    max_short_weight: float = 0.0,
    use_previous_weights_as_benchmark: bool = False,
    portfolio_name: str = "rolling_alpha_benchmark_tilt_portfolio",
    show_progress: bool = False,
    progress_label: str = "Rolling alpha selection",
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    aligned_actual, aligned_forecast = actual_returns.align(forecast_returns, join="inner", axis=0)
    aligned_actual, aligned_forecast = aligned_actual.align(aligned_forecast, join="inner", axis=1)

    if aligned_actual.empty:
        raise ValueError("Actual and forecast returns have no overlapping observations.")
    if selection_window < 1:
        raise ValueError("selection_window must be at least 1.")
    if len(aligned_actual) <= selection_window:
        raise ValueError("Not enough observations for the requested alpha selection window.")
    if rebalance_frequency < 1:
        raise ValueError("rebalance_frequency must be at least 1.")

    alpha_candidates = [float(alpha) for alpha in alpha_grid]
    if not alpha_candidates:
        raise ValueError("alpha_grid must contain at least one candidate alpha.")

    portfolio_records = []
    weight_history = []
    diagnostics = []
    current_weights: pd.Series | None = None
    benchmark_reference = benchmark_weights.reindex(aligned_actual.columns)
    if benchmark_reference.isna().any():
        missing_assets = benchmark_reference[benchmark_reference.isna()].index.tolist()
        raise ValueError(f"Benchmark weights missing assets: {missing_assets}")

    selected_alpha: float | None = None
    total_steps = len(aligned_actual) - selection_window
    progress_interval = max(1, total_steps // 20)

    for step, split_end in enumerate(range(selection_window, len(aligned_actual))):
        calibration_actual = aligned_actual.iloc[split_end - selection_window : split_end]
        calibration_forecast = aligned_forecast.iloc[split_end - selection_window : split_end]
        date = aligned_actual.index[split_end]
        realized_returns = aligned_actual.iloc[split_end]
        is_rebalance_step = current_weights is None or step % rebalance_frequency == 0

        if show_progress and (
            step == 0 or step == total_steps - 1 or step % progress_interval == 0
        ):
            print(f"{progress_label}: {step + 1}/{total_steps} ({date.date()})", flush=True)

        if is_rebalance_step:
            alpha_scores = []
            for candidate_alpha in alpha_candidates:
                candidate_portfolio, _ = _simulate_benchmark_tilt_long_only_portfolio(
                    actual_returns=calibration_actual,
                    forecast_returns=calibration_forecast,
                    benchmark_weights=benchmark_reference,
                    alpha=candidate_alpha,
                    max_weight=max_weight,
                    max_short_weight=max_short_weight,
                    rebalance_frequency=rebalance_frequency,
                    use_previous_weights_as_benchmark=use_previous_weights_as_benchmark,
                )
                candidate_score = _evaluate_portfolio_objective(candidate_portfolio, objective=objective)
                alpha_scores.append({"alpha": candidate_alpha, "score": candidate_score})

            score_table = pd.DataFrame(alpha_scores).sort_values(["score", "alpha"], ascending=[False, True])
            selected_alpha = float(score_table.iloc[0]["alpha"])
            selected_score = float(score_table.iloc[0]["score"])
            target_weights = benchmark_tilt_long_only_weights(
                preds=aligned_forecast.loc[date],
                benchmark_weights=benchmark_reference,
                alpha=selected_alpha,
                max_weight=max_weight,
                max_short_weight=max_short_weight,
            )
            current_weights = target_weights
        else:
            selected_score = np.nan
            score_table = None

        current_weights = current_weights.copy()
        current_weights.name = date
        portfolio_records.append({"date": date, "return": float(realized_returns @ current_weights)})
        weight_history.append(current_weights)
        drifted_weights = _drift_portfolio_weights(current_weights, realized_returns)

        diagnostics.append(
            {
                "date": date,
                "selected_alpha": selected_alpha,
                "selection_score": selected_score,
                "objective": objective,
                "rebalanced": is_rebalance_step,
                "selection_window": selection_window,
                "rebalance_frequency": rebalance_frequency,
                "gross_exposure": current_weights.abs().sum(),
                "net_exposure": current_weights.sum(),
            }
        )

        if is_rebalance_step:
            if use_previous_weights_as_benchmark:
                benchmark_reference = drifted_weights
            else:
                benchmark_reference = benchmark_weights.reindex(aligned_actual.columns).copy()

        current_weights = drifted_weights

    portfolio = pd.Series(
        [record["return"] for record in portfolio_records],
        index=[record["date"] for record in portfolio_records],
        name=portfolio_name,
    )
    weights_df = pd.DataFrame(weight_history)
    diagnostics_df = pd.DataFrame(diagnostics).set_index("date")
    return portfolio, weights_df, diagnostics_df
