from __future__ import annotations

import pandas as pd
import numpy as np
import yfinance as yf

DEFAULT_START_DATE = "2010-01-01"
DEFAULT_END_DATE = "2026-12-31"
WEEKLY_FREQUENCY = "W-FRI"

TICKERS_US = ["XLK", "XLV", "XLI", "XLF", "XLE", "XLY", "XLP", "XLB", "XLU", "VOX", "VNQ"]
TICKERS_EU = [
    "EXV3.DE",
    "EXH1.DE",
    "EXI5.DE",
    "EXV1.DE",
    "EXH9.DE",
    "EXH8.DE",
    "EXH7.DE",
    "EXV2.DE",
    "EXV4.DE",
    "EXH4.DE",
    "EXV6.DE",
]

BENCHMARK_US = "SPY"
BENCHMARK_EU = "EXSA.DE"


def _to_named_series(data: pd.Series | pd.DataFrame, name: str) -> pd.Series | pd.DataFrame:
    if isinstance(data, pd.DataFrame) and data.shape[1] == 1:
        series = data.iloc[:, 0].copy()
        series.name = name
        return series
    if isinstance(data, pd.Series):
        data = data.copy()
        data.name = name
    return data


def download_close_prices(
    tickers: list[str] | str,
    start: str = DEFAULT_START_DATE,
    end: str | None = DEFAULT_END_DATE,
    auto_adjust: bool = True,
) -> pd.Series | pd.DataFrame:
    data = yf.download(tickers, start=start, end=end, auto_adjust=auto_adjust)["Close"]
    if isinstance(tickers, str):
        data = _to_named_series(data, tickers)
    return data


def resample_weekly_last(data: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    return data.resample(WEEKLY_FREQUENCY).last()


def compute_returns(data: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    return np.log(data / data.shift(1)).dropna()


def load_market_data(
    start: str = DEFAULT_START_DATE,
    end: str | None = DEFAULT_END_DATE,
    auto_adjust: bool = True,
) -> dict[str, pd.Series | pd.DataFrame]:
    daily_sp500 = download_close_prices(BENCHMARK_US, start=start, end=end, auto_adjust=auto_adjust)
    daily_us = download_close_prices(TICKERS_US, start=start, end=end, auto_adjust=auto_adjust)

    daily_stoxx600 = download_close_prices(BENCHMARK_EU, start=start, end=end, auto_adjust=auto_adjust)
    daily_eu = download_close_prices(TICKERS_EU, start=start, end=end, auto_adjust=auto_adjust)

    weekly_us = resample_weekly_last(daily_us)
    weekly_eu = resample_weekly_last(daily_eu)
    weekly_sp500 = resample_weekly_last(daily_sp500)
    weekly_stoxx600 = resample_weekly_last(daily_stoxx600)

    weekly_returns_us = compute_returns(weekly_us)
    weekly_returns_eu = compute_returns(weekly_eu)
    weekly_returns_all = pd.concat([weekly_returns_us, weekly_returns_eu], axis=1)
    weekly_returns_benchmarks = pd.concat(
        [
            compute_returns(weekly_sp500).rename(BENCHMARK_US),
            compute_returns(weekly_stoxx600).rename(BENCHMARK_EU),
        ],
        axis=1,
    )

    daily_returns_us = compute_returns(daily_us)
    daily_returns_eu = compute_returns(daily_eu)
    daily_returns_all = pd.concat([daily_returns_us, daily_returns_eu], axis=1)
    daily_returns_benchmarks = pd.concat(
        [
            compute_returns(daily_sp500).rename(BENCHMARK_US),
            compute_returns(daily_stoxx600).rename(BENCHMARK_EU),
        ],
        axis=1,
    )

    return {
        "daily_sp500": daily_sp500,
        "daily_us": daily_us,
        "daily_stoxx600": daily_stoxx600,
        "daily_eu": daily_eu,
        "daily_returns_us": daily_returns_us,
        "daily_returns_eu": daily_returns_eu,
        "daily_returns_all": daily_returns_all,
        "daily_returns_benchmarks": daily_returns_benchmarks,
        "weekly_sp500": weekly_sp500,
        "weekly_us": weekly_us,
        "weekly_stoxx600": weekly_stoxx600,
        "weekly_eu": weekly_eu,
        "weekly_returns_us": weekly_returns_us,
        "weekly_returns_eu": weekly_returns_eu,
        "weekly_returns_all": weekly_returns_all,
        "weekly_returns_benchmarks": weekly_returns_benchmarks,
    }
