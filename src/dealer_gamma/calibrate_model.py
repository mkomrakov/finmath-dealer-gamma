"""Fit and validate the market model against separate SPY samples

The fit estimates the noise flow standard deviation of the noise traders and the crowd position of the Kirman traders
Calibration (2018-2022) matches two moments, annualized volatility and the lag-1 correlation of absolute returns
Validation (2023-2024) runs fresh seeds, compares series of the same length as the held-out sample, and reports
where each SPY statistic falls among the simulated ones and among Gaussian samples of the same length, mean and variance
"""
from decimal import Decimal
from fractions import Fraction
from contextlib import closing
from dataclasses import replace
from collections.abc import Sequence
from itertools import product
from pathlib import Path
import sqlite3
import random
from statistics import mean, median, quantiles, stdev
from typing import Any, TypedDict

from .db import calibration as queries
from .facts import stylized_facts
from .market_model import ANALYSIS_STEPS, BURN_IN, INITIAL_GAP, Parameters, simulate
from .reference_models import VALUE_NOISE


NOISE_FLOW_GRID = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0, 15.0)
CROWD_POSITION_GRID = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
SEARCH_GRIDS = {
    "noise_flow_std": NOISE_FLOW_GRID,
    "crowd_position": CROWD_POSITION_GRID,
}
TARGET_MOMENTS = ("annualized_volatility", "abs_return_lag1_correlation")
FIT_SEEDS = tuple(range(1100, 1106))
VALIDATION_SEEDS = tuple(range(2100, 2140))
GAUSSIAN_SEEDS = tuple(range(9100, 9140))


def read_history(path: str | Path, period: str) -> tuple[list[float], dict[str, Any], float, dict[str, str]]:
    """Return the period's log returns, its date range, its mean 3-month rate and the input file hashes"""
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        summary = queries.get_period_summary(db, period=period)
        if summary is None:
            raise ValueError(f"The database has no {period} period.")
        # The query skips missing returns; the filter only tells the type checker so.
        returns = [value for value in queries.list_period_returns(db, period=period)() if value is not None]
        sources = {row.series: row.input_sha256 for row in queries.list_source_hashes(db)}
    if len(returns) != summary.return_observations:
        raise ValueError("Build the daily SQLite database before estimating the model.")
    period_range = {"start": summary.start_date, "end": summary.end_date, "returns": summary.return_observations}
    return returns, period_range, summary.mean_treasury_3m_annual_rate, sources


def return_statistics(returns: Sequence[float]) -> dict[str, float]:
    """The stylized facts and the annualized volatility"""
    return stylized_facts(returns)


def simulated_returns(parameters: Parameters, seed: int) -> list[float]:
    return [day.log_return for day in simulate(parameters, seed=seed) if day.step > BURN_IN]


def simulated_statistics(parameters: Parameters, seed: int, *, length: int | None = None) -> dict[str, float]:
    """Return the statistics of the analysis returns of one baseline run, or of their first ``length`` returns"""
    try:
        return return_statistics(simulated_returns(parameters, seed)[:length])
    except ValueError as exc:
        raise ValueError(f"Seed {seed}: {exc}") from exc


def neighbors(grid: Sequence[float], value: float) -> list[float]:
    index = grid.index(value)
    adjacent = grid[max(0, index - 1):index + 2]
    return sorted({(point + value) / 2 for point in adjacent})


class Trial(TypedDict):
    loss: float
    mean_simulated_statistics: dict[str, float]
    seed_standard_deviation: dict[str, float]


def fit_sample(
    returns: Sequence[float], rate: float,
) -> tuple[Parameters, dict[str, float], dict[tuple[float, ...], Trial], tuple[float, ...]]:
    """Search the grids, then the midpoints next to the best coarse candidate

    Trials are keyed by (noise_flow_std, crowd_position)
    """
    names = tuple(SEARCH_GRIDS)
    target = return_statistics(returns)
    base = Parameters(
        fundamental_news_std_daily=VALUE_NOISE,
        noise_flow_std=SEARCH_GRIDS["noise_flow_std"][0],
        crowd_position=SEARCH_GRIDS["crowd_position"][0],
        fundamental_drift_daily=mean(returns),
        risk_free_rate_annual=rate,
        initial_volatility_annual=target["annualized_volatility"],
        initial_gap=INITIAL_GAP,
    )
    grids = [SEARCH_GRIDS[name] for name in names]
    trials: dict[tuple[float, ...], Trial] = {}

    def evaluate(candidate: tuple[float, ...]) -> None:
        values = dict(zip(names, candidate))
        parameters = replace(base, **values)
        try:
            moments = [simulated_statistics(parameters, seed) for seed in FIT_SEEDS]
        except ValueError as exc:
            raise ValueError(f"Candidate {values}: {exc}") from exc
        averages = {metric: mean(row[metric] for row in moments) for metric in target}
        dispersion = {metric: stdev(row[metric] for row in moments) if len(moments) > 1 else 0.0
                      for metric in TARGET_MOMENTS}
        volatility_error = float(averages["annualized_volatility"] / target["annualized_volatility"] - 1)
        correlation_error = float(averages["abs_return_lag1_correlation"] - target["abs_return_lag1_correlation"])
        loss = volatility_error**2 + correlation_error**2
        trials[candidate] = {"loss": loss, "mean_simulated_statistics": averages,
                             "seed_standard_deviation": dispersion}

    for candidate in product(*grids):
        evaluate(candidate)
    coarse = min(trials, key=lambda candidate: trials[candidate]["loss"])
    for candidate in product(*(neighbors(grid, value) for grid, value in zip(grids, coarse))):
        if candidate not in trials:
            evaluate(candidate)
    best = min(trials, key=lambda candidate: trials[candidate]["loss"])
    fitted = replace(base, **dict(zip(names, best)))
    return fitted, target, trials, coarse


class MetricDiagnostics(TypedDict):
    historical: float
    simulation_median: float
    simulation_95_percent_interval: list[float]
    historical_in_interval: bool
    gaussian_median: float
    gaussian_95_percent_interval: list[Decimal | Fraction | float]
    historical_in_gaussian_interval: bool

def validation_diagnostics(returns: Sequence[float], parameters: Parameters) -> dict[str, MetricDiagnostics]:
    """Where each statistic of the held-out returns falls among model runs and Gaussian samples of the same length

    Each model run is cut to ``len(returns)`` post-burn-in returns. The Gaussian samples share the mean and
    standard deviation of ``returns``
    """
    historical = return_statistics(returns)
    length = len(returns)
    if length > ANALYSIS_STEPS:
        raise ValueError("The validation sample exceeds the simulation analysis window.")
    replications = [simulated_statistics(parameters, seed, length=length)
                    for seed in VALIDATION_SEEDS]
    average, deviation = mean(returns), stdev(returns)
    gaussian = [return_statistics([rng.gauss(average, deviation) for _ in range(length)])
                for rng in (random.Random(seed) for seed in GAUSSIAN_SEEDS)]
    diagnostics: dict[str, MetricDiagnostics] = {}
    for metric, actual in historical.items():
        simulated = [row[metric] for row in replications]
        benchmark = [row[metric] for row in gaussian]
        cuts = quantiles(simulated, n=40, method="inclusive")
        benchmark_cuts = quantiles(benchmark, n=40, method="inclusive")
        diagnostics[metric] = {
            "historical": actual,
            "simulation_median": median(simulated),
            "simulation_95_percent_interval": [cuts[0], cuts[-1]],
            "historical_in_interval": cuts[0] <= actual <= cuts[-1],
            "gaussian_median": median(benchmark),
            "gaussian_95_percent_interval": [benchmark_cuts[0], benchmark_cuts[-1]],
            "historical_in_gaussian_interval": benchmark_cuts[0] <= actual <= benchmark_cuts[-1],
        }
    return diagnostics
