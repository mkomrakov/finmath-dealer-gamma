"""Fit and validate the market model against separate SPY samples

The fit estimates only the parameters that the market configuration uses, an agent declares the parameters it
reads in ``uses_parameters``: noise traders use the noise flow standard deviation and Kirman traders the crowd position
The other searchable parameters stay at the first value of their grid and are reported as fixed,
a configuration that uses none of them cannot be fitted

Calibration (2018-2022) matches two moments, annualized volatility and the lag-1 correlation of absolute returns
Validation (2023-2024) runs fresh seeds, compares series of the same length as the held-out sample, and reports
where each SPY statistic falls among the simulated ones and among Gaussian samples of the same length, mean and variance
"""
from decimal import Decimal
from fractions import Fraction
import argparse
from contextlib import closing
from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path
import sqlite3
import random
from statistics import mean, median, quantiles, stdev
from typing import TypedDict

from . import PROJECT_ROOT
from .db import calibration as queries
from .facts import stylized_facts
from .market_model import (
    ANALYSIS_STEPS, BURN_IN, PARAMETERS_PATH, TOTAL_STEPS, Parameters, baseline_config, load_parameters, simulate,
)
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


def read_history(path, period):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        summary = queries.get_period_summary(db, period=period)
        if summary is None:
            raise ValueError(f"The database has no {period} period.")
        returns = queries.list_period_returns(db, period=period)()
        sources = {row.series: row.input_sha256 for row in queries.list_source_hashes(db)}
    if len(returns) != summary.return_observations:
        raise ValueError("Build the daily SQLite database before estimating the model.")
    period_range = {"start": summary.start_date, "end": summary.end_date, "returns": summary.return_observations}
    return returns, period_range, summary.mean_treasury_3m_annual_rate, sources


def return_statistics(returns):
    """The stylized facts and the annualized volatility"""
    return stylized_facts(returns)


def simulated_returns(parameters, seed, *, config=None):
    return [day.log_return for day in simulate(parameters, seed=seed, config=config) if day.step > BURN_IN]


def simulated_statistics(parameters, seed, *, config=None, length=None):
    """Return the statistics of the analysis returns of one run, or of their first ``length`` returns"""
    try:
        return return_statistics(simulated_returns(parameters, seed, config=config)[:length])
    except ValueError as exc:
        raise ValueError(f"Seed {seed}: {exc}") from exc


def fitted_parameter_names(config):
    """Return the searchable parameters that the configuration uses, in grid order"""
    used = set()
    for group in config.groups:
        for agent in group.agents:
            used |= agent.uses_parameters
    return tuple(name for name in SEARCH_GRIDS if name in used)


def neighbors(grid, value):
    index = grid.index(value)
    adjacent = grid[max(0, index - 1):index + 2]
    return sorted({(point + value) / 2 for point in adjacent})


class Trial(TypedDict):
    loss: float
    mean_simulated_statistics: dict[str, float]
    seed_standard_deviation: dict[str, float]


def fit_sample(returns, rate, *, config=None):
    """Search the grids of the used parameters, then the midpoints next to the best coarse candidate

    Trials are keyed by tuples of the fitted parameter values, in ``fitted_parameter_names`` order
    """
    config = baseline_config() if config is None else config
    names = fitted_parameter_names(config)
    if not names:
        raise ValueError("This configuration has no parameters to fit: no agent declares a searchable parameter. "
                         "Simulate it with fixed parameters instead.")
    target = return_statistics(returns)
    base = Parameters(
        fundamental_news_std_daily=VALUE_NOISE,
        noise_flow_std=SEARCH_GRIDS["noise_flow_std"][0],
        crowd_position=SEARCH_GRIDS["crowd_position"][0],
        fundamental_drift_daily=mean(returns),
        risk_free_rate_annual=rate,
        initial_volatility_annual=target["annualized_volatility"],
    )
    grids = [SEARCH_GRIDS[name] for name in names]
    trials: dict[tuple[float, ...], Trial] = {}

    def evaluate(candidate):
        values = dict(zip(names, candidate))
        parameters = replace(base, **values)
        try:
            moments = [simulated_statistics(parameters, seed, config=config) for seed in FIT_SEEDS]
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


def fit(path, *, config=None):
    config = baseline_config() if config is None else config
    returns, period, rate, sources = read_history(path, "calibration")
    fitted, target, trials, _ = fit_sample(returns, rate, config=config)
    names = fitted_parameter_names(config)
    best = tuple(getattr(fitted, name) for name in names)
    return {
        "parameters": asdict(fitted),
        "fitted_parameters": list(names),
        "fixed_parameters": {name: getattr(fitted, name) for name in SEARCH_GRIDS if name not in names},
        "literature_parameters": {
            "fundamental_news_std_daily": "sigma_eta = 0.0059, the daily news std of the Kirman reference"},
        "data_parameters": ["fundamental_drift_daily", "risk_free_rate_annual", "initial_volatility_annual"],
        "search_grids": {name: list(SEARCH_GRIDS[name]) for name in names},
        "best_on_grid_edge": {name: value in (SEARCH_GRIDS[name][0], SEARCH_GRIDS[name][-1])
                              for name, value in zip(names, best)},
        "calibration_period": period,
        "source_input_sha256": sources,
        "calibration_seeds": FIT_SEEDS,
        "burn_in_steps": BURN_IN,
        "analysis_steps": ANALYSIS_STEPS,
        "candidates_evaluated": len(trials),
        "historical_statistics": target,
        **trials[best],
    }


class MetricDiagnostics(TypedDict):
    historical: float
    simulation_median: float
    simulation_95_percent_interval: list[float]
    historical_in_interval: bool
    gaussian_median: float
    gaussian_95_percent_interval: list[Decimal | Fraction | float]
    historical_in_gaussian_interval: bool

def validate(path, parameters, *, config=None):
    returns, period, _, sources = read_history(path, "validation")
    historical = return_statistics(returns)
    length = len(returns)
    if length > ANALYSIS_STEPS:
        raise ValueError("The validation sample exceeds the simulation analysis window.")
    replications = [simulated_statistics(parameters, seed, config=config, length=length)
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
    tails = diagnostics["kurtosis"]
    return {
        "parameters": asdict(parameters),
        "validation_period": period,
        "source_input_sha256": sources,
        "validation_seeds": VALIDATION_SEEDS,
        "total_steps_per_run": TOTAL_STEPS,
        "burn_in_steps": BURN_IN,
        "comparison_steps_per_run": length,
        "diagnostics": diagnostics,
        "gaussian_seeds": GAUSSIAN_SEEDS,
        "heavy_tails_descriptive": {"historical_kurtosis_above_3": tails["historical"] > 3,
                                    "simulation_median_above_3": tails["simulation_median"] > 3},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=PROJECT_ROOT / "data" / "local" / "calibration.sqlite3")
    commands = parser.add_subparsers(dest="command", required=True)
    fit_parser = commands.add_parser("fit", help="Estimate the parameters from 2018-2022.")
    fit_parser.add_argument("--output", type=Path, default=PARAMETERS_PATH)
    validation_parser = commands.add_parser("validate", help="Check the fitted model on 2023-2024.")
    validation_parser.add_argument("--parameters", type=Path, default=PARAMETERS_PATH)
    validation_parser.add_argument("--output", type=Path,
                                   default=PROJECT_ROOT / "data" / "local" / "model" / "validation.json")
    args = parser.parse_args(argv)
    try:
        if args.command == "fit":
            result = fit(args.database)
        else:
            result = validate(args.database, load_parameters(args.parameters))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (KeyError, OSError, OverflowError, TypeError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"Model {args.command} failed. {exc}\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
