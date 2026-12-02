"""Fit and validate the market model against separate SPY samples

The fit estimates only the parameters that the market configuration uses. An agent declares the
parameters it reads in ``uses_parameters``: noise traders use the noise order scale. The activity
persistence matters only when some agent uses the noise order scale and the noise activity process
declares it, as ``AR1Activity`` does. The other searchable parameters stay at the first value of
their grid and are reported as fixed. A configuration that uses none of them cannot be fitted.
"""

import argparse
from contextlib import closing
from dataclasses import asdict, replace
from itertools import product
import json
import math
from pathlib import Path
import sqlite3
from statistics import StatisticsError, correlation, mean, median, quantiles, stdev

from . import PROJECT_ROOT
from .db import calibration as queries
from .market_model import ANALYSIS_STEPS, BURN_IN, TOTAL_STEPS, Parameters, baseline_config, load_parameters, simulate
from .pricing import TRADING_DAYS


NOISE_SCALE_GRID = (0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00)
ACTIVITY_PERSISTENCE_GRID = (0.0, 0.20, 0.40, 0.60, 0.75, 0.85, 0.92, 0.98)
SEARCH_GRIDS = {
    "noise_order_scale": NOISE_SCALE_GRID,
    "noise_activity_persistence": ACTIVITY_PERSISTENCE_GRID,
}
FIT_SEEDS = tuple(range(1100, 1106))
VALIDATION_SEEDS = tuple(range(2100, 2130))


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
    if len(returns) < 3:
        raise ValueError("Use at least three returns.")
    average = mean(returns)
    daily_volatility = stdev(returns, average)
    if daily_volatility == 0:
        raise ValueError("The returns are constant, so their statistics are undefined. "
                         "The configuration may produce no price variation.")
    absolute = [abs(value) for value in returns]
    centered = [value - average for value in returns]
    variance = sum(value**2 for value in centered) / len(centered)
    try:
        lag1_correlation = correlation(absolute[:-1], absolute[1:])
    except StatisticsError as exc:
        raise ValueError("The absolute returns are constant, so their lag-1 correlation is undefined.") from exc
    return {
        "annualized_volatility": daily_volatility * math.sqrt(TRADING_DAYS),
        "abs_return_lag1_correlation": lag1_correlation,
        "excess_kurtosis": sum(value**4 for value in centered) / len(centered) / variance**2 - 3.0,
    }


def simulated_returns(parameters, seed, *, config=None):
    return [day.log_return for day in simulate(parameters, seed=seed, config=config) if day.step > BURN_IN]


def simulated_statistics(parameters, seed, *, config=None, length=None):
    """Return the statistics of the analysis returns of one run, or of their first ``length`` returns."""
    try:
        return return_statistics(simulated_returns(parameters, seed, config=config)[:length])
    except ValueError as exc:
        raise ValueError(f"Seed {seed}: {exc}") from exc


def fitted_parameter_names(config):
    """Return the searchable parameters that the configuration uses, in grid order."""
    used = set()
    for group in config.groups:
        for agent in group.agents:
            used |= agent.uses_parameters
    if "noise_order_scale" in used:
        used |= getattr(config.noise_activity, "uses_parameters", frozenset())
    return tuple(name for name in SEARCH_GRIDS if name in used)


def neighbors(grid, value):
    index = grid.index(value)
    adjacent = grid[max(0, index - 1):index + 2]
    return sorted({(point + value) / 2 for point in adjacent})


def fit_sample(returns, rate, *, config=None):
    """Search the grids of the used parameters, then the midpoints next to the best coarse candidate.

    Trials are keyed by tuples of the fitted parameter values, in ``fitted_parameter_names`` order.
    """
    config = baseline_config() if config is None else config
    names = fitted_parameter_names(config)
    if not names:
        raise ValueError("This configuration has no parameters to fit: no agent uses the noise order scale. "
                         "Simulate it with fixed parameters instead.")
    target = return_statistics(returns)
    base = Parameters(
        fundamental_news_std_daily=target["annualized_volatility"] / math.sqrt(TRADING_DAYS),
        noise_order_scale=NOISE_SCALE_GRID[0],
        noise_activity_persistence=ACTIVITY_PERSISTENCE_GRID[0],
        fundamental_drift_daily=mean(returns),
        risk_free_rate_annual=rate,
        initial_volatility_annual=target["annualized_volatility"],
    )
    grids = [SEARCH_GRIDS[name] for name in names]
    trials = {}

    def evaluate(candidate):
        values = dict(zip(names, candidate))
        parameters = replace(base, **values)
        try:
            moments = [simulated_statistics(parameters, seed, config=config) for seed in FIT_SEEDS]
        except ValueError as exc:
            raise ValueError(f"Candidate {values}: {exc}") from exc
        averages = {metric: mean(row[metric] for row in moments) for metric in target}
        volatility_error = averages["annualized_volatility"] / target["annualized_volatility"] - 1
        correlation_error = averages["abs_return_lag1_correlation"] - target["abs_return_lag1_correlation"]
        loss = volatility_error**2 + correlation_error**2
        trials[candidate] = {"loss": loss, "mean_simulated_statistics": averages}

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
    return {
        "parameters": asdict(fitted),
        "fitted_parameters": list(names),
        "fixed_parameters": {name: getattr(fitted, name) for name in SEARCH_GRIDS if name not in names},
        "calibration_period": period,
        "source_input_sha256": sources,
        "calibration_seeds": FIT_SEEDS,
        "burn_in_steps": BURN_IN,
        "analysis_steps": ANALYSIS_STEPS,
        "candidates_evaluated": len(trials),
        "historical_statistics": target,
        **trials[tuple(getattr(fitted, name) for name in names)],
    }


def validate(path, parameters, *, config=None):
    returns, period, _, sources = read_history(path, "validation")
    historical = return_statistics(returns)
    length = len(returns)
    if length > ANALYSIS_STEPS:
        raise ValueError("The validation sample exceeds the simulation analysis window.")
    replications = [simulated_statistics(parameters, seed, config=config, length=length)
                    for seed in VALIDATION_SEEDS]
    diagnostics = {}
    for metric, actual in historical.items():
        simulated = [row[metric] for row in replications]
        cuts = quantiles(simulated, n=40, method="inclusive")
        diagnostics[metric] = {
            "historical": actual,
            "simulation_median": median(simulated),
            "simulation_95_percent_interval": [cuts[0], cuts[-1]],
            "historical_in_interval": cuts[0] <= actual <= cuts[-1],
        }
    tails = diagnostics["excess_kurtosis"]
    return {
        "parameters": asdict(parameters),
        "validation_period": period,
        "source_input_sha256": sources,
        "validation_seeds": VALIDATION_SEEDS,
        "total_steps_per_run": TOTAL_STEPS,
        "burn_in_steps": BURN_IN,
        "comparison_steps_per_run": length,
        "diagnostics": diagnostics,
        "positive_excess_kurtosis_match": (tails["historical"] > 0
                                           and tails["simulation_median"] > 0
                                           and tails["historical_in_interval"]),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=PROJECT_ROOT / "data" / "local" / "calibration.sqlite3")
    commands = parser.add_subparsers(dest="command", required=True)
    fit_parser = commands.add_parser("fit", help="Estimate the parameters from 2018–2022.")
    fit_parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "calibrated_parameters.json")
    validation_parser = commands.add_parser("validate", help="Check the fitted model on 2023–2024.")
    validation_parser.add_argument("--parameters", type=Path, default=PROJECT_ROOT / "calibrated_parameters.json")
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
