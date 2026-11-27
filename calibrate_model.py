"""Fit and validate the market model against separate SPY samples"""

import argparse
from contextlib import closing
from dataclasses import asdict, replace
from itertools import product
import json
import math
from pathlib import Path
import sqlite3
from statistics import correlation, mean, median, quantiles, stdev

from db import calibration as queries

from market_model import ANALYSIS_STEPS, BURN_IN, ROOT, TOTAL_STEPS, TRADING_DAYS
from market_model import Parameters, load_parameters, simulate


NEWS_GRID = (0.004, 0.007, 0.010, 0.013, 0.016, 0.019, 0.022, 0.025)
TREND_GRID = (0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00)
FIT_SEEDS = tuple(range(1100, 1106))
VALIDATION_SEEDS = tuple(range(2100, 2130))


def read_history(path, period):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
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
    average = mean(returns)
    daily_volatility = stdev(returns, average)
    absolute = [abs(value) for value in returns]
    centered = [value - average for value in returns]
    variance = sum(value**2 for value in centered) / len(centered)
    return {
        "annualized_volatility": daily_volatility * math.sqrt(TRADING_DAYS),
        "abs_return_lag1_correlation": correlation(absolute[:-1], absolute[1:]),
        "excess_kurtosis": sum(value**4 for value in centered) / len(centered) / variance**2 - 3.0,
    }


def simulated_returns(parameters, seed):
    return [day.log_return for day in simulate(parameters, seed=seed) if day.step > BURN_IN]


def neighbors(grid, value):
    index = grid.index(value)
    adjacent = grid[max(0, index - 1):index + 2]
    return sorted({(point + value) / 2 for point in adjacent})


def fit(path):
    returns, period, rate, sources = read_history(path, "calibration")
    target = return_statistics(returns)
    base = Parameters(NEWS_GRID[0], TREND_GRID[0], mean(returns), rate, target["annualized_volatility"])
    trials = {}

    def evaluate(news_std, trend_limit):
        parameters = replace(base, fundamental_news_std_daily=news_std, trend_order_limit=trend_limit)
        moments = [return_statistics(simulated_returns(parameters, seed)) for seed in FIT_SEEDS]
        averages = {metric: mean(row[metric] for row in moments) for metric in target}
        volatility_error = averages["annualized_volatility"] / target["annualized_volatility"] - 1
        correlation_error = averages["abs_return_lag1_correlation"] - target["abs_return_lag1_correlation"]
        loss = volatility_error**2 + correlation_error**2
        trials[news_std, trend_limit] = {"loss": loss, "mean_simulated_statistics": averages}

    for candidate in product(NEWS_GRID, TREND_GRID):
        evaluate(*candidate)
    coarse_news, coarse_trend = min(trials, key=lambda candidate: trials[candidate]["loss"])
    for candidate in product(neighbors(NEWS_GRID, coarse_news), neighbors(TREND_GRID, coarse_trend)):
        if candidate not in trials:
            evaluate(*candidate)
    best_news, best_trend = min(trials, key=lambda candidate: trials[candidate]["loss"])
    fitted = replace(base, fundamental_news_std_daily=best_news, trend_order_limit=best_trend)
    return {
        "parameters": asdict(fitted),
        "calibration_period": period,
        "source_input_sha256": sources,
        "calibration_seeds": FIT_SEEDS,
        "burn_in_steps": BURN_IN,
        "analysis_steps": ANALYSIS_STEPS,
        "candidates_evaluated": len(trials),
        "historical_statistics": target,
        **trials[best_news, best_trend],
    }


def validate(path, parameters):
    returns, period, _, sources = read_history(path, "validation")
    historical = return_statistics(returns)
    length = len(returns)
    if length > ANALYSIS_STEPS:
        raise ValueError("The validation sample exceeds the simulation analysis window.")
    replications = [return_statistics(simulated_returns(parameters, seed)[:length]) for seed in VALIDATION_SEEDS]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=ROOT / "data" / "local" / "calibration.sqlite3")
    commands = parser.add_subparsers(dest="command", required=True)
    fit_parser = commands.add_parser("fit", help="Estimate the parameters from 2018–2022.")
    fit_parser.add_argument("--output", type=Path, default=ROOT / "calibrated_parameters.json")
    validation_parser = commands.add_parser("validate", help="Check the fitted model on 2023–2024.")
    validation_parser.add_argument("--parameters", type=Path, default=ROOT / "calibrated_parameters.json")
    validation_parser.add_argument("--output", type=Path, default=ROOT / "data" / "local" / "model" / "validation.json")
    args = parser.parse_args()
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
