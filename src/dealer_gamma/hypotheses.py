"""Test the three preregistered hypotheses and the sensitivity of H1 to the size of the dealers' book

The metric of a run is the annualized realized volatility of the public price over the post-burn-in returns
H1 and H2 use the same 40 seeds, so every dealer fraction is compared on the same news, noise and crowd paths
H3 uses two disjoint sets of 40 seeds
The Holm correction at 5% covers the three primary p-values only, Shapiro-Wilk, Wilcoxon and the sensitivity grid are diagnostics
Needs the ``analysis`` dependency group (SciPy)

The hypothesis tests use the preregistered seeds (7000-7239). The lagged-hedge pilot used seeds 3000-3039,
4000-4039 and 5000-5039. ``--compare-timing`` uses the pilot's paired seeds to measure how much the hedge lag
changes the short-minus-long volatility spread at each book size, with the same parameters for both timings.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import random
from statistics import fmean, median

from scipy import stats

from . import PROJECT_ROOT
from .facts import stylized_facts
from .market_model import BURN_IN, PARAMETERS_PATH, baseline_config, load_parameters, simulate


ALPHA = 0.05
PAIRED_SEEDS = tuple(range(7000, 7040))
SHORT_SEEDS = tuple(range(7100, 7140))
LONG_SEEDS = tuple(range(7200, 7240))
PILOT_SEEDS = tuple(range(3000, 3040))
TIMINGS = ("same_session", "previous_close")
LONG_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
UNITS_PER_DEALER = (0.5, 1.0, 2.0, 3.0, 4.0)
DEALER_COUNT = 40
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 7


def _run(job):
    """Simulate one configuration and return its volatility and excess kurtosis, runs in a worker process"""
    parameters, seed, long_fraction, units, timing = job
    config = replace(baseline_config(long_fraction, total_units=units * DEALER_COUNT), hedge_timing=timing)
    history = list(simulate(parameters, seed=seed, config=config))
    returns = [record.log_return for record in history if record.step > BURN_IN]
    facts = stylized_facts(returns)
    certified = [record.clearing_certified for record in history if record.clearing_certified is not None]
    return job[1:], {"volatility": facts["annualized_volatility"], "excess_kurtosis": facts["excess_kurtosis"],
                     "uncertified_share": 1 - fmean(certified) if certified else None}


def _simulate_jobs(parameters, jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(_run, [(parameters, *job) for job in sorted(jobs)], chunksize=4))


def run_grid(parameters, workers, timing="same_session"):
    jobs = {(seed, fraction, 1.0) for seed in PAIRED_SEEDS for fraction in LONG_FRACTIONS}
    jobs |= {(seed, fraction, units) for seed in PAIRED_SEEDS for fraction in (0.0, 1.0) for units in UNITS_PER_DEALER}
    jobs |= {(seed, 0.0, 1.0) for seed in SHORT_SEEDS} | {(seed, 1.0, 1.0) for seed in LONG_SEEDS}
    results = _simulate_jobs(parameters, {(*job, timing) for job in jobs}, workers)
    return {key[:3]: value for key, value in results.items()}


def compare_timing(parameters, workers, seeds=PILOT_SEEDS):
    """The short-minus-long volatility spread per seed under each hedge timing, and their paired difference

    Same seeds, parameters, book sizes and contract schedules for both timings, only the hedge timing differs
    The estimate is the mean over seeds of (spread with same-session hedging - spread with the lag)
    """
    jobs = {(seed, fraction, units, timing) for seed in seeds for fraction in (0.0, 1.0)
            for units in UNITS_PER_DEALER for timing in TIMINGS}
    results = _simulate_jobs(parameters, jobs, workers)
    levels = {}
    for units in UNITS_PER_DEALER:
        spreads = {timing: [results[(seed, 0.0, units, timing)]["volatility"]
                            - results[(seed, 1.0, units, timing)]["volatility"] for seed in seeds]
                   for timing in TIMINGS}
        differences = [a - b for a, b in zip(spreads["same_session"], spreads["previous_close"])]
        low, high = stats.ttest_1samp(differences, 0.0).confidence_interval(0.95)
        uncertified = [results[(seed, 0.0, units, "same_session")]["uncertified_share"] for seed in seeds]
        levels[str(units)] = {
            "spread_same_session": {"mean": fmean(spreads["same_session"]),
                                    "ci95": list(stats.ttest_1samp(spreads["same_session"], 0.0)
                                                 .confidence_interval(0.95))},
            "spread_previous_close": {"mean": fmean(spreads["previous_close"]),
                                      "ci95": list(stats.ttest_1samp(spreads["previous_close"], 0.0)
                                                   .confidence_interval(0.95))},
            "difference_of_spreads": {"mean": fmean(differences), "ci95": [low, high], "n_seeds": len(seeds)},
            "short_book_sessions_without_uniqueness_certificate": fmean(uncertified),
            "mean_volatility": {f"{side}_{timing}": fmean(results[(seed, fraction, units, timing)]["volatility"]
                                                          for seed in seeds)
                                for side, fraction in (("short", 0.0), ("long", 1.0)) for timing in TIMINGS},
        }
    return {"statement": "Short-minus-long annualized volatility per seed under same-session and "
                         "previous-close hedging; the estimate is the paired mean of their difference.",
            "seeds": [seeds[0], seeds[-1]], "units_per_dealer_levels": levels,
            "aggregation": "mean over seeds of per-seed differences; t-based 95% CI"}


def paired_effect(short, long):
    """One-sided paired t-test of short > long, the mean difference with its 95% CI, and Cohen's d_z"""
    differences = [a - b for a, b in zip(short, long)]
    test = stats.ttest_rel(short, long, alternative="greater")
    low, high = stats.ttest_1samp(differences, 0.0).confidence_interval(0.95)
    spread = stats.tstd(differences)
    return {
        "mean_difference": fmean(differences), "ci95": [low, high], "cohens_dz": fmean(differences) / spread,
        "t": test.statistic, "p_value": test.pvalue, "n_pairs": len(differences),
        "relative_difference": fmean(differences) / fmean(long),
    }


def h1(results):
    short = [results[(seed, 0.0, 1.0)]["volatility"] for seed in PAIRED_SEEDS]
    long = [results[(seed, 1.0, 1.0)]["volatility"] for seed in PAIRED_SEEDS]
    differences = [a - b for a, b in zip(short, long)]
    shapiro = stats.shapiro(differences)
    wilcoxon = stats.wilcoxon(short, long, alternative="greater")
    return {
        "statement": "Volatility is higher when all dealers are short gamma than when all are long gamma.",
        "test": "one-sided paired t-test", **paired_effect(short, long),
        "shapiro_wilk": {"statistic": shapiro.statistic, "p_value": shapiro.pvalue},
        "wilcoxon_robustness": {"statistic": wilcoxon.statistic, "p_value": wilcoxon.pvalue},
        "mean_volatility": {"short": fmean(short), "long": fmean(long)},
    }


def h2(results):
    correlations = []
    for seed in PAIRED_SEEDS:
        volatility = [results[(seed, fraction, 1.0)]["volatility"] for fraction in LONG_FRACTIONS]
        correlations.append(stats.spearmanr(LONG_FRACTIONS, volatility).statistic)
    negative = sum(rho < 0 for rho in correlations)
    test = stats.binomtest(negative, len(correlations), 0.5, alternative="greater")
    # A two-sided Clopper-Pearson interval for the effect size, the test itself stays one-sided
    interval = stats.binomtest(negative, len(correlations), 0.5).proportion_ci(confidence_level=0.95, method="exact")
    return {
        "statement": "Volatility falls as the share of long-gamma dealers rises.",
        "test": "exact one-sided binomial test on the sign of the per-seed Spearman correlation",
        "negative_correlations": negative, "seeds": len(correlations), "p_value": test.pvalue,
        "share_negative": negative / len(correlations), "share_negative_ci95": [interval.low, interval.high],
        "median_spearman": median(correlations),
        "mean_volatility_by_long_fraction": {
            str(fraction): fmean(results[(seed, fraction, 1.0)]["volatility"] for seed in PAIRED_SEEDS)
            for fraction in LONG_FRACTIONS},
    }


def hodges_lehmann(first, second):
    return median(a - b for a in first for b in second)


def h3(results):
    short = [results[(seed, 0.0, 1.0)]["excess_kurtosis"] for seed in SHORT_SEEDS]
    long = [results[(seed, 1.0, 1.0)]["excess_kurtosis"] for seed in LONG_SEEDS]
    test = stats.mannwhitneyu(short, long, alternative="greater")
    rng = random.Random(BOOTSTRAP_SEED)
    draws = sorted(hodges_lehmann(rng.choices(short, k=len(short)), rng.choices(long, k=len(long)))
                   for _ in range(BOOTSTRAP_DRAWS))
    return {
        "statement": "Excess kurtosis is higher when all dealers are short gamma than when all are long gamma.",
        "test": "one-sided Mann-Whitney U on two disjoint sets of 40 seeds",
        "u": test.statistic, "p_value": test.pvalue, "hodges_lehmann": hodges_lehmann(short, long),
        "hodges_lehmann_bootstrap_ci95": [draws[int(0.025 * BOOTSTRAP_DRAWS)], draws[int(0.975 * BOOTSTRAP_DRAWS) - 1]],
        "probability_of_superiority": test.statistic / (len(short) * len(long)),
        "median_excess_kurtosis": {"short": median(short), "long": median(long)},
    }


def holm(p_values, alpha=ALPHA):
    """Holm's step-down adjusted p-values and decisions"""
    order = sorted(p_values, key=p_values.get)
    adjusted, running = {}, 0.0
    for rank, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p_values[name]))
        adjusted[name] = running
    return {name: {"p_value": p_values[name], "holm_p_value": adjusted[name], "rejected": adjusted[name] <= alpha}
            for name in p_values}


def sensitivity(results):
    rows = {}
    for units in UNITS_PER_DEALER:
        short = [results[(seed, 0.0, units)]["volatility"] for seed in PAIRED_SEEDS]
        long = [results[(seed, 1.0, units)]["volatility"] for seed in PAIRED_SEEDS]
        rows[str(units)] = paired_effect(short, long)
    return {"statement": "The H1 effect at each option size per dealer, on the same 40 seed pairs.", "levels": rows}


def run_hypotheses(parameters_path, workers=None):
    parameters = load_parameters(parameters_path)
    results = run_grid(parameters, workers or os.cpu_count())
    primary = {"H1": h1(results), "H2": h2(results), "H3": h3(results)}
    correction = holm({name: item["p_value"] for name, item in primary.items()})
    for name, item in primary.items():
        item.update(correction[name])
    return {"parameters": asdict(parameters), "alpha": ALPHA, "burn_in_steps": BURN_IN, "hypotheses": primary,
            "sensitivity": sensitivity(results),
            "seeds": {"paired": [PAIRED_SEEDS[0], PAIRED_SEEDS[-1]], "short": [SHORT_SEEDS[0], SHORT_SEEDS[-1]],
                      "long": [LONG_SEEDS[0], LONG_SEEDS[-1]]}}


def _plain(value):
    """Turn a NumPy scalar from SciPy into a plain Python number for JSON"""
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot write {type(value).__name__} as JSON.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--parameters", type=Path, default=PARAMETERS_PATH)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "local" / "model" / "hypotheses.json")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--compare-timing", action="store_true",
                        help="Measure the effect of the hedge lag on the pilot seeds instead of testing H1-H3.")
    args = parser.parse_args(argv)
    if args.compare_timing:
        output = args.output.with_name("hedge_timing.json") if args.output.name == "hypotheses.json" else args.output
        result = compare_timing(load_parameters(args.parameters), args.workers or os.cpu_count())
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False, default=_plain) + "\n", encoding="utf-8")
        for units, row in result["units_per_dealer_levels"].items():
            same, late, gap = (row["spread_same_session"], row["spread_previous_close"], row["difference_of_spreads"])
            print(f"units {units}: spread same {same['mean']:+.4f}, lagged {late['mean']:+.4f}, "
                  f"difference {gap['mean']:+.4f} [{gap['ci95'][0]:+.4f}, {gap['ci95'][1]:+.4f}]")
        print(f"Wrote {output}")
        return
    try:
        result = run_hypotheses(args.parameters, args.workers)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False, default=_plain) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Hypothesis tests failed. {exc}\n")
    for name, item in result["hypotheses"].items():
        verdict = "reject H0" if item["rejected"] else "keep H0"
        print(f"{name}: p = {item['p_value']:.4g}, Holm p = {item['holm_p_value']:.4g} -> {verdict}")
    for units, row in result["sensitivity"]["levels"].items():
        low, high = row["ci95"]
        print(f"units {units}: short - long volatility {row['mean_difference']:+.4f} [{low:+.4f}, {high:+.4f}], "
              f"p = {row['p_value']:.3g}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
