"""Test the hypotheses H1-H3 and the sensitivity of H1 to the size of the dealers' book

The metric of a run is the annualized realized volatility over the post-burn-in returns
H1 and H2 use the same 40 seeds, so every dealer book is compared on the same news, noise and crowd paths
H3 uses two disjoint sets of 40 seeds
The Holm correction at 5% covers the three primary p-values, Shapiro-Wilk, Wilcoxon and the sensitivity grid are diagnostics
"""

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
import math
import random
from statistics import fmean, median
from typing import Any

from scipy import stats

from .facts import stylized_facts
from .market_model import BURN_IN, Parameters, simulate


ALPHA = 0.05
PAIRED_SEEDS = tuple(range(7000, 7040))
SHORT_SEEDS = tuple(range(7100, 7140))
LONG_SEEDS = tuple(range(7200, 7240))
LONG_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
UNITS_PER_DEALER = (0.5, 1.0, 2.0, 3.0, 4.0)
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 7

# Volatility and excess kurtosis of one run, keyed by (seed, long fraction, units per dealer)
Results = dict[tuple[int, float, float], dict[str, float]]


def _run(job: tuple[Parameters, int, float, float]) -> tuple[tuple[int, float, float], dict[str, float]]:
    """Simulate one configuration and return its volatility and excess kurtosis, runs in a worker process"""
    parameters, seed, long_fraction, units = job
    history = simulate(parameters, seed=seed, long_fraction=long_fraction, units_per_dealer=units)
    facts = stylized_facts([record.log_return for record in history if record.step > BURN_IN])
    return (seed, long_fraction, units), {"volatility": facts["annualized_volatility"], "excess_kurtosis": facts["excess_kurtosis"]}


def run_grid(parameters: Parameters, workers: int | None = None) -> Results:
    jobs = {(seed, fraction, 1.0) for seed in PAIRED_SEEDS for fraction in LONG_FRACTIONS}
    jobs |= {(seed, fraction, units) for seed in PAIRED_SEEDS for fraction in (0.0, 1.0) for units in UNITS_PER_DEALER}
    jobs |= {(seed, 0.0, 1.0) for seed in SHORT_SEEDS} | {(seed, 1.0, 1.0) for seed in LONG_SEEDS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(_run, [(parameters, *job) for job in sorted(jobs)], chunksize=4))


def paired_effect(short: Sequence[float], long: Sequence[float]) -> dict[str, Any]:
    """One-sided paired t-test of short > long, the mean difference with its two-sided 95% t interval, and d_z"""
    differences = [a - b for a, b in zip(short, long)]
    test = stats.ttest_rel(short, long, alternative="greater")
    low, high = stats.ttest_1samp(differences, 0.0).confidence_interval(0.95)
    return {
        "mean_difference": fmean(differences), "ci95": [low, high],
        "cohens_dz": fmean(differences) / stats.tstd(differences),
        "t": test.statistic, "p_value": test.pvalue, "n_pairs": len(differences),
    }


def h1(results: Results) -> dict[str, Any]:
    short = [results[(seed, 0.0, 1.0)]["volatility"] for seed in PAIRED_SEEDS]
    long = [results[(seed, 1.0, 1.0)]["volatility"] for seed in PAIRED_SEEDS]
    differences = [a - b for a, b in zip(short, long)]
    shapiro = stats.shapiro(differences)
    wilcoxon = stats.wilcoxon(short, long, alternative="greater")
    return {
        "statement": "Volatility is higher when all dealers are short gamma than when all are long gamma.",
        "test": "one-sided paired t-test", **paired_effect(short, long),
        "shapiro_wilk": {"statistic": shapiro.statistic, "p_value": shapiro.pvalue},
        "wilcoxon": {"statistic": wilcoxon.statistic, "p_value": wilcoxon.pvalue},
        "mean_volatility": {"short": fmean(short), "long": fmean(long)},
    }


def spearman(fractions: Sequence[float], volatility: Sequence[float]) -> float:
    """Spearman rho with average ranks for ties, 0 for a constant volatility profile where rho is undefined"""
    if len(set(volatility)) == 1:
        return 0.0
    return float(stats.spearmanr(fractions, volatility).statistic)


def h2(results: Results) -> dict[str, Any]:
    correlations = [spearman(LONG_FRACTIONS, [results[(seed, fraction, 1.0)]["volatility"]
                                              for fraction in LONG_FRACTIONS]) for seed in PAIRED_SEEDS]
    informative = [rho for rho in correlations if rho != 0]
    if informative:
        test = stats.wilcoxon(correlations, alternative="less", zero_method="wilcox", correction=False,
                              method="asymptotic")
        statistic, p_value = float(test.statistic), float(test.pvalue)
    else:
        statistic, p_value = None, 1.0
    return {
        "statement": "Volatility falls as the share of long-gamma dealers rises over 0, 0.25, 0.5, 0.75 and 1.",
        "test": "one-sided Wilcoxon signed-rank test (alternative less) on the per-seed Spearman rho; "
                "H0: rho is symmetric around 0",
        "statistic": statistic, "p_value": p_value, "seeds": len(correlations),
        "informative_seeds": len(informative), "constant_profiles": sum(
            len({results[(seed, f, 1.0)]["volatility"] for f in LONG_FRACTIONS}) == 1 for seed in PAIRED_SEEDS),
        "median_spearman": median(correlations), "negative_correlations": sum(rho < 0 for rho in correlations),
        "mean_volatility_by_long_fraction": {
            str(fraction): fmean(results[(seed, fraction, 1.0)]["volatility"] for seed in PAIRED_SEEDS)
            for fraction in LONG_FRACTIONS},
    }


def h3(results: Results) -> dict[str, Any]:
    short = [results[(seed, 0.0, 1.0)]["excess_kurtosis"] for seed in SHORT_SEEDS]
    long = [results[(seed, 1.0, 1.0)]["excess_kurtosis"] for seed in LONG_SEEDS]
    test = stats.mannwhitneyu(short, long, alternative="greater")
    rng = random.Random(BOOTSTRAP_SEED)
    draws = sorted(median(rng.choices(short, k=len(short))) - median(rng.choices(long, k=len(long)))
                   for _ in range(BOOTSTRAP_DRAWS))
    return {
        "statement": "Excess kurtosis is higher when all dealers are short gamma than when all are long gamma.",
        "test": "one-sided Mann-Whitney U on two disjoint sets of 40 seeds",
        "u": test.statistic, "p_value": test.pvalue,
        "median_difference": median(short) - median(long),
        "median_difference_bootstrap_ci95": [draws[math.floor(0.025 * BOOTSTRAP_DRAWS)],
                                             draws[math.ceil(0.975 * BOOTSTRAP_DRAWS) - 1]],
        "bootstrap": f"{BOOTSTRAP_DRAWS} percentile draws, each group resampled separately",
        "median_excess_kurtosis": {"short": median(short), "long": median(long)},
    }


def holm(p_values: dict[str, float], alpha: float = ALPHA) -> dict[str, dict[str, Any]]:
    """Holm's step-down adjusted p-values and decisions"""
    order = sorted(p_values, key=lambda name: p_values[name])
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p_values[name]))
        adjusted[name] = running
    return {name: {"p_value": p_values[name], "holm_p_value": adjusted[name], "rejected": adjusted[name] <= alpha}
            for name in p_values}


def sensitivity(results: Results) -> dict[str, Any]:
    rows: dict[str, dict[str, Any]] = {}
    for units in UNITS_PER_DEALER:
        short = [results[(seed, 0.0, units)]["volatility"] for seed in PAIRED_SEEDS]
        long = [results[(seed, 1.0, units)]["volatility"] for seed in PAIRED_SEEDS]
        rows[str(units)] = paired_effect(short, long)
    return {"statement": "The H1 effect at each option size per dealer, on the same 40 seed pairs.", "levels": rows}
