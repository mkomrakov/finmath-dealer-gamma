"""Check the two reference experiments and the full market against what theory predicts

Each check states the prediction, measures it over independent runs, and records whether it held
Some checks are expected to fail and say so: a symmetric crowd has no leverage effect
The ablation switches one component off at a time and reports how each fact changes
"""

from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
from statistics import fmean, median, stdev
from typing import Any, TypedDict

import numpy as np
from scipy.stats import beta, kurtosis

from . import reference_models as ref
from .calibrate_model import read_history
from .facts import kirman_alpha, stylized_facts
from .market_model import BURN_IN, CLEARING_TOLERANCE, Parameters, simulate


CHECK_SEEDS = tuple(range(6000, 6040))
REQUIRED_MARKET_CHECKS = (
    "stylized_facts", "aggregational_gaussianity", "clearing_fixed_point",
    "positions_sum_to_zero", "dealer_feedback_in_the_market",
)
HERDINGS = (0.0, 0.1, 0.2, 0.4, 0.8, 1.6)
# Published reference values: kurtosis, Corr(|r_t|, |r_t+5|) and the share of time at an extreme
REFERENCE_HERDING = {0.0: (3.0, 0.00, 0.0), 0.1: (4.0, 0.12, 0.53), 0.2: (5.2, 0.21, 0.66), 0.4: (6.4, 0.28, 0.81),
                   0.8: (10.8, 0.36, 0.88), 1.6: (22.9, 0.39, 0.94)}
# Published reference values: median volatility with the dealer over without, by book size g
REFERENCE_RATIOS = {0.1: 1.27, 0.2: 1.59, 0.3: 2.13, 0.4: 3.60, -0.2: 0.66, -0.4: 0.48, -0.8: 0.31}
# Keyword arguments of ``simulate`` for each scenario.
SCENARIOS: dict[str, dict[str, Any]] = {"baseline": dict(long_fraction=0.5), "short": dict(long_fraction=0.0),
                                        "long": dict(long_fraction=1.0), "no_dealers": dict(with_dealers=False),
                                        "no_crowd": dict(crowd=False), "no_herding": dict(herding=0.0),
                                        "no_fundamentalists": dict(fundamentalists=False),
                                        "no_chartists": dict(chartists=False)}
ABLATIONS = ("no_crowd", "no_herding", "no_fundamentalists", "no_chartists", "no_dealers")
ABLATION_METRICS = ("kurtosis", "return_lag1_correlation", "abs_return_lag5_correlation", "leverage_correlation",
                    "annualized_volatility", "anchor")
# Fixed before the ablation runs: (scenario, metric, expected sign of scenario minus baseline)
ABLATION_PREDICTIONS = (
    ("no_crowd", "kurtosis", -1), ("no_crowd", "abs_return_lag5_correlation", -1),
    ("no_herding", "kurtosis", -1), ("no_herding", "abs_return_lag5_correlation", -1),
    ("no_fundamentalists", "anchor", 1),
)


class Interval(TypedDict):
    mean: float
    ci95: list[float]
    n: int


class Check(TypedDict):
    statement: str
    measured: Any
    passed: bool
    expected_to_pass: bool | None


# What one run reports to the checks, by scenario label and then by seed
Runs = dict[str, dict[int, dict[str, Any]]]


def mean_interval(values: Sequence[float]) -> Interval:
    """Mean and normal-approximation 95% interval of the mean"""
    centre = fmean(values)
    half = 1.96 * stdev(values) / math.sqrt(len(values))
    return {"mean": centre, "ci95": [centre - half, centre + half], "n": len(values)}


def check(statement: str, measured: Any, passed: bool, expected: bool | None = True) -> Check:
    """One check, ``expected`` is the theoretical prediction, or ``None`` for a quantity that is only estimated"""
    return {"statement": statement, "measured": measured, "passed": passed, "expected_to_pass": expected}


def beta_extreme_share(herding: float, cut: float = 0.2) -> float:
    """P(x < cut or x > 1 - cut) under Beta(alpha, alpha), the limit 0 when h = 0 and alpha is infinite"""
    alpha = kirman_alpha(ref.TRADERS, ref.SWITCHING, herding)
    return 0.0 if math.isinf(alpha) else 2 * float(beta.cdf(cut, alpha, alpha))


def reference_checks() -> dict[str, Check]:
    checks: dict[str, Check] = {}
    herding = ref.herding_response(HERDINGS, seeds=range(6), days=1500)
    theory = {h: beta_extreme_share(h) for h in HERDINGS}
    rows = {str(h): {**herding[h], "reference_kurtosis": REFERENCE_HERDING[h][0],
                     "reference_abs_lag5": REFERENCE_HERDING[h][1], "reference_extreme_share": REFERENCE_HERDING[h][2],
                     "beta_extreme_share": theory[h]} for h in HERDINGS}
    kurtoses = [herding[h]["kurtosis"] for h in HERDINGS]
    checks["kirman_herding"] = check(
        "Reference A: with h = 0 the crowd market is Gaussian; kurtosis and clustering rise "
        "with h while rho_1(r) stays near 0.", rows,
        abs(herding[0.0]["kurtosis"] - 3) < 0.3 and all(b > a for a, b in zip(kurtoses, kurtoses[1:]))
        and all(abs(row["return_lag1_correlation"]) < 0.06 for row in herding.values()))
    checks["kirman_extremes"] = check(
        "Reference A: the share of time at an extreme follows Beta(alpha, alpha), "
        "alpha = N eps/h, within 6 points; at h = 0 the limit is 0.",
        {str(h): {"simulated": herding[h]["extreme_share"], "beta": theory[h]} for h in HERDINGS},
        all(abs(herding[h]["extreme_share"] - theory[h]) < 0.06 for h in HERDINGS))
    leverage = [stylized_facts(ref.kirman_path(1500, seed).returns)["leverage_correlation"] for seed in range(12)]
    summary = mean_interval(leverage)
    checks["kirman_no_leverage_effect"] = check(
        "Reference A: a symmetric crowd has no leverage effect, Corr(r_t, |r_t+1|) averages 0.",
        summary, summary["ci95"][0] <= 0 <= summary["ci95"][1])
    books = tuple(REFERENCE_RATIOS)
    ratios, residual = ref.volatility_ratio(books, seeds=range(40))
    checks["dealer_volatility_ratio"] = check(
        "Reference B: on paired crowd paths a short-gamma dealer raises volatility and a "
        "long-gamma dealer lowers it, monotonically in g; the fixed point is solved to 1e-9.",
        {"window": f"days 1-{ref.DEALER_DAYS - 1} of {ref.DEALER_DAYS}, tau = 1 - t/{ref.DEALER_DAYS} > 0",
         "max_residual": residual,
         "ratios": {str(g): {"model": ratios[g], "reference": REFERENCE_RATIOS[g]} for g in books}},
        residual < CLEARING_TOLERANCE
        and all(ratios[g] > 1 for g in books if g > 0) and all(ratios[g] < 1 for g in books if g < 0)
        and ratios[0.1] < ratios[0.2] < ratios[0.3] < ratios[0.4] and ratios[-0.2] > ratios[-0.4] > ratios[-0.8])
    return checks


def aggregation_kurtosis(returns: Sequence[float]) -> dict[str, float]:
    """Compare unbiased Pearson kurtosis on the same complete 20-session blocks"""
    daily = np.asarray(returns)
    daily = daily[:len(daily) // 20 * 20]
    monthly = daily.reshape(-1, 20).sum(axis=1)
    return {"daily": float(kurtosis(daily, fisher=False, bias=False)),
            "twenty_session": float(kurtosis(monthly, fisher=False, bias=False))}


def _run(job: tuple[Parameters, int, str]) -> tuple[str, int, dict[str, Any]]:
    """Simulate one scenario and return what the checks need, runs in a worker process"""
    parameters, seed, label = job
    history = list(simulate(parameters, seed=seed, **SCENARIOS[label]))
    analysis = [record for record in history if record.step > BURN_IN]
    residuals = [abs(record.clearing_residual) for record in history if record.clearing_residual is not None]
    certified = [record.clearing_certified for record in history if record.clearing_certified is not None]
    imbalance = max(abs(math.fsum([*record.shares.values(), record.clearing_shares])) for record in history)
    returns = [record.log_return for record in analysis]
    anchor = fmean(abs(math.log(record.price / record.fundamental_value)) for record in analysis)
    return label, seed, {
        "facts": {**stylized_facts(returns), "anchor": anchor},
        "aggregation_kurtosis": aggregation_kurtosis(returns) if label == "baseline" else None,
        "max_clearing_residual": max(residuals) if residuals else None,
        "uncertified_share": 1 - fmean(certified) if certified else None,
        "max_position_imbalance": imbalance,
    }


def full_market_runs(parameters: Parameters, seeds: Iterable[int], workers: int | None = None) -> Runs:
    jobs = [(parameters, seed, label) for seed in seeds for label in SCENARIOS]
    results: Runs = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for label, seed, result in pool.map(_run, jobs):
            results.setdefault(label, {})[seed] = result
    return results


def prediction_outcome(interval: Sequence[float], sign: int) -> str:
    """Confirmed if the whole interval has the expected sign, contradicted if it has the other, else undetermined"""
    low, high = interval
    if (low > 0 and sign > 0) or (high < 0 and sign < 0):
        return "confirmed"
    if (low > 0 > sign) or (high < 0 < sign):
        return "contradicted"
    return "undetermined"


def ablation_check(runs: Runs, seeds: Sequence[int]) -> Check:
    """Paired differences, scenario minus baseline, on the same seeds and fitted parameters"""
    baseline = runs["baseline"]
    differences = {
        label: {metric: mean_interval([runs[label][seed]["facts"][metric] - baseline[seed]["facts"][metric]
                                       for seed in seeds])
                for metric in ABLATION_METRICS}
        for label in ABLATIONS}
    levels = {label: {metric: mean_interval([runs[label][seed]["facts"][metric] for seed in seeds])
                      for metric in ABLATION_METRICS}
              for label in ("baseline", *ABLATIONS)}
    predictions = [{"scenario": label, "metric": metric, "expected_sign": "+" if sign > 0 else "-",
                    "difference": differences[label][metric],
                    "outcome": prediction_outcome(differences[label][metric]["ci95"], sign)}
                   for label, metric, sign in ABLATION_PREDICTIONS]
    return check(
        "Switching one component off, scenario minus baseline on paired seeds: without the crowd and without "
        "herding, kurtosis and rho_5(|r|) fall; without fundamentalists the mean |log p - log V*| rises. "
        "A prediction is confirmed when its whole 95% interval has the expected sign.",
        {"differences": differences, "levels": levels, "predictions": predictions},
        all(row["outcome"] == "confirmed" for row in predictions))


def market_checks(runs: Runs, history_path: str | Path) -> dict[str, Check]:
    checks: dict[str, Check] = {}
    baseline = runs["baseline"]
    seeds = sorted(baseline)
    target, _, _, _ = read_history(history_path, "calibration")
    spy = stylized_facts(target)
    checks["ingredient_ablation"] = ablation_check(runs, seeds)
    facts = {name: mean_interval([baseline[seed]["facts"][name] for seed in seeds]) for name in spy}
    checks["stylized_facts"] = check(
        "The baseline market shows heavy tails (kurtosis > 3), no linear predictability (|rho_1(r)| < 0.2) and "
        "volatility clustering (rho_5(|r|) > 0) on average over seeds.",
        {"model": facts, "spy_2018_2022": spy},
        facts["kurtosis"]["mean"] > 3 and abs(facts["return_lag1_correlation"]["mean"]) < 0.2
        and facts["abs_return_lag5_correlation"]["ci95"][0] > 0)

    kurtoses = [baseline[seed]["aggregation_kurtosis"] for seed in seeds]
    distance = mean_interval([abs(row["daily"] - 3) - abs(row["twenty_session"] - 3) for row in kurtoses])
    validation, _, _, _ = read_history(history_path, "validation")
    checks["aggregational_gaussianity"] = check(
        "Kurtosis moves closer to 3 when returns are summed in nonoverlapping 20-session blocks.",
        {"model": {horizon: mean_interval([row[horizon] for row in kurtoses])
                   for horizon in ("daily", "twenty_session")},
         "distance_to_gaussian_difference": distance,
         "daily_minus_twenty_session": mean_interval([row["daily"] - row["twenty_session"] for row in kurtoses]),
         "spy_2018_2022": aggregation_kurtosis(target), "spy_2023_2024": aggregation_kurtosis(validation)},
        distance["ci95"][0] > 0)

    leverage = facts["leverage_correlation"]
    checks["leverage_effect"] = check(
        "The upper 95% confidence limit for the mean correlation of a return with the next absolute return is negative.",
        leverage, leverage["ci95"][1] < 0, expected=False)

    def volatility(label: str) -> dict[int, float]:
        return {seed: runs[label][seed]["facts"]["annualized_volatility"] for seed in seeds}

    short, long, none = volatility("short"), volatility("long"), volatility("no_dealers")
    ratio_short = [short[s] / none[s] for s in seeds]
    ratio_long = [long[s] / none[s] for s in seeds]
    checks["dealer_feedback_in_the_market"] = check(
        "Paired seeds: an all-short dealer book raises volatility relative to no dealers and an all-long book "
        "lowers it, as in reference B.",
        {"short_over_none_median": median(ratio_short), "long_over_none_median": median(ratio_long),
         "short_over_none": mean_interval(ratio_short), "long_over_none": mean_interval(ratio_long)},
        median(ratio_short) > 1 > median(ratio_long))
    residuals = [runs[label][seed]["max_clearing_residual"] for label in ("baseline", "short", "long")
                 for seed in seeds]
    uncertified = [runs["short"][seed]["uncertified_share"] for seed in seeds]
    checks["clearing_fixed_point"] = check(
        "The executed price before inventory unloading equals the clearing root to 1e-9 in logs. The share of all-short "
        "sessions without the uniqueness certificate is reported.",
        {"max_residual": max(residuals), "short_book_uncertified_share": mean_interval(uncertified)},
        max(residuals) < CLEARING_TOLERANCE)
    imbalance = max(runs[label][seed]["max_position_imbalance"] for label in SCENARIOS for seed in seeds)
    checks["positions_sum_to_zero"] = check(
        "Every share bought is sold: takers, dealers, makers and the clearing account hold zero in total.",
        {"max_abs_total_position": imbalance}, imbalance < 1e-6)
    return checks
