"""Check the market and the agents' behaviour against the theory

Each check states what theory predicts, measures it over independent runs, and records whether the prediction held
Some checks are expected to fail and say so: a symmetric crowd has no leverage effect
The two reference experiments come first, the rest run the full market with the calibrated parameters
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
from statistics import fmean, median, stdev

from . import PROJECT_ROOT
from . import reference_models as ref
from .calibrate_model import read_history
from .facts import beta_cdf, discrete_ks_statistic, kirman_alpha, kirman_stationary, stylized_facts
from .market_model import BURN_IN, PARAMETERS_PATH, baseline_config, load_parameters, simulate
from .risk import kupiec, rolling_var_exceptions


CHECK_SEEDS = tuple(range(6000, 6040))
VAR_LEVEL = 0.99
VAR_WINDOW = 250


def mean_interval(values):
    """Mean and normal-approximation 95% interval of the mean"""
    centre = fmean(values)
    half = 1.96 * stdev(values) / math.sqrt(len(values))
    return {"mean": centre, "ci95": [centre - half, centre + half], "n": len(values)}


def _run(job):
    """Simulate one configuration and return what the checks need, runs in a worker process"""
    parameters, seed, label, long_fraction, with_dealers, stagger, timing = job
    config = replace(baseline_config(long_fraction, stagger=stagger), hedge_timing=timing)
    if not with_dealers:
        config = replace(config, debug=True).without_group("dealer")
    history = list(simulate(parameters, seed=seed, config=config))
    returns = [record.log_return for record in history if record.step > BURN_IN]
    sentiment_at_burn_in = history[BURN_IN - 1].optimist_share
    gains = [record.dealer_feedback_gain for record in history if record.step > BURN_IN]
    empty = sum(record.mid is None for record in history if record.step > BURN_IN) / len(returns)
    residuals = [abs(record.clearing_residual) for record in history if record.clearing_residual is not None]
    certified = [record.clearing_certified for record in history if record.clearing_certified is not None]
    return label, seed, {
        "facts": stylized_facts(returns), "returns": returns, "sentiment_at_burn_in": sentiment_at_burn_in,
        "max_feedback_gain": max(gains) if gains and gains[0] is not None else None, "empty_side_share": empty,
        "max_clearing_residual": max(residuals) if residuals else None,
        "uncertified_share": 1 - fmean(certified) if certified else None,
    }


def full_market_runs(parameters, seeds, workers):
    jobs = []
    for seed in seeds:
        jobs += [
            (parameters, seed, "baseline", 0.5, True, True, "same_session"),
            (parameters, seed, "short", 0.0, True, True, "same_session"),
            (parameters, seed, "long", 1.0, True, True, "same_session"),
            (parameters, seed, "no_dealers", 0.0, False, True, "same_session"),
            (parameters, seed, "short_same_expiry", 0.0, True, False, "same_session"),
            (parameters, seed, "short_lagged", 0.0, True, True, "previous_close"),
            (parameters, seed, "long_lagged", 1.0, True, True, "previous_close"),
        ]
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for label, seed, result in pool.map(_run, jobs):
            results.setdefault(label, {})[seed] = result
    return results


def check(statement, measured, passed, expected=True):
    """One check, ``expected`` is the theoretical prediction, or ``None`` for a quantity that is only estimated"""
    return {"statement": statement, "measured": measured, "passed": passed, "expected_to_pass": expected}


def reference_checks():
    checks = {}
    herding = ref.herding_response((0.0, 0.1, 0.2, 0.4, 0.8, 1.6), seeds=range(6), days=1500)
    expected = {0.0: (3.0, 0.00, 0.0), 0.1: (4.0, 0.12, 0.53), 0.2: (5.2, 0.21, 0.66), 0.4: (6.4, 0.28, 0.81),
                0.8: (10.8, 0.36, 0.88), 1.6: (22.9, 0.39, 0.94)}
    theory = {h: (0.0 if h == 0 else 2 * beta_cdf(0.2, kirman_alpha(100, ref.SWITCHING, h),
                                                    kirman_alpha(100, ref.SWITCHING, h))) for h in herding}
    rows = {str(h): {**herding[h], "reference_kurtosis": expected[h][0], "reference_abs_lag5": expected[h][1],
                     "reference_extreme_share": expected[h][2], "beta_extreme_share": theory[h]} for h in herding}
    kurtoses = [herding[h]["kurtosis"] for h in sorted(herding)]
    checks["kirman_herding"] = check(
        "With h = 0 the crowd market is Gaussian; kurtosis and clustering rise with h while rho_1(r) stays "
        "near 0.", rows,
        abs(herding[0.0]["kurtosis"] - 3) < 0.3 and all(b > a for a, b in zip(kurtoses, kurtoses[1:]))
        and all(abs(row["return_lag1_correlation"]) < 0.06 for row in herding.values()))
    checks["kirman_extremes"] = check(
        "The share of time at an extreme follows Beta(alpha, alpha), alpha = N eps/h, within 6 points.",
        {str(h): [herding[h]["extreme_share"], theory[h]] for h in herding if h},
        all(abs(herding[h]["extreme_share"] - theory[h]) < 0.06 for h in herding if h))
    leverage = [stylized_facts(ref.kirman_path(1500, seed).returns)["leverage_correlation"] for seed in range(12)]
    summary = mean_interval(leverage)
    checks["kirman_no_leverage_effect"] = check(
        "A symmetric crowd has no leverage effect: Corr(r_t, |r_t+1|) averages 0.",
        summary, summary["ci95"][0] <= 0 <= summary["ci95"][1])
    books = (0.1, 0.2, 0.3, 0.4, -0.2, -0.4, -0.8)
    ratios = ref.volatility_ratio(books, seeds=range(40))
    expected_ratios = dict(zip(books, (1.27, 1.59, 2.13, 3.60, 0.66, 0.48, 0.31)))
    checks["dealer_volatility_ratio"] = check(
        "Solving the hedging fixed point on paired crowd paths: a short-gamma dealer raises volatility and a "
        "long-gamma dealer lowers it, monotonically in g.",
        {str(g): {"model": ratios[g], "reference": expected_ratios[g]} for g in books},
        all(ratios[g] > 1 for g in books if g > 0) and all(ratios[g] < 1 for g in books if g < 0)
        and ratios[0.1] < ratios[0.2] < ratios[0.3] < ratios[0.4] and ratios[-0.2] > ratios[-0.4] > ratios[-0.8])
    return checks


def market_checks(runs, history_path):
    checks = {}
    baseline = runs["baseline"]
    seeds = sorted(baseline)
    target, _, _, _ = read_history(history_path, "calibration")
    spy = stylized_facts(target)
    facts = {name: mean_interval([baseline[seed]["facts"][name] for seed in seeds]) for name in spy}
    checks["stylized_facts"] = check(
        "The baseline market shows heavy tails (kurtosis > 3), no linear predictability (|rho_1(r)| < 0.2) and "
        "volatility clustering (rho_5(|r|) > 0) on average over seeds.",
        {"model": facts, "spy_2018_2022": spy},
        facts["kurtosis"]["mean"] > 3 and abs(facts["return_lag1_correlation"]["mean"]) < 0.2
        and facts["abs_return_lag5_correlation"]["ci95"][0] > 0)
    leverage = facts["leverage_correlation"]
    checks["market_leverage_effect"] = check(
        "Estimated, not predicted: does the full market, whose limits and gamma are asymmetric, show a leverage "
        "effect Corr(r_t, |r_t+1|) < 0?", leverage, leverage["ci95"][1] < 0, expected=None)

    crowd = baseline_config().group("crowd").agents
    alpha = kirman_alpha(len(crowd), crowd[0].switching, crowd[0].herding)
    shares = [baseline[seed]["sentiment_at_burn_in"] for seed in seeds]
    stationary = kirman_stationary(len(crowd), crowd[0].switching, crowd[0].herding)
    counts = [round(share * len(crowd)) for share in shares]
    distance = discrete_ks_statistic(counts, stationary)
    critical = 1.36 / math.sqrt(len(shares))
    extremes = sum(share in (0.0, 1.0) for share in shares) / len(shares)
    checks["burn_in_sentiment"] = check(
        f"After the {BURN_IN}-session burn-in the optimist count still follows the exact stationary law of the "
        "chain: the crowd starts from that law (Beta(alpha, alpha) rounded), so the burn-in need not wait for "
        "e^(-2 eps t) to decay (KS test against the discrete law, conservative 5% critical value).",
        {"ks_distance": distance, "critical_5_percent": critical, "alpha": alpha,
         "share_at_0_or_1": extremes, "stationary_share_at_0_or_1": stationary[0] + stationary[-1],
         "beta_share_beyond_0.2_and_0.8": 2 * beta_cdf(0.2, alpha, alpha),
         "mean_deviation_kept_after_burn_in": math.exp(-2 * crowd[0].switching * BURN_IN)},
        distance < critical)

    def volatility(label):
        return {seed: runs[label][seed]["facts"]["annualized_volatility"] for seed in seeds}

    short, long, none, same = volatility("short"), volatility("long"), volatility("no_dealers"), \
        volatility("short_same_expiry")
    short_lagged, long_lagged = volatility("short_lagged"), volatility("long_lagged")
    ratio_short = [short[s] / none[s] for s in seeds]
    ratio_long = [long[s] / none[s] for s in seeds]
    checks["dealer_feedback_in_the_market"] = check(
        "Paired seeds: an all-short dealer book raises volatility relative to no dealers and an all-long book "
        "lowers it, as in the reference experiment.",
        {"short_over_none_median": median(ratio_short), "long_over_none_median": median(ratio_long),
         "short_over_none": mean_interval(ratio_short), "long_over_none": mean_interval(ratio_long)},
        median(ratio_short) > 1 > median(ratio_long))
    spread = [short[s] - long[s] for s in seeds]
    lagged_spread = [short_lagged[s] - long_lagged[s] for s in seeds]
    checks["hedge_lag"] = check(
        "Estimated, not predicted: the short-minus-long volatility spread with same-session hedging "
        "and with hedging one session late, on the same seeds; the lag turns positive feedback into a lagged "
        "order whose sign no longer follows the book.",
        {"spread_same_session": mean_interval(spread), "spread_previous_close": mean_interval(lagged_spread),
         "difference": mean_interval([a - b for a, b in zip(spread, lagged_spread)])},
        mean_interval([a - b for a, b in zip(spread, lagged_spread)])["ci95"][0] > 0, expected=None)
    residuals = [runs[label][seed]["max_clearing_residual"] for label in ("baseline", "short", "long")
                 for seed in seeds]
    uncertified = [runs["short"][seed]["uncertified_share"] for seed in seeds]
    checks["clearing_fixed_point"] = check(
        "Every session's executed reference price equals the clearing fixed point to 1e-9 in logs; the share of "
        "all-short sessions where g*max S Gamma >= 1 leaves the root possibly not unique is reported.",
        {"max_residual": max(residuals), "short_book_uncertified_share": mean_interval(uncertified)},
        max(residuals) < 1e-9)
    gains = [runs["short"][seed]["max_feedback_gain"] for seed in seeds]
    checks["staggered_expiries"] = check(
        "Spreading expiries over the term lowers the concentration of gamma: with one common expiry the short "
        "book is at least as volatile.",
        {"same_expiry_over_staggered": mean_interval([same[s] / short[s] for s in seeds]),
         "max_feedback_gain_short_book": mean_interval(gains)},
        median([same[s] / short[s] for s in seeds]) >= 1)

    exceptions = days = 0
    for seed in seeds:
        losses = [-math.expm1(r) for r in baseline[seed]["returns"]]
        hits, count = rolling_var_exceptions(losses, VAR_WINDOW, VAR_LEVEL)
        exceptions += hits
        days += count
    statistic, p_value = kupiec(exceptions, days, 1 - VAR_LEVEL)
    spy_losses = [-math.expm1(r) for r in target]
    spy_hits, spy_days = rolling_var_exceptions(spy_losses, VAR_WINDOW, VAR_LEVEL)
    spy_statistic, spy_p = kupiec(spy_hits, spy_days, 1 - VAR_LEVEL)
    checks["var_backtest"] = check(
        "A 99% historical VaR forecast from the previous 250 sessions is breached on about 1% of the next "
        "sessions (Kupiec test, 5%). Reported for the model and for SPY 2018-2022.",
        {"model": {"exceptions": exceptions, "days": days, "rate": exceptions / days, "lr": statistic,
                   "p_value": p_value},
         "spy": {"exceptions": spy_hits, "days": spy_days, "rate": spy_hits / spy_days, "lr": spy_statistic,
                 "p_value": spy_p}},
        p_value > 0.05, expected=False)
    checks["liquidity_withdrawal"] = check(
        "Makers withdraw a side at their inventory limit: the share of sessions with an empty side of the book.",
        mean_interval([baseline[seed]["empty_side_share"] for seed in seeds]), True)
    return checks


def run_checks(parameters_path, history_path, *, seeds=CHECK_SEEDS, workers=None):
    parameters = load_parameters(parameters_path)
    runs = full_market_runs(parameters, seeds, workers or os.cpu_count())
    checks = {**reference_checks(), **market_checks(runs, history_path)}
    return {"parameters": asdict(parameters), "seeds": list(seeds), "burn_in_steps": BURN_IN, "checks": checks,
            "unexpected": [name for name, item in checks.items()
                           if item["expected_to_pass"] is not None and item["passed"] != item["expected_to_pass"]]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--parameters", type=Path, default=PARAMETERS_PATH)
    parser.add_argument("--database", type=Path, default=PROJECT_ROOT / "data" / "local" / "calibration.sqlite3")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "local" / "model" / "checks.json")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args(argv)
    try:
        result = run_checks(args.parameters, args.database, workers=args.workers)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Checks failed. {exc}\n")
    for name, item in result["checks"].items():
        status = "pass" if item["passed"] else "fail"
        if item["expected_to_pass"] is None:
            note = "  (estimate)"
        else:
            note = "" if item["passed"] == item["expected_to_pass"] else "  (unexpected)"
        print(f"{status:4}  {name}{note}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
