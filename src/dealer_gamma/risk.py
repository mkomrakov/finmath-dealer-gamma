"""Value at Risk and expected shortfall

A loss L is positive when money is lost, VaR at level alpha is the alpha-quantile of L and ES is the mean of the tail beyond it
Estimators of a sample give every observation the weight 1/N, at the boundary of the tail one observation enters
with the fractional weight that makes the tail mass exactly 1 - alpha, the same rule applies to a discrete distribution
"""

from collections.abc import Sequence
import math
from statistics import NormalDist, fmean, stdev


_STANDARD = NormalDist()


def normal_var_factor(level):
    """Return z_alpha = Phi^-1(alpha), the VaR multiplier of a normal loss"""
    _check_level(level)
    return _STANDARD.inv_cdf(level)


def normal_es_factor(level):
    """Return phi(z_alpha) / (1 - alpha), the ES multiplier of a normal loss, 2.338 at 97.5%"""
    _check_level(level)
    return _STANDARD.pdf(_STANDARD.inv_cdf(level)) / (1 - level)


def normal_expected_shortfall(mean_loss, std_loss, level):
    """ES of a normal loss with mean mu_L and standard deviation sigma_L"""
    return mean_loss + std_loss * normal_es_factor(level)


def value_at_risk(outcomes, level):
    """Return the smallest x with P(L <= x) >= alpha for ``outcomes``, a sequence of (loss, probability) pairs"""
    _check_level(level)
    cumulative = 0.0
    ordered = sorted(outcomes)
    for loss, probability in ordered:
        cumulative += probability
        if cumulative >= level - 1e-12:
            return loss
    return ordered[-1][0]


def expected_shortfall(outcomes, level):
    """Return the mean loss over the worst 1 - alpha of probability mass, with a fractional boundary weight

    ``outcomes`` is a sequence of (loss, probability) pairs
    At 95%, a bond losing 100 with probability 4% gives 80, two independent such bonds give 51.6
    """
    _check_level(level)
    mass = 1 - level
    remaining = mass
    total = 0.0
    for loss, probability in sorted(outcomes, reverse=True):
        weight = min(probability, remaining)
        total += weight * loss
        remaining -= weight
        if remaining <= 1e-15:
            break
    return total / mass


def sample_expected_shortfall(losses, level):
    """ES of an equally weighted sample: the same estimator as ``expected_shortfall`` with weights 1/N"""
    if not losses:
        raise ValueError("Use at least one loss.")
    weight = 1 / len(losses)
    return expected_shortfall([(loss, weight) for loss in losses], level)


def historical_var(losses, level):
    """Return L_(ceil(alpha N)), the historical-simulation VaR"""
    if not losses:
        raise ValueError("Use at least one loss.")
    _check_level(level)
    ordered = sorted(losses)
    return ordered[max(0, math.ceil(level * len(ordered)) - 1)]


def side_expected_shortfall(simple_returns, tail, initial_daily_std, floor=0.0):
    """Return (long ES, short ES, normal long ES, normal short ES) of one session, as fractions of notional

    A long position loses -R and a short position loses R, so both sides use the same daily series
    The historical figures are the sample ES of the window (``None`` while it has fewer than 1/tail returns)
    The normal figures use the mean and standard deviation of that series in the normal ES formula, or a zero mean
    and ``initial_daily_std`` while it has fewer than two returns, every figure is floored at ``floor``
    """
    level = 1 - tail
    if len(simple_returns) >= 2:
        mean, std = fmean(simple_returns), stdev(simple_returns)
    else:
        mean, std = 0.0, initial_daily_std
    normal_long = max(floor, normal_expected_shortfall(-mean, std, level))
    normal_short = max(floor, normal_expected_shortfall(mean, std, level))
    if len(simple_returns) * tail < 1:
        return None, None, normal_long, normal_short
    long_es = max(floor, sample_expected_shortfall([-value for value in simple_returns], level))
    short_es = max(floor, sample_expected_shortfall(list(simple_returns), level))
    return long_es, short_es, normal_long, normal_short


def kupiec(exceptions, days, p0):
    """Return Kupiec's unconditional-coverage statistic and its chi-square(1) p-value"""
    if not 0 <= exceptions <= days or days < 1 or not 0 < p0 < 1:
        raise ValueError("Use 0 <= exceptions <= days, at least one day, and p0 in (0, 1).")
    rate = exceptions / days

    def log_likelihood(p):
        hits = exceptions * math.log(p) if exceptions else 0.0
        misses = (days - exceptions) * math.log(1 - p) if exceptions < days else 0.0
        return hits + misses

    statistic = max(0.0, -2 * (log_likelihood(p0) - log_likelihood(rate)))
    return statistic, math.erfc(math.sqrt(statistic / 2))


def rolling_var_exceptions(losses: Sequence[float], window, level):
    """Forecast VaR for day t from days t - window ... t - 1 and count the days whose loss exceeds it"""
    if window < 1 or len(losses) <= window:
        raise ValueError("Use a window shorter than the sample.")
    exceptions = sum(losses[t] > historical_var(losses[t - window:t], level) for t in range(window, len(losses)))
    return exceptions, len(losses) - window


def sqrt_time_var(one_day_var, horizon):
    """Scale a one-day VaR to ``horizon`` days with the square-root-of-time rule"""
    return math.sqrt(horizon) * one_day_var


def _check_level(level):
    if not 0 < level < 1:
        raise ValueError("Use a confidence level in (0, 1).")
