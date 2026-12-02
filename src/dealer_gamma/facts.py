"""Stylized facts of returns and the stationary law of the Kirman crowd"""

import math
from statistics import StatisticsError, correlation, fmean, stdev

from .pricing import TRADING_DAYS


FACT_LAGS = (1, 5, 20)


def autocorrelation(values, lag):
    """Pearson correlation of (x[t], x[t+lag]), the estimator of the stylized facts"""
    if lag < 1 or len(values) <= lag + 1:
        raise ValueError("Use a positive lag shorter than the sample minus one.")
    try:
        return correlation(values[:-lag], values[lag:])
    except StatisticsError as exc:
        raise ValueError("The series is constant, so its autocorrelation is undefined.") from exc


def stylized_facts(returns):
    """Return the four stylized facts and the annualized volatility of daily log returns

    ``kurtosis`` is m4 / m2^2 (3 for a Gaussian), ``excess_kurtosis`` subtracts 3
    ``leverage_correlation`` is Corr(r[t], |r[t+1]|), negative in equity data (fact 4)
    """
    if len(returns) < max(FACT_LAGS) + 5:
        raise ValueError(f"Use at least {max(FACT_LAGS) + 5} returns.")
    average = fmean(returns)
    daily_volatility = stdev(returns, average)
    if daily_volatility == 0:
        raise ValueError("The returns are constant, so their statistics are undefined. "
                         "The configuration may produce no price variation.")
    centered = [value - average for value in returns]
    second = math.fsum(value**2 for value in centered) / len(centered)
    kurtosis = math.fsum(value**4 for value in centered) / len(centered) / second**2
    absolute = [abs(value) for value in returns]
    facts = {
        "annualized_volatility": daily_volatility * math.sqrt(TRADING_DAYS),
        "kurtosis": kurtosis,
        "excess_kurtosis": kurtosis - 3.0,
        "return_lag1_correlation": autocorrelation(returns, 1),
    }
    for lag in FACT_LAGS:
        try:
            facts[f"abs_return_lag{lag}_correlation"] = autocorrelation(absolute, lag)
        except ValueError as exc:
            raise ValueError(f"The absolute returns are constant, so their lag-{lag} correlation is undefined.") from exc
    facts["leverage_correlation"] = correlation(returns[:-1], absolute[1:])
    return facts


def roll_spread(prices):
    """Roll's estimator s = 2 sqrt(-Cov(Delta p[t], Delta p[t-1])), or ``None`` when the covariance is not negative"""
    changes = [b - a for a, b in zip(prices, prices[1:])]
    if len(changes) < 3:
        raise ValueError("Use at least four prices.")
    first, second = changes[1:], changes[:-1]
    mean_first, mean_second = fmean(first), fmean(second)
    covariance = math.fsum((a - mean_first) * (b - mean_second) for a, b in zip(first, second)) / (len(first) - 1)
    return 2 * math.sqrt(-covariance) if covariance < 0 else None


def kirman_alpha(traders, switching, herding):
    """Return alpha = N eps / h, the exponent of the stationary Beta(alpha, alpha) law of the optimist share"""
    if herding <= 0:
        return math.inf
    return traders * switching / herding


def kirman_stationary(traders, switching, herding):
    """The exact stationary law of the number of optimists in the Kirman chain

    With n optimists the chain moves up at (N - n)(eps + h n/N) and down at n(eps + h (N - n)/N)
    A birth-death chain satisfies detailed balance, so pi(n + 1)/pi(n) = up(n)/down(n + 1)
    Beta(alpha, alpha) is its continuum limit, the chain itself has atoms at 0 and N, which a test against Beta cannot see
    """
    weights = [1.0]
    for n in range(traders):
        up = (traders - n) * (switching + herding * n / traders)
        down = (n + 1) * (switching + herding * (traders - n - 1) / traders)
        weights.append(weights[-1] * up / down)
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def discrete_ks_statistic(counts, probabilities):
    """Largest gap between the empirical and the model CDF of integer outcomes 0, 1, ..., len(probabilities) - 1

    The usual Kolmogorov critical value is conservative for a discrete law
    """
    tally = [0] * len(probabilities)
    for count in counts:
        tally[count] += 1
    empirical = model = 0.0
    gap = 0.0
    for observed, probability in zip(tally, probabilities):
        empirical += observed / len(counts)
        model += probability
        gap = max(gap, abs(empirical - model))
    return gap


def beta_cdf(x, a, b):
    """Regularized incomplete beta I_x(a, b)

    The continued fraction and its symmetry switch follow Press, Teukolsky, Vetterling and Flannery,
    Numerical Recipes, 3rd edition (2007), section 6.4, functions betai and betacf
    """
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    log_front = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return math.exp(log_front) * _beta_fraction(x, a, b) / a
    return 1.0 - math.exp(log_front) * _beta_fraction(1 - x, b, a) / b


def _beta_fraction(x, a, b, iterations=500, tolerance=3e-16):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, iterations + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1) < tolerance:
            return h
    raise ArithmeticError("The incomplete beta continued fraction did not converge.")


def beta_extreme_probability(alpha, cut=0.2):
    """P(x < cut or x > 1 - cut) under Beta(alpha, alpha), the share of time a Beta crowd spends near an extreme"""
    if math.isinf(alpha):
        return 0.0
    return 2 * beta_cdf(cut, alpha, alpha)


def ks_statistic(sample, cdf):
    """One-sample Kolmogorov-Smirnov distance between the empirical CDF of ``sample`` and ``cdf``"""
    ordered = sorted(sample)
    n = len(ordered)
    return max(max((i + 1) / n - cdf(x), cdf(x) - i / n) for i, x in enumerate(ordered))
