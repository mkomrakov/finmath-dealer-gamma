"""Stylized facts of returns and the Kirman exponent alpha"""

from collections.abc import Sequence
import math
from statistics import StatisticsError, correlation, fmean, stdev

from .pricing import TRADING_DAYS


FACT_LAGS = (1, 5, 20)


def autocorrelation(values: Sequence[float], lag: int) -> float:
    """Pearson correlation of (x[t], x[t+lag]), the estimator of the stylized facts"""
    if lag < 1 or len(values) <= lag + 1:
        raise ValueError("Use a positive lag shorter than the sample minus one.")
    try:
        return correlation(values[:-lag], values[lag:])
    except StatisticsError as exc:
        raise ValueError("The series is constant, so its autocorrelation is undefined.") from exc


def stylized_facts(returns: Sequence[float]) -> dict[str, float]:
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


def kirman_alpha(traders: int, switching: float, herding: float) -> float:
    """Return alpha = N eps / h, the exponent of the stationary Beta(alpha, alpha) law of the optimist share"""
    if herding <= 0:
        return math.inf
    return traders * switching / herding
