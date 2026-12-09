"""Black-Scholes calls and Leland's volatility for the dealers' hedges"""

import math


TRADING_DAYS = 252
DAY = 1 / TRADING_DAYS


def european_call(spot: float, strike: float, days_left: float, rate: float,
                  volatility: float) -> tuple[float, float, float]:
    """Return the Black-Scholes price, delta N(d1), and gamma phi(d1) / (S sigma sqrt(tau)) of a one-share call

    Continuous compounding at ``rate``, ``days_left`` trading days to expiry
    """
    years = days_left / TRADING_DAYS
    if years == 0:
        delta = 1.0 if spot > strike else 0.0
        return max(spot - strike, 0.0), delta, 0.0
    scale = volatility * math.sqrt(years)
    d1 = (math.log(spot / strike) + (rate + volatility**2 / 2) * years) / scale
    d2 = d1 - scale
    delta = normal_cdf(d1)
    price = spot * delta - strike * math.exp(-rate * years) * normal_cdf(d2)
    gamma = normal_pdf(d1) / (spot * scale)
    return max(price, 0.0), delta, gamma


def normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2))


def normal_pdf(x: float) -> float:
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def leland_number(trade_cost: float, volatility: float, dt: float = DAY) -> float:
    """Return Le = sqrt(2/pi) k / (sigma sqrt(dt)) with the round-trip cost k = 2 kappa

    ``trade_cost`` is the one-way cost kappa, ``volatility`` the annualized sigma, and ``dt`` the time in years
    between rebalances, one trading day by default
    """
    return math.sqrt(2 / math.pi) * (2 * trade_cost) / (volatility * math.sqrt(dt))


def critical_book_size(volatility: float, years: float) -> float:
    """Return g_crit = sigma sqrt(tau) / phi(0), the largest book whose hedging fixed point stays unique"""
    return volatility * math.sqrt(years) / normal_pdf(0.0)


def leland_volatility(volatility: float, is_long: bool, trade_cost: float, floor: float) -> float:
    """Return the Leland volatility: sigma * sqrt(1 - Le) for the buyer and sigma * sqrt(1 + Le) for the writer

    ``trade_cost`` is the one-way cost kappa > 0 and ``floor`` the lowest volatility used
    """
    if not trade_cost > 0:
        raise ValueError("Use a positive one-way trade cost.")
    sigma = max(volatility, floor)
    correction = leland_number(trade_cost, sigma)
    if correction >= 1:
        raise ValueError(
            f"The Leland number is {correction:.3f} at {sigma:.2%} volatility, so the buyer's volatility is "
            f"undefined. Use a one-way cost below {sigma * math.sqrt(DAY * math.pi / 2) / 2:.4%} or a higher "
            "volatility floor."
        )
    return sigma * math.sqrt(1 - correction if is_long else 1 + correction)

