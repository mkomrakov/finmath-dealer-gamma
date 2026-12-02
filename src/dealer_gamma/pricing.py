"""Price European calls and set the volatility that dealers quote

A quote volatility strategy is a function ``(volatility, is_long, trade_cost, floor) -> sigma``
``volatility`` is the annualized stock volatility, ``is_long`` selects the buyer's side,
``trade_cost`` is the one-way stock cost, and ``floor`` is the configured volatility floor
"""

import math


TRADING_DAYS = 252
DAY = 1 / TRADING_DAYS


def european_call(spot, strike, days_left, rate, volatility):
    """Return the Black-Scholes price, delta N(d1), and gamma phi(d1)/(S sigma sqrt(tau)) of a one-share call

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


def normal_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def normal_pdf(x):
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def leland_number(trade_cost, volatility, dt=DAY):
    """Return Le = sqrt(2/pi) k / (sigma sqrt(dt)) with the round-trip cost k = 2 kappa

    ``trade_cost`` is the one-way cost kappa, ``volatility`` the annualized sigma, and ``dt`` the time in years
    between rebalances, one trading day by default
    """
    return math.sqrt(2 / math.pi) * (2 * trade_cost) / (volatility * math.sqrt(dt))


def critical_book_size(volatility, years):
    """Return g_crit = sigma sqrt(tau) / phi(0), the largest book whose hedging fixed point stays unique"""
    return volatility * math.sqrt(years) / normal_pdf(0.0)


def leland_volatility(volatility, is_long, trade_cost, floor):
    """Return the Leland volatility: sigma*sqrt(1 - Le) for the buyer and sigma*sqrt(1 + Le) for the writer"""
    sigma = max(volatility, floor)
    correction = leland_number(trade_cost, sigma)
    if correction >= 1:
        raise ValueError(
            f"The Leland number is {correction:.3f} at {sigma:.2%} volatility, so the buyer's volatility is "
            f"undefined. Use a one-way cost below {sigma * math.sqrt(DAY * math.pi / 2) / 2:.4%}, a higher volatility "
            "floor, or black_scholes_volatility."
        )
    return sigma * math.sqrt(1 - correction if is_long else 1 + correction)


def black_scholes_volatility(volatility, is_long, trade_cost, floor):
    """Return the stock volatility at or above the floor for both sides, ignoring trading costs"""
    return max(volatility, floor)
