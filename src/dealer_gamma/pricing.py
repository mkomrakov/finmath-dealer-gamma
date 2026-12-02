"""Price European calls and set the volatility that dealers quote

A quote volatility strategy is a function ``(volatility, is_long, trade_cost, floor) -> sigma``.
``volatility`` is the annualized stock volatility, ``is_long`` selects the buyer's side,
``trade_cost`` is the one-way stock cost, and ``floor`` is the configured volatility floor.
"""

import math


TRADING_DAYS = 252
LELAND_FACTOR = math.sqrt(2 * TRADING_DAYS / math.pi)


def european_call(spot, strike, days_left, rate, volatility):
    """Return the Black–Scholes price, delta, and gamma of a one-share call."""
    years = days_left / TRADING_DAYS
    if years == 0:
        delta = 1.0 if spot > strike else 0.0
        return max(spot - strike, 0.0), delta, 0.0
    scale = volatility * math.sqrt(years)
    d1 = (math.log(spot / strike) + (rate + volatility**2 / 2) * years) / scale
    d2 = d1 - scale
    delta = 0.5 * math.erfc(-d1 / math.sqrt(2))
    price = spot * delta - strike * math.exp(-rate * years) * 0.5 * math.erfc(-d2 / math.sqrt(2))
    gamma = math.exp(-d1**2 / 2) / (math.sqrt(2 * math.pi) * spot * scale)
    return max(price, 0.0), delta, gamma


def leland_number(trade_cost, volatility):
    """Return the Leland number for a one-way cost and an annualized volatility, with daily rebalancing."""
    return LELAND_FACTOR * (2 * trade_cost) / volatility


def leland_volatility(volatility, is_long, trade_cost, floor):
    """Return the Leland volatility: sigma·sqrt(1 − Le) for the buyer and sigma·sqrt(1 + Le) for the writer."""
    sigma = max(volatility, floor)
    correction = leland_number(trade_cost, sigma)
    if correction >= 1:
        raise ValueError(
            f"The Leland number is {correction:.3f} at {sigma:.2%} volatility, so the buyer's volatility is "
            f"undefined. Use a one-way cost below {sigma / (2 * LELAND_FACTOR):.4%}, a higher volatility "
            "floor, or black_scholes_volatility."
        )
    return sigma * math.sqrt(1 - correction if is_long else 1 + correction)


def black_scholes_volatility(volatility, is_long, trade_cost, floor):
    """Return the stock volatility at or above the floor for both sides, ignoring trading costs."""
    return max(volatility, floor)
