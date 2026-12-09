"""Orders and quotes for the six groups in the market"""

from collections.abc import Sequence
import math

import numpy as np
from scipy.special import ndtr

from .exchange import Quotes
from .pricing import TRADING_DAYS, leland_volatility


FUNDAMENTALIST_COUNT = CHARTIST_COUNT = NOISE_TRADER_COUNT = DEALER_COUNT = MARKET_MAKER_COUNT = 40
KIRMAN_COUNT = 100
SWITCHING = 0.0005
HERDING = 0.8
FUNDAMENTALIST_STRENGTH = 2.5
FUNDAMENTALIST_WEIGHTS = FUNDAMENTALIST_STRENGTH / FUNDAMENTALIST_COUNT * np.linspace(
    0.5, 1.5, FUNDAMENTALIST_COUNT
)
CHARTIST_STRENGTH = 1.0
CHARTIST_LOOKBACKS = (2, 5, 10, 20)
MAKER_DEPTH = 4.0
MAKER_LIMIT = 0.6
MAKER_HALF_SPREAD = 0.03
MAKER_SKEW = 0.05 * MARKET_MAKER_COUNT
MAX_SKEW_SHARE = 0.9
MAKER_TICK = 0.01
SIZES = MAKER_DEPTH / MARKET_MAKER_COUNT * np.array([500, 800, 1200, 3000]) / 5500
OFFSETS = MAKER_HALF_SPREAD + MAKER_TICK * np.arange(len(SIZES))
DEPTH_BEFORE_LEVEL = np.r_[0.0, np.cumsum(SIZES[:-1])]


def fundamental_order(value: float, price: float) -> float:
    return float(np.sum(FUNDAMENTALIST_WEIGHTS * (value - price)))


def chartist_order(log_closes: Sequence[float]) -> float:
    """Sum the orders of the four equal groups of chartists."""
    moves = [log_closes[-1] - log_closes[-1 - horizon]
             for horizon in CHARTIST_LOOKBACKS if len(log_closes) > horizon]
    return CHARTIST_STRENGTH / len(CHARTIST_LOOKBACKS) * float(np.sign(moves).sum())


def sentiment(optimists: int, rng: np.random.Generator, *, size: int = KIRMAN_COUNT, switching: float = SWITCHING,
              herding: float = HERDING, duration: float = 1.0) -> int:
    """Advance the number of optimists with Gillespie's algorithm."""
    elapsed = 0.0
    while True:
        up = (size - optimists) * (switching + herding * optimists / size)
        down = optimists * (switching + herding * (size - optimists) / size)
        rate = up + down
        elapsed += rng.exponential(1 / rate)
        if elapsed > duration:
            return optimists
        optimists += 1 if rng.random() * rate < up else -1


def dealers(long_fraction: float, units_per_dealer: float, term: int,
            count: int = DEALER_COUNT) -> tuple[np.ndarray, np.ndarray]:
    """Spread long positions across the same expiry schedule at each fraction."""
    if not 0 <= long_fraction <= 1 or not math.isfinite(units_per_dealer) or units_per_dealer <= 0:
        raise ValueError("Use a long fraction from 0 to 1 and positive finite units per dealer.")
    long_count = round(count * long_fraction)
    if not math.isclose(count * long_fraction, long_count, rel_tol=0, abs_tol=1e-10):
        raise ValueError("The long fraction must give a whole number of dealers.")
    index = np.arange(count)
    is_long = (index + 1) * long_count // count > index * long_count // count
    return np.where(is_long, units_per_dealer, -units_per_dealer), term - index * term // count


def hedge_terms(log_strikes: np.ndarray, days_left: np.ndarray, units: np.ndarray, volatility: float, rate: float,
                trade_cost: float, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the offset and inverse scale for Black-Scholes d1 in log prices."""
    years = days_left / TRADING_DAYS
    long_vol = leland_volatility(volatility, True, trade_cost, floor)
    short_vol = leland_volatility(volatility, False, trade_cost, floor)
    sigma = np.where(units > 0, long_vol, short_vol)
    return (rate + sigma**2 / 2) * years - log_strikes, 1 / (sigma * np.sqrt(years))


def hedge_position(log_price: float, units: np.ndarray, offset: np.ndarray, inverse_scale: np.ndarray) -> np.ndarray:
    """Return the target stock position of each dealer."""
    return -units * ndtr((log_price + offset) * inverse_scale)


def maker_quotes(price: float, inventory: np.ndarray) -> Quotes:
    """Return bid and ask matrices of prices and sizes, with one row per maker."""
    cap = MAX_SKEW_SHARE * MAKER_HALF_SPREAD
    center = price - np.clip(MAKER_SKEW * inventory, -cap, cap)
    bids = center[:, None] - OFFSETS
    asks = center[:, None] + OFFSETS
    bid_sizes = np.clip((MAKER_LIMIT - inventory)[:, None] - DEPTH_BEFORE_LEVEL, 0, SIZES)
    ask_sizes = np.clip((MAKER_LIMIT + inventory)[:, None] - DEPTH_BEFORE_LEVEL, 0, SIZES)
    return (bids, bid_sizes), (asks, ask_sizes)
