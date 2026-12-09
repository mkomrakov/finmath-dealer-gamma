"""Build the standing book, clear the session price, and execute the net order."""

from collections.abc import Callable
from dataclasses import dataclass
import math

import numpy as np


GRID_STEP = 1e-3

QuoteSide = tuple[np.ndarray, np.ndarray]
"""Price and size matrices with one row per maker and one column per level."""
Quotes = tuple[QuoteSide, QuoteSide]
"""Bid side, then ask side."""


@dataclass(frozen=True, slots=True)
class BookSide:
    prices: np.ndarray
    sizes: np.ndarray
    makers: np.ndarray
    depth: np.ndarray
    log_prices: np.ndarray

    def log_price(self, volume: float) -> float:
        return float(np.interp(volume, self.depth, self.log_prices))


@dataclass(frozen=True, slots=True)
class Book:
    bids: BookSide
    asks: BookSide
    maker_count: int
    impact: float
    max_slope: float
    max_log_move: float

    def log_price(self, order: float) -> float:
        """Interpolate the marginal log price and apply impact beyond the last quote."""
        side = self.asks if order >= 0 else self.bids
        volume = abs(order)
        depth = side.depth[-1]
        if volume >= depth:
            return float(side.log_prices[-1] + self.impact * math.copysign(volume - depth, order))
        return side.log_price(volume)


def _book_side(prices: np.ndarray, sizes: np.ndarray, descending: bool, start: float) -> BookSide:
    levels_per_maker = prices.shape[1]
    prices, sizes = prices.ravel(), sizes.ravel()
    valid = np.flatnonzero((prices > 0) & (sizes > 0))
    ranked = -prices[valid] if descending else prices[valid]
    order = valid[np.argsort(ranked, kind="stable")]
    prices, sizes = prices[order], sizes[order]
    depth, log_prices = np.array([0.0]), np.array([start])
    if len(prices):
        first = np.r_[0, np.flatnonzero(prices[1:] != prices[:-1]) + 1]
        depth = np.r_[depth, np.cumsum(np.add.reduceat(sizes, first))]
        log_prices = np.r_[log_prices, np.log(prices[first])]
    return BookSide(prices, sizes, order // levels_per_maker, depth, log_prices)


def book_levels(quotes: Quotes, start: float, impact: float) -> Book:
    """Keep price and maker priority and merge equal prices into one interpolation node."""
    (bid_prices, bid_sizes), (ask_prices, ask_sizes) = quotes
    bids = _book_side(bid_prices, bid_sizes, True, start)
    asks = _book_side(ask_prices, ask_sizes, False, start)
    max_slope = max(impact, *(float(np.max(np.abs(np.diff(side.log_prices)) / np.diff(side.depth), initial=0))
                              for side in (bids, asks)))
    max_log_move = max(abs(float(bids.log_prices[-1]) - start), abs(float(asks.log_prices[-1]) - start))
    return Book(bids, asks, bid_prices.shape[0], impact, max_slope, max_log_move)


@dataclass(frozen=True, slots=True)
class Execution:
    maker_fills: np.ndarray
    book_volume: float
    residual: float
    log_price: float
    vwap: float | None


def walk(order: float, book: Book) -> Execution:
    """Fill quotes in order and price the executed depth and residual separately."""
    side = book.asks if order >= 0 else book.bids
    sign = -1 if order >= 0 else 1
    left = abs(order)
    if left >= side.depth[-1]:
        fills = sign * np.bincount(side.makers, weights=side.sizes, minlength=book.maker_count)
        notional = float(side.prices @ side.sizes)
    else:
        fills = np.zeros(book.maker_count)
        notional = 0.0
        for maker, size, price in zip(side.makers, side.sizes, side.prices):
            take = min(left, float(size))
            fills[maker] += sign * take
            notional += price * take
            left -= take
            if left <= 0:
                break
    signed_fill = math.fsum(fills)
    volume = abs(signed_fill)
    residual = order + signed_fill
    log_price = side.log_price(volume) + book.impact * residual
    return Execution(fills, volume, residual, log_price, float(notional / volume) if volume else None)


@dataclass(frozen=True, slots=True)
class Clearing:
    """The clearing log price, the excess there, the bracket bisection used, and the uniqueness certificate"""

    log_price: float
    residual: float
    bracket: tuple[float, float]
    certified: bool


def solve_clearing(excess: Callable[[float], float], start: float, bound: float, *, certified: bool,
                   step: float = GRID_STEP, tolerance: float = 1e-12) -> Clearing:
    """Find a root of the continuous ``excess`` within ``bound`` of ``start``, where its sign has changed

    The search steps by ``step`` from ``start`` in the direction the excess pushes the price and keeps the first
    grid interval with a sign change. When no grid point changes sign it checks the end point ``start`` +/- ``bound``.
    Bisection then runs to ``tolerance``. Two roots inside one grid interval cancel in sign and are passed over.
    With ``certified`` the excess is strictly increasing, so the root is the only one
    """
    value = excess(start)
    if value == 0:
        return Clearing(start, 0.0, (start, start), certified)
    direction = -1.0 if value > 0 else 1.0
    previous, offset = 0.0, step
    while True:
        offset = min(offset, bound)
        current = excess(start + direction * offset)
        if current == 0 or (current > 0) != (value > 0):
            break
        if offset >= bound:
            raise ArithmeticError(f"The excess keeps its sign up to {bound:.3g} from the previous log price.")
        previous, offset = offset, offset + step
    low, high = sorted((start + direction * previous, start + direction * offset))
    bracket = (low, high)
    if excess(low) > 0 or excess(high) < 0:
        raise ArithmeticError("The clearing bracket has no sign change from negative to positive.")
    while high - low > tolerance:
        middle = (low + high) / 2
        if excess(middle) < 0:
            low = middle
        else:
            high = middle
    root = (low + high) / 2
    return Clearing(root, excess(root), bracket, certified)
