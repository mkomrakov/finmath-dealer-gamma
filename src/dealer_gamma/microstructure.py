"""Walking the book, VWAP, slippage and Kyle's lambda"""

import math


def walk_book(levels, quantity):
    """Fill a market order of ``quantity`` shares against ``levels``, a list of (price, size) best first

    Return the list of (price, filled) pairs and the quantity left when the book runs out
    """
    if quantity < 0:
        raise ValueError("Use a nonnegative quantity; pass the side of the book that the order hits.")
    fills = []
    left = quantity
    for price, size in levels:
        if left <= 0:
            break
        take = min(left, size)
        if take > 0:
            fills.append((price, take))
            left -= take
    return fills, left


def vwap(fills):
    """Volume-weighted average price of (price, quantity) fills, ``None`` when nothing traded"""
    volume = math.fsum(abs(quantity) for _, quantity in fills)
    if volume == 0:
        return None
    return math.fsum(price * abs(quantity) for price, quantity in fills) / volume


def slippage_bp(average_price, mid):
    """Shortfall of the achieved price against the mid at the moment of sending, in basis points of the mid"""
    return 1e4 * (average_price - mid) / mid


def kyle_lambda(quantities, price_moves):
    """Least-squares slope through the origin of Delta p = lambda Q"""
    denominator = math.fsum(q * q for q in quantities)
    if denominator == 0:
        raise ValueError("Use at least one nonzero quantity.")
    return math.fsum(q * move for q, move in zip(quantities, price_moves)) / denominator
