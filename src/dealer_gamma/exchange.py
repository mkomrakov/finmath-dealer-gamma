"""Execute one session's market orders trade by trade

The session is a call auction: every taker has sent one market order, decided from the same pre-trade snapshot,
and the makers' quotes are the book that stood at the previous close
Execution has three venues, used in this order

1. Cross: buy volume B and sell volume A meet at the cross price for M = min(B, A) shares, every buyer fills
   the share M/B of his order and every seller the share M/A, so +10 against -7 crosses 7 shares and leaves +3
2. Book: the net remainder Q = B - A walks the makers' quotes on the side it hits, best price first, quotes at an
   equal price form one level, filled pro rata by displayed size, and each level is shared among the takers in
   proportion to what each still needs
3. Clearing: whatever the book cannot fill, R, trades with the clearing account at the reference price moved by
   the impact rule, P[t] = P[t-1] exp(impact(R)), Kyle's impact applied to the residual in logs

Because all decisions are simultaneous there is no time priority, ties are broken by pro rata allocation, so
the result does not depend on the order in which agents are listed

Dealers may send a demand curve instead of a number, ``solve_clearing`` then finds the reference price at which
the curves, the fixed orders and the impact rule agree, and the session executes once at that price
The map is continuous: the book is the one that stood at the previous close (the HFT's cancellation was decided then),
the residual R(Q) = Q - clip(Q, -bid depth, ask depth) is continuous and piecewise linear in the net order Q,
delta is continuous with at least one session to expiry, and both impact rules are continuous
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math


@dataclass(frozen=True, slots=True)
class Quote:
    """A maker's two-sided quote, a side with zero size is withdrawn"""

    bid: float
    bid_size: float
    ask: float
    ask_size: float


@dataclass(frozen=True, slots=True)
class Touch:
    """Best bid and ask with the total size quoted at each, ``None`` for an empty side"""

    bid: float | None
    bid_size: float
    ask: float | None
    ask_size: float

    @property
    def mid(self):
        return None if self.bid is None or self.ask is None else (self.bid + self.ask) / 2


EMPTY_TOUCH = Touch(None, 0.0, None, 0.0)


def best_touch(quotes: Sequence[Quote]) -> Touch:
    bids = [(quote.bid, quote.bid_size) for quote in quotes if quote.bid_size > 0]
    asks = [(quote.ask, quote.ask_size) for quote in quotes if quote.ask_size > 0]
    bid = max((price for price, _ in bids), default=None)
    ask = min((price for price, _ in asks), default=None)
    return Touch(
        bid, math.fsum(size for price, size in bids if price == bid),
        ask, math.fsum(size for price, size in asks if price == ask),
    )


@dataclass(frozen=True, slots=True)
class Fill:
    """One fill of one account, ``quantity`` is signed from that account's side: positive means it bought"""

    account: int
    is_maker: bool
    quantity: float
    price: float
    venue: str


@dataclass(frozen=True, slots=True)
class ClosingBook:
    quotes: tuple[Quote, ...]
    touch: Touch
    fills: tuple[Fill, ...] = ()
    volume: float = 0.0
    last_price: float | None = None


def uncross_book(quotes: Sequence[Quote]) -> ClosingBook:
    """Match crossing maker quotes by price, with pro rata fills at each level."""
    touch = best_touch(quotes)
    if touch.bid is None or touch.ask is None or touch.bid <= touch.ask:
        return ClosingBook(tuple(quotes), touch)

    bids = iter(_levels(quotes, -1))
    asks = iter(_levels(quotes, 1))
    bid = next(bids, None)
    ask = next(asks, None)
    bid_sizes = [quote.bid_size for quote in quotes]
    ask_sizes = [quote.ask_size for quote in quotes]
    fills = []
    volume = 0.0
    last_price = None
    while bid is not None and ask is not None and bid[0] > ask[0]:
        bid_price, buyers = bid
        ask_price, sellers = ask
        buy_size = math.fsum(bid_sizes[index] for index, _ in buyers)
        sell_size = math.fsum(ask_sizes[index] for index, _ in sellers)
        crossed = min(buy_size, sell_size)
        last_price = (bid_price + ask_price) / 2
        for side, level, sizes, total in ((1, buyers, bid_sizes, buy_size), (-1, sellers, ask_sizes, sell_size)):
            ratio = crossed / total
            for index, _ in level:
                taken = sizes[index] * ratio
                sizes[index] -= taken
                fills.append(Fill(index, True, side * taken, last_price, "maker_cross"))
        volume += crossed
        if crossed == buy_size:
            bid = next(bids, None)
        if crossed == sell_size:
            ask = next(asks, None)

    standing = tuple(replace(quote, bid_size=bid_size, ask_size=ask_size)
                     for quote, bid_size, ask_size in zip(quotes, bid_sizes, ask_sizes))
    return ClosingBook(standing, best_touch(standing), tuple(fills), volume, last_price)


@dataclass(frozen=True, slots=True)
class Execution:
    fills: tuple[Fill, ...]
    clearing_quantity: float
    clearing_price: float
    reference_price: float
    crossed_volume: float
    book_volume: float
    clearing_volume: float
    last_price: float | None
    vwap: float | None


def execute(orders: Sequence[float], quotes: Sequence[Quote], *, cross_price: float, reference_price: float,
            impact: Callable[[float], float]) -> Execution:
    """Fill ``orders`` (signed shares, one per taker) against ``quotes`` (one per maker)"""
    buy = math.fsum(order for order in orders if order > 0)
    sell = -math.fsum(order for order in orders if order < 0)
    crossed = min(buy, sell)
    fills = []
    last_price = None
    if crossed > 0:
        for index, order in enumerate(orders):
            if order:
                fills.append(Fill(index, False, order * crossed / (buy if order > 0 else sell), cross_price, "cross"))
        last_price = cross_price

    side = 1.0 if buy > sell else -1.0
    remaining = {index: order - order * crossed / (buy if order > 0 else sell)
                 for index, order in enumerate(orders) if order * side > 0}
    left = abs(buy - sell)
    book_volume = 0.0
    for price, makers in _levels(quotes, side):
        if left <= 0:
            break
        level_size = math.fsum(size for _, size in makers)
        take = min(left, level_size)
        needed = math.fsum(abs(value) for value in remaining.values())
        for index, size in makers:
            fills.append(Fill(index, True, -side * take * size / level_size, price, "book"))
        for index, value in remaining.items():
            share = take * abs(value) / needed
            fills.append(Fill(index, False, side * share, price, "book"))
            remaining[index] = value - side * share
        left = 0.0 if take == left else left - take
        book_volume += take
        last_price = price

    clearing_quantity = 0.0
    new_reference = reference_price
    if left > 0:
        residual = side * left
        new_reference = reference_price * math.exp(impact(residual))
        needed = math.fsum(abs(value) for value in remaining.values())
        for index, value in remaining.items():
            fills.append(Fill(index, False, side * left * abs(value) / needed, new_reference, "clearing"))
        clearing_quantity = -residual
        last_price = new_reference

    taker_fills = [(fill.price, fill.quantity) for fill in fills if not fill.is_maker]
    volume = math.fsum(abs(quantity) for _, quantity in taker_fills)
    average = math.fsum(price * abs(quantity) for price, quantity in taker_fills) / volume if volume else None
    return Execution(
        fills=tuple(fills), clearing_quantity=clearing_quantity, clearing_price=new_reference,
        reference_price=new_reference, crossed_volume=crossed, book_volume=book_volume, clearing_volume=left,
        last_price=last_price, vwap=average,
    )


def book_residual(net, quotes: Sequence[Quote]):
    """The part of a net order ``net`` that the quotes cannot fill and that goes to clearing"""
    ask_depth = math.fsum(quote.ask_size for quote in quotes if quote.ask_size > 0)
    bid_depth = math.fsum(quote.bid_size for quote in quotes if quote.bid_size > 0)
    return net - min(max(net, -bid_depth), ask_depth)


@dataclass(frozen=True, slots=True)
class Clearing:
    """How the session's clearing log price was found

    ``certified`` is true when the excess is strictly increasing, so the root is the only one, ``bracket`` is the
    interval with a sign change that bisection started from, and ``residual`` is the excess at the root
    """

    log_price: float
    residual: float
    bracket: tuple[float, float]
    evaluations: int
    certified: bool


def solve_clearing(excess: Callable[[float], float], start: float, *, certified: bool, grid: float = 1e-3,
                   near: float = 0.2, width: float = 3.0, tolerance: float = 1e-12) -> Clearing:
    """Find the clearing log price: a root of ``excess``, which is continuous and tends to +/-inf with x

    The search starts at the previous reference log price and moves the way the excess pushes the price (down
    when the excess is positive), as a tatonnement would, and keeps the first sign change it meets
    With ``certified`` the excess is strictly increasing and the root unique, so the step doubles from ``grid``
    Otherwise several roots are possible (a short book beyond g_crit) and the search steps by ``grid`` up to
    ``near`` before doubling: the price stops at the first clearing price on its way, and when that branch has
    vanished it jumps to the next one
    Two roots closer together than one step can be passed over, they cancel in sign and do not stop the price
    """
    value = excess(start)
    evaluations = 1
    if value == 0:
        return Clearing(start, 0.0, (start, start), evaluations, certified)
    direction = -1.0 if value > 0 else 1.0
    previous, offset, step = 0.0, grid, grid
    while True:
        if offset > width:
            raise ArithmeticError(f"No clearing price within {width} of the previous log price.")
        current = excess(start + direction * offset)
        evaluations += 1
        if (current > 0) != (value > 0) or current == 0:
            break
        previous = offset
        if certified or offset >= near:
            step *= 2
        offset += step
    low, high = sorted((start + direction * previous, start + direction * offset))
    low_value, high_value = excess(low), excess(high)
    evaluations += 2
    if not low_value <= 0 <= high_value:
        raise ArithmeticError("The clearing bracket has no sign change from negative to positive.")
    bracket = (low, high)
    while high - low > tolerance:
        middle = (low + high) / 2
        evaluations += 1
        if excess(middle) < 0:
            low = middle
        else:
            high = middle
    root = (low + high) / 2
    return Clearing(root, excess(root), bracket, evaluations + 1, certified)


def _levels(quotes, side):
    """Group the quotes on the side that a net order of sign ``side`` hits, best price first"""
    levels = {}
    for index, quote in enumerate(quotes):
        price, size = (quote.ask, quote.ask_size) if side > 0 else (quote.bid, quote.bid_size)
        if size > 0:
            levels.setdefault(price, []).append((index, size))
    return sorted(levels.items(), key=lambda item: item[0] * side)
