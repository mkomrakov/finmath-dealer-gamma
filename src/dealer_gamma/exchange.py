"""Clear one session: the makers' book, the clearing account and the dealers' fixed point

Every taker sends one market order decided from the previous close, and every trade of the session settles at
one price S
1. Book: the net order Q walks the makers' quotes on the side it hits. A quote's price is its priority level,
   not the price of the trade: the best level fills first, and equal levels fill in the order the quotes were
   posted, that is, by maker index. Each maker fills at most the size he shows
2. Clearing: the clearing account takes the residual R that the book cannot fill, and the price moves by
   Kyle's linear impact in logs, S = P[t-1] exp(lambda R). When the book absorbs the whole order, R = 0 and
   S = P[t-1]

Dealers send hedge curves instead of numbers, so Q depends on S. ``solve_clearing`` finds the S at which
log S = log P[t-1] + lambda R(Q(S)), using the book that stood at the previous close
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math


GRID_STEP = 1e-3


@dataclass(frozen=True, slots=True)
class Quote:
    """A maker's two-sided quote, a side with zero size is withdrawn"""

    bid: float
    bid_size: float
    ask: float
    ask_size: float


def walk_book(net, quotes: Sequence[Quote]):
    """Fill a net taker order against the quotes and return the signed fill of each maker

    A buy (``net`` > 0) takes the asks from the lowest level up, a sell takes the bids from the highest level down,
    and makers at the same level fill in quote order. A maker's fill has the maker's sign: he sells to a buy
    """
    side = 1.0 if net > 0 else -1.0
    fills = [0.0] * len(quotes)
    left = abs(net)
    levels = sorted(range(len(quotes)), key=lambda i: side * (quotes[i].ask if side > 0 else quotes[i].bid))
    for index in levels:
        if left <= 0:
            break
        size = quotes[index].ask_size if side > 0 else quotes[index].bid_size
        take = min(left, max(size, 0.0))
        fills[index] = -side * take
        left -= take
    return fills


def book_residual(net, quotes: Sequence[Quote]):
    """The part of a net order that the book cannot fill and that goes to clearing"""
    ask_depth = math.fsum(max(quote.ask_size, 0.0) for quote in quotes)
    bid_depth = math.fsum(max(quote.bid_size, 0.0) for quote in quotes)
    return net - min(max(net, -bid_depth), ask_depth)


@dataclass(frozen=True, slots=True)
class Execution:
    """``maker_fills`` per maker, ``residual`` R, the clearing account's position changes by -R"""

    maker_fills: tuple[float, ...]
    book_volume: float
    residual: float
    price: float


def execute(net, quotes: Sequence[Quote], previous_price, impact):
    """Walk the book with the net order, give the residual to clearing and move the price by exp(impact R)"""
    fills = walk_book(net, quotes)
    residual = net + math.fsum(fills)
    return Execution(tuple(fills), math.fsum(abs(fill) for fill in fills), residual,
                     previous_price * math.exp(impact * residual))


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
