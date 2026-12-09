"""Simulate sessions with a standing order book and Leland option dealers."""

from collections import deque
from collections.abc import Iterable, Iterator, Sequence
import csv
from dataclasses import dataclass, field, fields
import json
import math
from pathlib import Path

import numpy as np

from . import PROJECT_ROOT
from .agents import (
    CHARTIST_LOOKBACKS, HERDING, KIRMAN_COUNT, MARKET_MAKER_COUNT, SWITCHING, chartist_order, dealers,
    fundamental_order, hedge_position, hedge_terms, maker_quotes, sentiment,
)
from .exchange import GRID_STEP, Book, Clearing, book_levels, solve_clearing, walk
from .facts import kirman_alpha
from .pricing import TRADING_DAYS, normal_pdf


BURN_IN = 200
ANALYSIS_STEPS = 1_200
TOTAL_STEPS = BURN_IN + ANALYSIS_STEPS
PARAMETERS_PATH = PROJECT_ROOT / "calibrated_parameters.json"

IMPACT = 0.001
TRADE_COST = 0.001
INITIAL_SPOT = 100.0
INITIAL_GAP = 0.1
MAKER_UNLOAD = 0.5
OPTION_TERM = 30
VOLATILITY_WINDOW = 20
VOLATILITY_FLOOR = 0.05
CLEARING_TOLERANCE = 1e-9
NORMAL_PEAK = normal_pdf(0.0)


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    fundamental_news_std_daily: float
    noise_flow_std: float
    crowd_position: float
    fundamental_drift_daily: float
    risk_free_rate_annual: float
    initial_volatility_annual: float
    initial_gap: float = 0.0

    def __post_init__(self) -> None:
        if not all(math.isfinite(getattr(self, item.name)) for item in fields(self)):
            raise ValueError("Use finite model parameters.")
        if self.fundamental_news_std_daily < 0 or self.initial_volatility_annual <= 0:
            raise ValueError("Use nonnegative news volatility and positive initial market volatility.")
        if self.noise_flow_std < 0 or self.crowd_position < 0:
            raise ValueError("Use a nonnegative noise flow and crowd position.")


@dataclass(frozen=True, slots=True)
class MarketStep:
    step: int
    price: float
    log_return: float
    volatility: float
    optimist_share: float
    fundamental_value: float
    net_order: float
    book_volume: float
    clearing_volume: float
    clearing_shares: float
    dealer_gamma: float
    clearing_certified: bool | None
    clearing_residual: float | None
    shares: dict[str, float] = field(compare=True)
    session_price: float
    vwap: float | None


MARKET_COLUMNS = tuple(item.name for item in fields(MarketStep) if item.name != "shares")
TAKER_GROUPS = ("fundamental", "chartist", "noise", "crowd")


def taker_orders(value: float, price: float, log_closes: Sequence[float], noise_order: float, crowd_order: float, *,
                 crowd: bool = True, fundamentalists: bool = True, chartists: bool = True) -> dict[str, float]:
    """Return each taker group's order before clearing. A group that is switched off sends zero."""
    return {
        "fundamental": fundamental_order(value, price) if fundamentalists else 0.0,
        "chartist": chartist_order(log_closes) if chartists else 0.0,
        "noise": noise_order,
        "crowd": crowd_order if crowd else 0.0,
    }


@dataclass(slots=True)
class DealerDesk:
    """Option dealers who delta-hedge calls with Leland volatility and roll each expired call at the money."""

    units: np.ndarray
    days_left: np.ndarray
    log_strikes: np.ndarray
    shares: np.ndarray
    offset: np.ndarray
    inverse_scale: np.ndarray

    @classmethod
    def open(cls, long_fraction: float, units_per_dealer: float, log_spot: float) -> "DealerDesk":
        units, days_left = dealers(long_fraction, units_per_dealer, OPTION_TERM)
        zeros = np.zeros(len(units))
        return cls(units, days_left, np.full(len(units), log_spot), zeros, zeros, zeros)

    def clear(self, fixed: float, book: Book, log_spot: float, volatility: float, rate: float) -> tuple[Clearing, float]:
        """Roll expired calls, solve for the log price at which the hedges clear, and move the hedges there.

        Return the solution and the net order sent to the book: ``fixed`` plus the change in hedge positions.
        """
        expired = self.days_left == 0
        self.log_strikes[expired] = log_spot
        self.days_left[expired] = OPTION_TERM
        units = self.units
        offset, inverse_scale = hedge_terms(self.log_strikes, self.days_left, units, volatility, rate, TRADE_COST,
                                            VOLATILITY_FLOOR)
        fixed_less_shares = fixed - float(self.shares.sum())

        def excess(log_price: float) -> float:
            target = hedge_position(log_price, units, offset, inverse_scale)
            return log_price - book.log_price(fixed_less_shares + float(target.sum()))

        max_order = abs(fixed) + float(np.abs(units).sum()) + float(np.abs(self.shares).sum())
        bound = book.max_log_move + IMPACT * max_order + GRID_STEP
        certified = book.max_slope * NORMAL_PEAK * float(np.maximum(-units, 0) @ inverse_scale) < 1
        solution = solve_clearing(excess, log_spot, bound, certified=certified)
        self.offset, self.inverse_scale = offset, inverse_scale
        self.shares = hedge_position(solution.log_price, units, offset, inverse_scale)
        return solution, fixed_less_shares + float(self.shares.sum())

    def settle(self, solution: Clearing, log_price: float, price: float) -> tuple[float, float]:
        """Check that the execution landed on the clearing price, then age the calls by one session.

        Return the clearing residual in logs and the dealers' net gamma at the session price.
        """
        residual = log_price - solution.log_price
        if abs(residual) > CLEARING_TOLERANCE:
            raise ArithmeticError(f"Execution misses the clearing price by {residual:.3g} in logs.")
        d1 = (log_price + self.offset) * self.inverse_scale
        gamma = NORMAL_PEAK * float((self.units * self.inverse_scale) @ np.exp(-0.5 * d1**2)) / price
        self.days_left -= 1
        return residual, gamma


def initial_optimists(rng: np.random.Generator, herding: float) -> int:
    """Draw the starting optimist count from the stationary law of the crowd: Beta-binomial, or Binomial(N, 1/2)
    when there is no herding."""
    alpha = kirman_alpha(KIRMAN_COUNT, SWITCHING, herding)
    if math.isinf(alpha):
        return rng.binomial(KIRMAN_COUNT, 0.5)
    return round(KIRMAN_COUNT * rng.beta(alpha, alpha))


def unload_makers(inventory: np.ndarray, fills: np.ndarray, fraction: float) -> float:
    """Book the session's fills into maker ``inventory`` in place, then sell back ``fraction`` of it.

    Return the total unload order.
    """
    inventory += fills
    unwind = -fraction * inventory
    inventory += unwind
    return float(unwind.sum())


def realized_volatility(returns: Sequence[float]) -> float:
    """Annualized sample standard deviation of daily log returns."""
    mean = math.fsum(returns) / len(returns)
    variance = math.fsum((r - mean)**2 for r in returns) / (len(returns) - 1)
    return math.sqrt(TRADING_DAYS * variance)


def simulate(parameters: Parameters, *, seed: int, long_fraction: float = 0.5, units_per_dealer: float = 1.0,
             with_dealers: bool = True, steps: int = TOTAL_STEPS, maker_unload: float = MAKER_UNLOAD,
             crowd: bool = True, fundamentalists: bool = True, chartists: bool = True,
             herding: float = HERDING) -> Iterator[MarketStep]:
    """Yield one record per session. Paired runs share the news, noise and crowd paths.

    ``crowd``, ``fundamentalists`` and ``chartists`` switch a taker group off: it sends no orders, while the random
    streams advance as before. ``herding=0`` removes copying but keeps the crowd's orders. Its count then starts from
    Binomial(N, 1/2), the stationary law of independent switching, so its sentiment path differs from the baseline.
    """
    if steps < 1 or not 0 <= maker_unload <= 1 or herding < 0:
        raise ValueError("Use a positive step count, a maker unload fraction from 0 to 1 and nonnegative herding.")
    news, noise, crowd_stream = (np.random.default_rng([seed, stream]) for stream in range(3))
    optimists = initial_optimists(crowd_stream, herding)
    switches = dict(crowd=crowd, fundamentalists=fundamentalists, chartists=chartists)
    taker_shares = dict.fromkeys(TAKER_GROUPS, 0.0)
    maker_inventory = np.zeros(MARKET_MAKER_COUNT)
    clearing_shares = 0.0
    price, start = INITIAL_SPOT, math.log(INITIAL_SPOT)
    log_value = start + parameters.initial_gap
    volatility = parameters.initial_volatility_annual
    returns: deque[float] = deque(maxlen=VOLATILITY_WINDOW)
    closes = deque([start], maxlen=max(CHARTIST_LOOKBACKS) + 1)
    desk = DealerDesk.open(long_fraction, units_per_dealer, start) if with_dealers else None

    for step in range(1, steps + 1):
        log_value += parameters.fundamental_drift_daily + parameters.fundamental_news_std_daily * news.standard_normal()
        value = math.exp(log_value)
        crowd_target = parameters.crowd_position * (2 * optimists - KIRMAN_COUNT)
        orders = taker_orders(value, price, closes, noise.normal(0.0, parameters.noise_flow_std),
                              crowd_target - taker_shares["crowd"], **switches)
        net = math.fsum(orders.values())
        book = book_levels(maker_quotes(price, maker_inventory), start, IMPACT)
        solution, residual, gamma = None, None, 0.0
        if desk is not None:
            solution, net = desk.clear(net, book, start, volatility, parameters.risk_free_rate_annual)

        execution = walk(net, book)
        session_price = math.exp(execution.log_price)
        if desk is not None and solution is not None:
            residual, gamma = desk.settle(solution, execution.log_price, session_price)

        for name, order in orders.items():
            taker_shares[name] += order
        unload_order = unload_makers(maker_inventory, execution.maker_fills, maker_unload)
        clearing_shares -= execution.residual + unload_order

        log_close = execution.log_price + IMPACT * unload_order
        log_return = log_close - start
        price, start = math.exp(log_close), log_close
        closes.append(log_close)
        returns.append(log_return)
        if len(returns) == VOLATILITY_WINDOW:
            volatility = realized_volatility(returns)
        optimists = sentiment(optimists, crowd_stream, herding=herding)

        dealer_shares = {} if desk is None else {"dealer": float(desk.shares.sum())}
        shares = {**taker_shares, **dealer_shares, "maker": float(maker_inventory.sum())}
        yield MarketStep(
            step=step, price=price, log_return=log_return, volatility=volatility, optimist_share=optimists / KIRMAN_COUNT,
            fundamental_value=value, net_order=net, book_volume=execution.book_volume,
            clearing_volume=abs(execution.residual), clearing_shares=clearing_shares, dealer_gamma=gamma,
            clearing_certified=None if solution is None else solution.certified, clearing_residual=residual,
            shares=shares, session_price=session_price, vwap=execution.vwap,
        )


def write_csv(history: Iterable[MarketStep], path: str | Path) -> int:
    """Write market records to a CSV file and return the number of rows

    Columns are the market fields, then ``<group>_shares`` for each agent group and ``in_analysis``
    Empty cells mark undefined values, such as the clearing certificate of a market without dealers
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        for record in history:
            if rows == 0:
                writer.writerow([*MARKET_COLUMNS, *(f"{name}_shares" for name in record.shares), "in_analysis"])
            values = [getattr(record, column) for column in MARKET_COLUMNS]
            writer.writerow([*("" if value is None else value for value in values), *record.shares.values(),
                             int(record.step > BURN_IN)])
            rows += 1
    return rows


def load_parameters(path: str | Path = PARAMETERS_PATH) -> Parameters:
    values = json.loads(Path(path).read_text(encoding="utf-8"))["parameters"]
    return Parameters(**values)
