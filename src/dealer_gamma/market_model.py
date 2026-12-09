"""Simulate sessions with a standing order book and Leland option dealers."""

from collections import deque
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
from .exchange import GRID_STEP, book_levels, solve_clearing, walk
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

    def __post_init__(self):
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
    optimist_share: float | None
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


def taker_orders(value, price, log_closes, noise_order, crowd_order, *, crowd=True, fundamentalists=True,
                 chartists=True):
    """Return each taker group's order before clearing. A group that is switched off sends zero."""
    return {
        "fundamental": fundamental_order(value, price) if fundamentalists else 0.0,
        "chartist": chartist_order(log_closes) if chartists else 0.0,
        "noise": noise_order,
        "crowd": crowd_order if crowd else 0.0,
    }


def simulate(parameters, *, seed, long_fraction=0.5, units_per_dealer=1.0, with_dealers=True,
             steps=TOTAL_STEPS, maker_unload=MAKER_UNLOAD, crowd=True, fundamentalists=True, chartists=True,
             herding=HERDING):
    """Yield one record per session. Paired runs share the news, noise and crowd paths.

    ``crowd``, ``fundamentalists`` and ``chartists`` switch a taker group off: it sends no orders, while the random
    streams advance as before. ``herding=0`` removes copying but keeps the crowd's orders. Its count then starts from
    Binomial(N, 1/2), the stationary law of independent switching, so its sentiment path differs from the baseline.
    """
    if steps < 1:
        raise ValueError("Use a positive step count.")
    if not 0 <= maker_unload <= 1:
        raise ValueError("Use a maker unload fraction from 0 to 1.")
    if herding < 0:
        raise ValueError("Use a nonnegative herding rate.")
    news, noise, crowd_stream = (np.random.default_rng([seed, stream]) for stream in range(3))
    alpha = kirman_alpha(KIRMAN_COUNT, SWITCHING, herding)
    if math.isinf(alpha):
        optimists = int(crowd_stream.binomial(KIRMAN_COUNT, 0.5))
    else:
        optimists = round(KIRMAN_COUNT * crowd_stream.beta(alpha, alpha))
    taker_shares = dict.fromkeys(TAKER_GROUPS, 0.0)
    switches = dict(crowd=crowd, fundamentalists=fundamentalists, chartists=chartists)
    maker_inventory = np.zeros(MARKET_MAKER_COUNT)
    clearing_shares = 0.0

    price = INITIAL_SPOT
    start = math.log(price)
    log_value = start + parameters.initial_gap
    volatility = parameters.initial_volatility_annual
    returns = deque(maxlen=VOLATILITY_WINDOW)
    closes = deque([start], maxlen=max(CHARTIST_LOOKBACKS) + 1)

    if with_dealers:
        units, days_left = dealers(long_fraction, units_per_dealer, OPTION_TERM)
        log_strikes = np.full(len(units), start)
        dealer_shares = np.zeros(len(units))
        short_units = np.maximum(-units, 0)
        gross_units = float(np.abs(units).sum())

    for step in range(1, steps + 1):
        log_value += parameters.fundamental_drift_daily + parameters.fundamental_news_std_daily * news.standard_normal()
        value = math.exp(log_value)
        crowd_target = parameters.crowd_position * (2 * optimists - KIRMAN_COUNT)
        orders = taker_orders(value, price, closes, noise.normal(0.0, parameters.noise_flow_std),
                              crowd_target - taker_shares["crowd"], **switches)
        fixed = math.fsum(orders.values())
        book = book_levels(maker_quotes(price, maker_inventory), start, IMPACT)
        net, solution, residual, gamma = fixed, None, None, 0.0

        if with_dealers:
            expired = days_left == 0
            log_strikes[expired] = start
            days_left[expired] = OPTION_TERM
            offset, inverse_scale = hedge_terms(log_strikes, days_left, units, volatility,
                                                 parameters.risk_free_rate_annual, TRADE_COST, VOLATILITY_FLOOR)
            fixed_less_shares = fixed - float(dealer_shares.sum())

            def excess(log_price):
                target = hedge_position(log_price, units, offset, inverse_scale)
                return log_price - book.log_price(fixed_less_shares + float(target.sum()))

            max_order = abs(fixed) + gross_units + float(np.abs(dealer_shares).sum())
            bound = book.max_log_move + IMPACT * max_order + GRID_STEP
            certified = book.max_slope * NORMAL_PEAK * float(short_units @ inverse_scale) < 1
            solution = solve_clearing(excess, start, bound, certified=certified)
            dealer_shares = hedge_position(solution.log_price, units, offset, inverse_scale)
            net = fixed_less_shares + float(dealer_shares.sum())

        execution = walk(net, book)
        session_price = math.exp(execution.log_price)
        if solution is not None:
            residual = execution.log_price - solution.log_price
            if abs(residual) > CLEARING_TOLERANCE:
                raise ArithmeticError(f"Session {step}: execution misses the clearing price by {residual:.3g} in logs.")
            d1 = (execution.log_price + offset) * inverse_scale
            gamma = NORMAL_PEAK * float((units * inverse_scale) @ np.exp(-0.5 * d1**2)) / session_price
            days_left -= 1

        for name, order in orders.items():
            taker_shares[name] += order
        maker_inventory += execution.maker_fills
        unwind = -maker_unload * maker_inventory
        maker_inventory += unwind
        unload_order = float(unwind.sum())
        clearing_shares -= execution.residual + unload_order

        log_close = execution.log_price + IMPACT * unload_order
        log_return = log_close - start
        price, start = math.exp(log_close), log_close
        closes.append(log_close)
        returns.append(log_return)
        if len(returns) == VOLATILITY_WINDOW:
            mean = math.fsum(returns) / VOLATILITY_WINDOW
            variance = math.fsum((r - mean)**2 for r in returns) / (VOLATILITY_WINDOW - 1)
            volatility = math.sqrt(TRADING_DAYS * variance)

        optimists = sentiment(optimists, crowd_stream, herding=herding)
        shares = taker_shares.copy()
        if with_dealers:
            shares["dealer"] = float(dealer_shares.sum())
        shares["maker"] = float(maker_inventory.sum())
        yield MarketStep(
            step=step, price=price, log_return=log_return, volatility=volatility, optimist_share=optimists / KIRMAN_COUNT,
            fundamental_value=value, net_order=net, book_volume=execution.book_volume,
            clearing_volume=abs(execution.residual), clearing_shares=clearing_shares, dealer_gamma=gamma,
            clearing_certified=None if solution is None else solution.certified, clearing_residual=residual,
            shares=shares, session_price=session_price, vwap=execution.vwap,
        )


def write_csv(history, path):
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


def load_parameters(path=PARAMETERS_PATH):
    values = json.loads(Path(path).read_text(encoding="utf-8"))["parameters"]
    return Parameters(**values)
