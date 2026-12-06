"""Market participants and the view through which they see the previous close

Takers (fundamentalist, chartist, noise trader, Kirman trader) return a market order from ``order(view)``
A dealer returns a hedge curve, his order as a function of the session's price
A market maker returns a two-sided quote around the last price
Every decision of a session reads the same view of the previous close, so the decisions are simultaneous
An agent draws random numbers only from ``self.rng``, which the market seeds from the run seed and the agent's key
"""

from dataclasses import dataclass, field
import math
import random
from typing import ClassVar

from .exchange import Quote
from .pricing import TRADING_DAYS, european_call, leland_volatility, normal_pdf


FUNDAMENTALIST_COUNT = CHARTIST_COUNT = NOISE_TRADER_COUNT = DEALER_COUNT = MARKET_MAKER_COUNT = 40
KIRMAN_COUNT = 100
SWITCHING = 0.0005
HERDING = 0.8
FUNDAMENTALIST_STRENGTH = 2.5
CHARTIST_STRENGTH = 1.0
CHARTIST_LOOKBACK = 5
MAKER_DEPTH = 4.0
MAKER_INVENTORY = 24.0
MAKER_HALF_SPREAD = 0.03
MAKER_SKEW = 0.05
MAX_SKEW_SHARE = 0.9


@dataclass(frozen=True, slots=True, kw_only=True)
class View:
    """The previous close: price, the fundamental value (read only by fundamentalists), the last returns,
    realized volatility, the crowd's optimist share and the rate"""

    step: int
    price: float
    value: float
    log_returns: tuple[float, ...]
    volatility: float
    sentiment: float | None
    rate: float


@dataclass(slots=True, kw_only=True)
class Agent:
    """Base class: ``shares`` is the stock position, the market books every fill"""

    key: str
    shares: float = 0.0
    rng: random.Random | None = field(default=None, repr=False, compare=False)
    kind: ClassVar[str] = "agent"

    def order(self, view):
        """Return the signed number of shares to trade this session"""
        raise NotImplementedError


@dataclass(slots=True, kw_only=True)
class Fundamentalist(Agent):
    """Order D = a (V* - p), ``strength`` a in shares per dollar"""

    kind: ClassVar[str] = "fundamentalist"
    strength: float

    def order(self, view):
        return self.strength * (view.value - view.price)


@dataclass(slots=True, kw_only=True)
class Chartist(Agent):
    """Order D = b sign(p[t-1] - p[t-1-tau]), ``strength`` b shares, ``lookback`` tau sessions"""

    kind: ClassVar[str] = "chartist"
    strength: float
    lookback: int = CHARTIST_LOOKBACK

    def order(self, view):
        if len(view.log_returns) < self.lookback:
            return 0.0
        move = math.fsum(view.log_returns[-self.lookback:])
        return self.strength * ((move > 0) - (move < 0))


@dataclass(slots=True, kw_only=True)
class NoiseTrader(Agent):
    """Order sigma_n z with z standard normal"""

    kind: ClassVar[str] = "noise"
    flow_std: float

    def order(self, view):
        assert self.rng is not None, "The market seeds every agent's rng."
        return self.flow_std * self.rng.gauss(0.0, 1.0)


@dataclass(slots=True, kw_only=True)
class KirmanTrader(Agent):
    """Optimist or pessimist holding +/- ``position`` shares, trades to that position

    Views change between sessions through the Kirman process, which the market runs by Gillespie: each trader
    changes his mind alone at rate ``switching`` (eps) and copies a trader he meets at rate ``herding`` (h) times
    the share holding the other view
    """

    kind: ClassVar[str] = "kirman"
    position: float
    optimist: bool = True
    switching: float = SWITCHING
    herding: float = HERDING

    def order(self, view):
        return (self.position if self.optimist else -self.position) - self.shares


@dataclass(slots=True, kw_only=True)
class Dealer(Agent):
    """Holds ``option_units`` calls (negative when short) and hedges with -n Delta shares at Leland's volatility

    ``initial_term`` is the length of his first contract, which staggers expiries across dealers
    """

    kind: ClassVar[str] = "dealer"
    option_units: float
    initial_term: int
    strike: float | None = None
    days_left: int = 0
    gamma: float = 0.0

    def roll(self, price, term):
        """Open a new at-the-money call at the previous close when the old one has expired"""
        if self.days_left == 0:
            self.days_left = self.initial_term if self.strike is None else term
            self.strike = price

    def hedge_curve(self, view, trade_cost, floor):
        assert self.strike is not None, "The market rolls every dealer into a contract before he hedges."
        sigma = leland_volatility(view.volatility, self.option_units > 0, trade_cost, floor)
        return HedgeCurve(units=self.option_units, strike=self.strike, days_left=self.days_left, rate=view.rate,
                          sigma=sigma, shares=self.shares)


@dataclass(frozen=True, slots=True)
class HedgeCurve:
    """A dealer's order as a function of the session's price S, fixed from the previous close

    order(S) = -n Delta(S) - shares
    """

    units: float
    strike: float
    days_left: int
    rate: float
    sigma: float
    shares: float

    def __post_init__(self):
        if self.days_left < 1:
            raise ValueError("A hedge curve needs at least one session to expiry, where delta is continuous.")

    def order(self, price):
        _, delta, _ = european_call(price, self.strike, self.days_left, self.rate, self.sigma)
        return -self.units * delta - self.shares

    def gamma(self, price):
        return self.units * european_call(price, self.strike, self.days_left, self.rate, self.sigma)[2]

    def max_log_slope(self):
        """The largest d order / d log S, |n| phi(0)/(sigma sqrt(tau)) for a short book and 0 for a long one"""
        if self.units >= 0:
            return 0.0
        return -self.units * normal_pdf(0.0) / (self.sigma * math.sqrt(self.days_left / TRADING_DAYS))


@dataclass(slots=True, kw_only=True)
class MarketMaker(Agent):
    """Quotes S - s/2 - theta I and S + s/2 - theta I around the last price S

    ``half_spread`` is s/2 and ``skew`` theta in dollars per share of inventory I. The shift theta I is capped at
    ``MAX_SKEW_SHARE`` of s/2, so bid < S < ask. Each side shows at most ``size`` and only what keeps |I| within
    ``inventory_limit``: at the limit the side that would add to the inventory is withdrawn
    """

    kind: ClassVar[str] = "market_maker"
    half_spread: float
    skew: float
    size: float
    inventory_limit: float

    def quote(self, price):
        cap = MAX_SKEW_SHARE * self.half_spread
        center = price - min(max(self.skew * self.shares, -cap), cap)
        return Quote(
            bid=center - self.half_spread, bid_size=min(self.size, max(0.0, self.inventory_limit - self.shares)),
            ask=center + self.half_spread, ask_size=min(self.size, max(0.0, self.inventory_limit + self.shares)),
        )


def _spread(count, total, width):
    """Split ``total`` over ``count`` agents evenly spaced in [(1 - width) mean, (1 + width) mean]"""
    mean = total / count
    return [mean * (1 - width + 2 * width * i / (count - 1)) for i in range(count)]


def dealers(long_fraction, units_per_dealer, term, count=DEALER_COUNT):
    """Dealers with staggered first expiries, the long positions spread across that fixed schedule"""
    if not 0 <= long_fraction <= 1 or units_per_dealer <= 0:
        raise ValueError("Use a long fraction from 0 to 1 and positive units per dealer.")
    long_count = round(count * long_fraction)
    if not math.isclose(count * long_fraction, long_count, abs_tol=1e-10):
        raise ValueError("The long fraction must give a whole number of dealers.")
    agents = []
    for index in range(count):
        is_long = (index + 1) * long_count // count > index * long_count // count
        agents.append(Dealer(key=f"dealer-{index:03d}", option_units=units_per_dealer if is_long else -units_per_dealer,
                             initial_term=term - (index * term) // count))
    return agents


def build_market(parameters, *, long_fraction=0.5, units_per_dealer=1.0, with_dealers=True, option_term=30):
    """Return the agent groups of the baseline market: 100 Kirman traders and 40 of each other type"""
    groups = {
        "fundamental": [Fundamentalist(key=f"fundamental-{i:03d}", strength=a)
                        for i, a in enumerate(_spread(FUNDAMENTALIST_COUNT, FUNDAMENTALIST_STRENGTH, 0.5))],
        "chartist": [Chartist(key=f"chartist-{i:03d}", strength=CHARTIST_STRENGTH / CHARTIST_COUNT)
                     for i in range(CHARTIST_COUNT)],
        "noise": [NoiseTrader(key=f"noise-{i:03d}", flow_std=parameters.noise_flow_std / math.sqrt(NOISE_TRADER_COUNT))
                  for i in range(NOISE_TRADER_COUNT)],
        "crowd": [KirmanTrader(key=f"crowd-{i:03d}", position=parameters.crowd_position) for i in range(KIRMAN_COUNT)],
    }
    if with_dealers:
        groups["dealer"] = dealers(long_fraction, units_per_dealer, option_term)
    groups["maker"] = [MarketMaker(key=f"maker-{i:03d}", half_spread=MAKER_HALF_SPREAD,
                                   skew=MAKER_SKEW * MARKET_MAKER_COUNT, size=MAKER_DEPTH / MARKET_MAKER_COUNT,
                                   inventory_limit=MAKER_INVENTORY / MARKET_MAKER_COUNT)
                       for i in range(MARKET_MAKER_COUNT)]
    return groups
