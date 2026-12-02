"""Market agents, the strategies that set their behavior, and builders for agent groups

Every trader is an ``Agent``. Each session the market builds a read-only ``Session`` and asks each
agent for a stock order with ``order(session)``. On sessions that renew the calls it first asks
for ``settle(session)``, the agent's cash flow from option settlement and premiums. The market
books both sides of every flow: agents never change their own cash or shares, or the clearing
account's, inside ``order`` or ``settle``.

Strategy contract. A strategy (a response, risk, shock, hedge, or quote volatility function) must
depend only on its arguments and draw random numbers only from ``session.rng`` or the ``rng``
argument it receives. It must not keep mutable state, because ``simulate`` copies agents for each
run but shares functions and their closures between runs. Keep state that lasts across sessions
in fields of the agent: each run starts from a fresh copy of the configured agents.

An agent that reads ``session.noise_scale`` or ``session.parameters`` must list the parameters it
uses in the class attribute ``uses_parameters``, so the calibration estimates them.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
import random
from typing import Any, ClassVar

from .pricing import european_call


ARBITRAGEUR_COUNT = 40
ARBITRAGE_SCALE_RANGE = (0.015, 0.045)
NOISE_TRADER_COUNT = 40
DEALER_COUNT = 20
OPTION_UNITS = 2.0
RESERVED_GROUP_NAMES = frozenset({"clearing"})


@dataclass(frozen=True, slots=True, kw_only=True)
class Session:
    """What agents see in one session. The market builds it before any agent trades."""

    step: int
    spot: float
    log_gap: float
    volatility: float
    rate: float
    trade_cost: float
    volatility_floor: float
    quote_volatility: Callable[..., float]
    long_es: float
    short_es: float
    normal_es: float
    log_returns: Sequence[float]
    renew: bool
    settlement: float
    strike: float
    days_left: int
    noise_scale: float
    common_shock: float
    parameters: Any
    rng: random.Random
    _calls: dict = field(default_factory=dict, repr=False, compare=False)
    _quotes: dict = field(default_factory=dict, repr=False, compare=False)

    def call(self, sigma):
        """Return the price, delta, and gamma of the current call at the signal price.

        On a renewal session this is the new contract. ``settlement`` holds the expired contract's payoff.
        """
        quote = self._calls.get(sigma)
        if quote is None:
            quote = self._calls[sigma] = european_call(self.spot, self.strike, self.days_left, self.rate, sigma)
        return quote

    def quote(self, strategy, is_long):
        """Return ``call`` at the volatility that the quote strategy gives the buyer or the writer."""
        key = (strategy, is_long)
        quote = self._quotes.get(key)
        if quote is None:
            sigma = strategy(self.volatility, is_long, self.trade_cost, self.volatility_floor)
            quote = self._quotes[key] = self.call(sigma)
        return quote


class History(Sequence):
    """Read-only view of the log returns of completed sessions."""

    __slots__ = ("_values",)

    def __init__(self, values):
        self._values = values

    def __getitem__(self, index):
        return self._values[index]

    def __len__(self):
        return len(self._values)


@dataclass(slots=True, kw_only=True)
class Account:
    """Stock position and change in cash since inception."""

    shares: float = 0.0
    cash: float = 0.0

    def trade(self, shares, price, fee_rate=0.0):
        """Trade shares at the price, pay the fee, and return the fee."""
        fee = fee_rate * price * abs(shares)
        self.shares += shares
        self.cash -= shares * price + fee
        return fee


@dataclass(slots=True, kw_only=True)
class Agent(Account):
    """Base class for traders. Subclasses implement ``order`` and may override ``settle``."""

    uses_parameters: ClassVar[frozenset[str]] = frozenset()

    def order(self, session):
        """Return the signed number of shares to trade this session."""
        raise NotImplementedError

    def settle(self, session):
        """Return the agent's option cash flow on a renewal session. The market books it."""
        return 0.0


@dataclass(slots=True, kw_only=True)
class ClearingAccount(Account):
    """Fills the net stock order, takes the other side of the calls, and collects fees."""

    def fill(self, imbalance, price):
        self.trade(-imbalance, price)

    def receive(self, amount):
        self.cash += amount


# Arbitrageur strategies. A response maps the gap beyond the cost band to a share of capacity in [0, 1].

def linear_response(excess_gap, scale):
    """Use capacity in proportion to the excess gap, up to all of it at the response scale."""
    return min(1.0, excess_gap / scale)


def step_response(excess_gap, scale):
    """Use all capacity as soon as the gap leaves the cost band."""
    return 1.0 if excess_gap > 0 else 0.0


def tanh_response(excess_gap, scale):
    """Approach full capacity smoothly, with the response scale as the unit."""
    return math.tanh(excess_gap / scale)


# A risk strategy returns the loss rates (long, short) that limit capacity. Zero means no limit.

def historical_es(session):
    """Use historical expected shortfall, or the normal estimate until the risk window fills."""
    return session.long_es, session.short_es


def normal_es(session):
    """Use expected shortfall under a normal distribution at the prevailing volatility."""
    return session.normal_es, session.normal_es


def no_risk_limit(session):
    """Apply only the leverage and borrow limits."""
    return 0.0, 0.0


@dataclass(slots=True, kw_only=True)
class Arbitrageur(Agent):
    """Trades toward the reference value under the cost, capital, borrow, and risk limits."""

    response_scale: float
    capital: float = 250.0
    leverage: float = 1.0
    short_limit: float = 1.5
    risk_budget: float = 0.02
    response: Callable[[float, float], float] = linear_response
    risk: Callable[[Session], tuple[float, float]] = historical_es

    def equity(self, spot):
        """Return the endowment plus cash and the marked stock position, floored at zero."""
        return max(0.0, self.capital + self.cash + self.shares * spot)

    def order(self, session):
        gap = session.log_gap
        spot = session.spot
        excess_gap = max(0.0, abs(gap) - 2 * session.trade_cost)
        long_risk, short_risk = self.risk(session)
        risk = long_risk if gap >= 0 else short_risk
        limit = min(self.leverage, self.risk_budget / risk) if risk > 0 else self.leverage
        capacity = self.equity(spot) * (limit / spot)
        if gap < 0:
            capacity = min(capacity, self.short_limit)
        target = math.copysign(capacity * self.response(excess_gap, self.response_scale), gap)
        return target - self.shares


# Noise shocks take a random generator and return a draw with mean 0 and variance 1.

def gaussian_shock(rng):
    return rng.gauss(0, 1)


@dataclass(frozen=True, slots=True)
class StudentTShock:
    """Student-t draw with ``df`` degrees of freedom, scaled to unit variance."""

    df: float

    def __post_init__(self):
        if not self.df > 2:
            raise ValueError("Use more than 2 degrees of freedom so the variance is finite.")

    def __call__(self, rng):
        chi_square = 2 * rng.gammavariate(self.df / 2, 1.0)
        return rng.gauss(0, 1) / math.sqrt(chi_square / self.df) * math.sqrt((self.df - 2) / self.df)


@dataclass(slots=True, kw_only=True)
class NoiseTrader(Agent):
    """Trades on the shared demand shock plus its own shock, scaled by the session's noise activity."""

    uses_parameters: ClassVar[frozenset[str]] = frozenset({"noise_order_scale"})

    common_weight: float = 0.8
    own_weight: float = 0.6
    own_shock: Callable[[random.Random], float] = gaussian_shock

    def order(self, session):
        return session.noise_scale * (self.common_weight * session.common_shock
                                      + self.own_weight * self.own_shock(session.rng))


# Hedge strategies take the target stock position and the current one and return the order.

def full_hedge(target, shares):
    """Trade to the target every session."""
    return target - shares


@dataclass(frozen=True, slots=True)
class PartialHedge:
    """Close a fixed share of the distance to the target each session."""

    ratio: float

    def __post_init__(self):
        if not 0 < self.ratio <= 1:
            raise ValueError("Use a hedge ratio in (0, 1].")

    def __call__(self, target, shares):
        return self.ratio * (target - shares)


@dataclass(frozen=True, slots=True)
class BandHedge:
    """Trade to the target only when the position is more than ``width`` shares away."""

    width: float

    def __post_init__(self):
        if not self.width >= 0:
            raise ValueError("Use a nonnegative band width.")

    def __call__(self, target, shares):
        return target - shares if abs(target - shares) > self.width else 0.0


@dataclass(slots=True, kw_only=True)
class Dealer(Agent):
    """Holds calls, long or short, and hedges them in the stock.

    ``quote_volatility`` of ``None`` uses the market's quote volatility strategy.
    """

    option_units: float
    quote_volatility: Callable[..., float] | None = None
    hedge: Callable[[float, float], float] = full_hedge
    gamma: float = 0.0

    @property
    def is_long(self):
        return self.option_units > 0

    def quote(self, session):
        """Return the price, delta, and gamma of the call at this dealer's side of the quote."""
        strategy = session.quote_volatility if self.quote_volatility is None else self.quote_volatility
        return session.quote(strategy, self.option_units > 0)

    def settle(self, session):
        """Receive the expired calls' payoff and pay for the new calls at this dealer's quote."""
        price, _, _ = self.quote(session)
        return self.option_units * (session.settlement - price)

    def order(self, session):
        _, delta, gamma = self.quote(session)
        self.gamma = self.option_units * gamma
        return self.hedge(-self.option_units * delta, self.shares)


@dataclass(slots=True, kw_only=True)
class ShockTrader(Agent):
    """Sells a fixed quantity in one scheduled session."""

    step: int | None = None
    quantity: float = 0.0

    def order(self, session):
        return -self.quantity if session.step == self.step else 0.0


@dataclass(frozen=True, slots=True)
class AgentGroup:
    """Named group of agents. The CSV reports each group's order, shares, and cash."""

    name: str
    agents: Sequence[Agent]

    def __post_init__(self):
        object.__setattr__(self, "agents", tuple(self.agents))
        if not self.name or not self.name.replace("_", "").isalnum():
            raise ValueError("Use a group name of letters, digits, and underscores.")
        if self.name in RESERVED_GROUP_NAMES:
            raise ValueError(f"The group name {self.name!r} is reserved.")
        if not all(isinstance(agent, Agent) for agent in self.agents):
            raise TypeError(f"Group {self.name!r} must contain only Agent instances.")


def arbitrageurs(count=ARBITRAGEUR_COUNT, *, scales=ARBITRAGE_SCALE_RANGE, name="arbitrage", **fields):
    """Return arbitrageurs with response scales evenly spaced over the closed range ``scales``."""
    low, high = scales
    if count < 0 or low <= 0 or high < low:
        raise ValueError("Use a nonnegative count and positive scales in increasing order.")
    values = [low + (high - low) * i / (count - 1) for i in range(count)] if count > 1 else [low] * count
    return AgentGroup(name, [Arbitrageur(response_scale=scale, **fields) for scale in values])


def noise_traders(count=NOISE_TRADER_COUNT, *, name="noise", **fields):
    if count < 0:
        raise ValueError("Use a nonnegative count.")
    return AgentGroup(name, [NoiseTrader(**fields) for _ in range(count)])


def dealers(count=DEALER_COUNT, *, long_fraction=0.5, option_units=OPTION_UNITS, name="dealer", **fields):
    """Return dealers, long first. ``long_fraction`` of them hold long calls and the rest short calls."""
    if count < 0 or option_units <= 0:
        raise ValueError("Use a nonnegative count and positive option units.")
    if not math.isfinite(long_fraction) or not 0 <= long_fraction <= 1:
        raise ValueError("Use a long fraction from 0 to 1.")
    long_count = round(count * long_fraction)
    if not math.isclose(count * long_fraction, long_count, rel_tol=0, abs_tol=1e-10):
        raise ValueError("The long fraction must give a whole number of dealers.")
    return AgentGroup(name, [Dealer(option_units=option_units if index < long_count else -option_units, **fields)
                             for index in range(count)])


def shock_trader(step=None, quantity=0.0, *, name="shock"):
    """Return a group with one trader that sells ``quantity`` shares in session ``step``."""
    if (step is None) != (quantity == 0):
        raise ValueError("Supply a shock step together with a positive sell quantity.")
    if not math.isfinite(quantity) or quantity < 0:
        raise ValueError("Use a finite nonnegative sell quantity.")
    return AgentGroup(name, [ShockTrader(step=step, quantity=quantity)])
