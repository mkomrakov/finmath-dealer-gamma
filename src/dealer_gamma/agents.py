"""Market participants and the views through which they observe the market

Every agent sees one frozen view, built by the market from the snapshot taken before the session trades
A view holds only numbers, tuples and the pricing helpers a dealer needs

The fundamental value reaches a fundamentalist only as his own noisy estimate
Takers (fundamentalist, chartist, noise trader, Kirman trader, option dealer) return a market order from ``order(view)``
Makers (market maker, high-frequency trader) return a two-sided quote from ``quote(view)``
Because every decision in a session reads the same snapshot, the decisions are simultaneous

Strategy contract
An agent draws random numbers only from ``self.rng``, which the market seeds per run from the run seed and the agent's ``key``
State that lasts across sessions lives in the agent's own fields, each run starts from a fresh copy of the configured agents
``order``, ``quote`` and ``settle`` return amounts and leave the accounts alone: the market books both sides of every trade

An agent that reads ``view.parameter(name)`` lists ``name`` in ``uses_parameters``, calibration estimates exactly those parameters
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
import random
from typing import ClassVar

from .exchange import Quote, Touch
from .pricing import TRADING_DAYS, european_call, normal_pdf


FUNDAMENTALIST_COUNT = CHARTIST_COUNT = NOISE_TRADER_COUNT = DEALER_COUNT = 40
MARKET_MAKER_COUNT = HFT_COUNT = 40
KIRMAN_COUNT = 100
RESERVED_GROUP_NAMES = frozenset({"clearing", "external"})


@dataclass(frozen=True, slots=True, kw_only=True)
class View:
    """The session number and the calibrated parameters that the agent declares"""

    step: int
    parameters: tuple[tuple[str, float], ...] = ()

    def parameter(self, name):
        for key, value in self.parameters:
            if key == name:
                return value
        raise KeyError(f"{name!r} is not among the parameters this agent declares in uses_parameters.")


@dataclass(frozen=True, slots=True, kw_only=True)
class PublicView(View):
    """Public market data: the last closing price, past log returns, realized volatility, the rate and the cost"""

    price: float
    log_returns: tuple[float, ...]
    volatility: float
    rate: float
    trade_cost: float


@dataclass(frozen=True, slots=True, kw_only=True)
class FundamentalView(PublicView):
    """Public data plus the fundamentalist's own value estimate and expected shortfall of each side"""

    value_estimate: float
    long_es: float
    short_es: float
    normal_long_es: float
    normal_short_es: float


@dataclass(frozen=True, slots=True, kw_only=True)
class CrowdView(View):
    """The share of optimists in the crowd at the previous close"""

    sentiment: float


@dataclass(frozen=True, slots=True, kw_only=True)
class DealerView(PublicView):
    """Public data plus the dealer's own contract and the quote volatility rule"""

    strike: float
    days_left: int
    renew: bool
    settlement: float
    quote_volatility: Callable[..., float]
    volatility_floor: float

    def call(self, sigma):
        """Price, delta and gamma of the dealer's current call at the last closing price"""
        return european_call(self.price, self.strike, self.days_left, self.rate, sigma)

    def quote_sigma(self, strategy: Callable[[float, bool, float, float], float], is_long):
        """The volatility that the quote strategy gives the buyer or the writer"""
        return strategy(self.volatility, is_long, self.trade_cost, self.volatility_floor)

    def quote(self, strategy, is_long):
        """``call`` at the volatility that the quote strategy gives the buyer or the writer"""
        return self.call(self.quote_sigma(strategy, is_long))


@dataclass(frozen=True, slots=True, kw_only=True)
class MakerView(View):
    """The reference price P around which quotes are set, the maker's inventory is his own ``shares``"""

    reference_price: float


@dataclass(frozen=True, slots=True, kw_only=True)
class HFTView(MakerView):
    """The market makers' touch and the aggregate net taker flow, both of the session that just closed"""

    touch: Touch
    flow: float


@dataclass(slots=True, kw_only=True)
class Account:
    """Stock position and change in cash since inception"""

    shares: float = 0.0
    cash: float = 0.0

    def trade(self, shares, price, fee_rate=0.0):
        """Trade shares at the price, pay the fee, and return the fee"""
        fee = fee_rate * price * abs(shares)
        self.shares += shares
        self.cash -= shares * price + fee
        return fee


@dataclass(slots=True, kw_only=True)
class ClearingAccount(Account):
    """Fills what the book cannot, takes the other side of the calls, and collects fees"""

    def receive(self, amount):
        self.cash += amount


@dataclass(slots=True, kw_only=True)
class Agent(Account):
    """Base class, ``kind`` names the agent type for the population check"""

    key: str = ""
    rng: random.Random | None = field(default=None, repr=False, compare=False)
    uses_parameters: ClassVar[frozenset[str]] = frozenset()
    view: ClassVar[type[View]] = PublicView
    is_maker: ClassVar[bool] = False
    kind: ClassVar[str] = "custom"

    def order(self, view):
        """Return the signed number of shares to trade this session"""
        raise NotImplementedError

    def settle(self, view):
        """Return the agent's option cash flow on a renewal session, the market books it"""
        return 0.0


def historical_es(view):
    """Historical expected shortfall of each side, or the normal figure until the risk window fills"""
    return view.long_es, view.short_es


def normal_es(view):
    """Expected shortfall of a normal loss with the window's mean and standard deviation"""
    return view.normal_long_es, view.normal_short_es


def no_risk_limit(_view):
    """Apply only the leverage and short limits"""
    return 0.0, 0.0


@dataclass(slots=True, kw_only=True)
class Fundamentalist(Agent):
    """Order D = a (V_hat - p): ``strength`` a in shares per dollar, V_hat his own estimate of the value

    The market draws V_hat = V* + signal_std*z each session from the fundamentalist's own signal stream, so the noise
    eps_t is a*(V_hat - V*), the error of his estimate, he never sees V* itself

    The order is cut so that the position after it stays inside [lower, upper], with equity E = max(0, capital + cash + shares*p),
    upper = E*min(leverage, budget/ES_long)/p
    lower = -min(E*min(leverage, budget/ES_short)/p, short limit)
    A position already outside is brought back, as a margin call would
    """

    view: ClassVar[type[View]] = FundamentalView
    kind: ClassVar[str] = "fundamentalist"

    strength: float
    signal_std: float = 1.0
    capital: float = 2500.0
    leverage: float = 1.0
    short_limit: float = 15.0
    risk_budget: float = 0.02
    risk: Callable[[FundamentalView], tuple[float, float]] = historical_es

    def equity(self, price):
        return max(0.0, self.capital + self.cash + self.shares * price)

    def bounds(self, view):
        price = view.price
        long_risk, short_risk = self.risk(view)
        long_limit = min(self.leverage, self.risk_budget / long_risk) if long_risk > 0 else self.leverage
        short_limit = min(self.leverage, self.risk_budget / short_risk) if short_risk > 0 else self.leverage
        equity = self.equity(price)
        return -min(equity * short_limit / price, self.short_limit), equity * long_limit / price

    def order(self, view):
        demand = self.strength * (view.value_estimate - view.price)
        lower, upper = self.bounds(view)
        return min(max(self.shares + demand, lower), upper) - self.shares


@dataclass(slots=True, kw_only=True)
class Chartist(Agent):
    """Order D = b * sign(p[t-1] - p[t-1-tau]): ``strength`` b shares, ``lookback`` tau sessions"""

    kind: ClassVar[str] = "chartist"

    strength: float
    lookback: int = 5

    def order(self, view):
        if len(view.log_returns) < self.lookback:
            return 0.0
        move = math.fsum(view.log_returns[-self.lookback:])
        return self.strength * ((move > 0) - (move < 0))


@dataclass(slots=True, kw_only=True)
class NoiseTrader(Agent):
    """Order sigma_n*z with z standard normal, sigma_n = noise_flow_std * ``flow_share``"""

    view: ClassVar[type[View]] = View
    uses_parameters: ClassVar[frozenset[str]] = frozenset({"noise_flow_std"})
    kind: ClassVar[str] = "noise"

    flow_share: float = 1.0

    def order(self, view):
        if self.rng:
            return view.parameter("noise_flow_std") * self.flow_share * self.rng.gauss(0.0, 1.0)
        else:
            raise ValueError(f"Gauss rng is not set in {self.kind}")


@dataclass(slots=True, kw_only=True)
class KirmanTrader(Agent):
    """Optimist or pessimist holding +/-crowd_position shares, trades to that position from his current view

    Views change between sessions through the crowd's social interaction, which the market runs as the continuous-time
    Kirman process: each trader changes his mind alone at rate ``switching`` (eps) and adopts the view of a trader he
    meets at rate ``herding`` (h) times the share holding the other view
    """

    view: ClassVar[type[View]] = CrowdView
    uses_parameters: ClassVar[frozenset[str]] = frozenset({"crowd_position"})
    kind: ClassVar[str] = "kirman"

    optimist: bool = True
    switching: float = 0.0005
    herding: float = 0.8

    def order(self, view):
        position = view.parameter("crowd_position")
        return (position if self.optimist else -position) - self.shares


@dataclass(slots=True, kw_only=True)
class Dealer(Agent):
    """Holds ``option_units`` calls on his own contract (negative when short) and hedges with -n*Delta shares

    ``quote_volatility`` of ``None`` uses the market's quote volatility rule, ``initial_term`` is the length of the
    first contract, which staggers expiries across dealers, ``None`` uses the full option term
    """

    view: ClassVar[type[View]] = DealerView
    kind: ClassVar[str] = "dealer"

    option_units: float
    quote_volatility: Callable[..., float] | None = None
    initial_term: int | None = None
    strike: float | None = None
    days_left: int = 0
    gamma: float = 0.0

    @property
    def is_long(self):
        return self.option_units > 0

    def quote(self, view):
        strategy = view.quote_volatility if self.quote_volatility is None else self.quote_volatility
        return view.quote(strategy, self.is_long)

    def settle(self, view):
        """Receive the expired calls' payoff and pay for the new calls at this dealer's side of the quote"""
        price, _, _ = self.quote(view)
        return self.option_units * (view.settlement - price)

    def order(self, view):
        """Hedge at the previous closing price, the lagged comparison mechanism"""
        _, delta, gamma = self.quote(view)
        self.gamma = self.option_units * gamma
        return -self.option_units * delta - self.shares

    def hedge_curve(self, view):
        """Hedge at the session's clearing price: the whole demand curve, decided from the snapshot"""
        strategy = view.quote_volatility if self.quote_volatility is None else self.quote_volatility
        return HedgeCurve(units=self.option_units, strike=view.strike, days_left=view.days_left, rate=view.rate,
                          sigma=view.quote_sigma(strategy, self.is_long), shares=self.shares)


@dataclass(frozen=True, slots=True)
class HedgeCurve:
    """A dealer's hedge order as a function of the session's clearing price S, fixed from the snapshot

    order(S) = -n*Delta(S) - shares, with the contract, volatility and position of the snapshot
    The market evaluates the curves at candidate prices and books one trade at the clearing price, so the dealer
    trades at the price his own hedging produces while his decision still uses only the snapshot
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
        """The largest d order / d log S over all S, |n|*phi(0)/(sigma sqrt(tau)) for a short book and 0 for a long one

        S*Gamma peaks at phi(0)/(sigma sqrt(tau)) where d1 = 0, a long book's order falls as S rises
        """
        if self.units >= 0:
            return 0.0
        return -self.units * normal_pdf(0.0) / (self.sigma * math.sqrt(self.days_left / TRADING_DAYS))


@dataclass(slots=True, kw_only=True)
class MarketMaker(Agent):
    """Quotes bid = m - s/2 - lambda I and ask = m + s/2 - lambda I around the reference price m

    ``half_spread`` is s/2 in dollars, ``skew`` is lambda in dollars per share of inventory I, and ``size`` is the
    most he shows on a side, a side shows only what keeps |I| within ``inventory_limit``, so at the limit he withdraws that side
    """

    view: ClassVar[type[View]] = MakerView
    is_maker: ClassVar[bool] = True
    kind: ClassVar[str] = "market_maker"

    half_spread: float = 0.03
    skew: float = 2.0
    size: float = 0.1
    inventory_limit: float = 0.6

    def quote(self, view):
        center = view.reference_price - self.skew * self.shares
        return Quote(
            bid=center - self.half_spread, bid_size=min(self.size, max(0.0, self.inventory_limit - self.shares)),
            ask=center + self.half_spread, ask_size=min(self.size, max(0.0, self.inventory_limit + self.shares)),
        )


@dataclass(slots=True, kw_only=True)
class HighFrequencyTrader(MarketMaker):
    """A market maker with a tighter quote and a shorter leash who cancels when volume arrives

    He quotes nothing for the next session when the last session's net taker flow exceeded ``cancel_ratio`` times
    the market makers' depth at the touch on the side it hit, he reacts to the session that has closed, not to
    orders of the session in progress
    """

    view: ClassVar[type[View]] = HFTView
    kind: ClassVar[str] = "hft"

    half_spread: float = 0.01
    size: float = 0.05
    inventory_limit: float = 0.2
    cancel_ratio: float = 1.0

    def quote(self, view):
        depth = view.touch.ask_size if view.flow > 0 else view.touch.bid_size
        if abs(view.flow) > self.cancel_ratio * depth:
            return Quote(bid=view.reference_price, bid_size=0.0, ask=view.reference_price, ask_size=0.0)
        return MarketMaker.quote(self, view)


@dataclass(frozen=True, slots=True)
class AgentGroup:
    """Named group of agents, agents without a key get ``<name>-<index>`` and the CSV reports each group"""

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
        for index, agent in enumerate(self.agents):
            if not agent.key:
                agent.key = f"{self.name}-{index:03d}"


def _spread(count, total, width):
    """Split ``total`` over ``count`` agents evenly spaced in [(1 - width) * mean, (1 + width) * mean]"""
    mean = total / count
    if count == 1:
        return [mean]
    return [mean * (1 - width + 2 * width * i / (count - 1)) for i in range(count)]


def fundamentalists(count=FUNDAMENTALIST_COUNT, *, total_strength=5.0, width=0.5, name="fundamental", **fields):
    """Return fundamentalists whose strengths a_i sum to ``total_strength`` shares per dollar

    The loop gain G = p*lambda*sum a is the share of a price gap that the group closes in one session when the clearing
    account fills its orders, the default gives G = 100 * 0.001 * 5 = 0.5 at the start of a baseline run
    """
    if count < 1 or total_strength <= 0 or not 0 <= width < 1:
        raise ValueError("Use a positive count and total strength, and a width in [0, 1).")
    return AgentGroup(name, [Fundamentalist(strength=a, key=f"{name}-{i:03d}", **fields)
                             for i, a in enumerate(_spread(count, total_strength, width))])


def chartists(count=CHARTIST_COUNT, *, total_strength=1.0, lookback=5, name="chartist", **fields):
    """Return chartists whose orders sum to ``total_strength`` shares when they agree"""
    if count < 1 or total_strength < 0 or lookback < 1:
        raise ValueError("Use a positive count and lookback and a nonnegative total strength.")
    return AgentGroup(name, [Chartist(strength=total_strength / count, lookback=lookback, key=f"{name}-{i:03d}",
                                      **fields) for i in range(count)])


def noise_traders(count=NOISE_TRADER_COUNT, *, name="noise", **fields):
    """Return noise traders whose independent orders add up to a flow with standard deviation noise_flow_std"""
    if count < 1:
        raise ValueError("Use a positive count.")
    return AgentGroup(name, [NoiseTrader(flow_share=1 / math.sqrt(count), key=f"{name}-{i:03d}", **fields)
                             for i in range(count)])


def kirman_crowd(count=KIRMAN_COUNT, *, switching=0.0005, herding=0.8, name="crowd", **fields):
    """Return Kirman traders, the market draws their initial views from the stationary law Beta(alpha, alpha)"""
    if count < 1 or switching <= 0 or herding < 0:
        raise ValueError("Use a positive count and switching rate and a nonnegative herding rate.")
    return AgentGroup(name, [KirmanTrader(switching=switching, herding=herding, key=f"{name}-{i:03d}", **fields)
                             for i in range(count)])


def dealers(count=DEALER_COUNT, *, long_fraction=0.5, total_units=40.0, option_term=30, stagger=True,
            name="dealer", **fields):
    """Return a dealer group with ``total_units`` gross call units.

    With ``stagger`` the initial terms span the option term. Each dealer keeps
    the same expiry schedule when the fraction of long positions changes.
    """
    if count < 1 or total_units <= 0:
        raise ValueError("Use a positive count and positive total option units.")
    if not math.isfinite(long_fraction) or not 0 <= long_fraction <= 1:
        raise ValueError("Use a long fraction from 0 to 1.")
    long_count = round(count * long_fraction)
    if not math.isclose(count * long_fraction, long_count, rel_tol=0, abs_tol=1e-10):
        raise ValueError("The long fraction must give a whole number of dealers.")
    units = total_units / count
    agents = []
    for index in range(count):
        term = option_term - (index * option_term) // count if stagger else option_term
        # Spread the long positions across the fixed schedule.
        is_long = (index + 1) * long_count // count > index * long_count // count
        agents.append(Dealer(option_units=units if is_long else -units, initial_term=term,
                             key=f"{name}-{index:03d}", **fields))
    return AgentGroup(name, agents)


def market_makers(count=MARKET_MAKER_COUNT, *, depth=4.0, inventory=24.0, half_spread=0.03, skew_total=0.05,
                  name="maker", cls=None, **fields):
    """Return makers that together show ``depth`` shares per side and carry at most ``inventory`` shares

    ``skew_total`` is the dollar move of the group's quotes per share of group inventory, so each maker's lambda is
    ``skew_total * count``: with identical makers filled pro rata, the touch moves by skew_total*sum I
    """
    cls = MarketMaker if cls is None else cls
    if count < 1 or depth <= 0 or inventory <= 0 or half_spread < 0 or skew_total < 0:
        raise ValueError("Use a positive count, depth and inventory, and a nonnegative spread and skew.")
    return AgentGroup(name, [cls(half_spread=half_spread, skew=skew_total * count, size=depth / count,
                                 inventory_limit=inventory / count, key=f"{name}-{i:03d}", **fields)
                             for i in range(count)])


def high_frequency_traders(count=HFT_COUNT, *, depth=2.0, inventory=8.0, half_spread=0.01, skew_total=0.05,
                           name="hft", **fields):
    """Return HFTs: a third of the market makers' spread and a third of their inventory per unit of depth"""
    return market_makers(count, depth=depth, inventory=inventory, half_spread=half_spread, skew_total=skew_total,
                         name=name, cls=HighFrequencyTrader, **fields)
