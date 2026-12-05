"""Simulate a market of heterogeneous agents with Leland option dealers

One session, all decisions simultaneous

1. News moves the fundamental value V*, then the market takes a snapshot of the previous close: reference price P,
   public price p, past returns, realised volatility, expected shortfall, the crowd's sentiment, and the book
2. Each taker returns an order from its own view of that snapshot, expiring dealer contracts settle at p and roll
   With ``hedge_timing="same_session"`` (the baseline) a dealer returns his whole hedge curve -n*Delta(S) - shares
   instead, and ``exchange.solve_clearing`` finds the reference price S at which curves, fixed orders and the
   impact rule agree, with ``"previous_close"`` he hedges at p, one session late, for comparison
3. ``exchange.execute`` crosses the orders at p, walks the residual through the book that stood at the close,
   and gives what is left to the clearing account at P*exp(lambda R)
4. Makers quote from their new inventories. Crossing quotes trade before the exchange publishes the next book.
   The public price is the mid of the remaining touch, or P when a side is empty.
"""

import argparse
from collections import deque
from collections.abc import Callable
import copy
import csv
from dataclasses import dataclass, field, fields, replace
import json
import math
from pathlib import Path
import random

from . import PROJECT_ROOT
from .agents import (
    Account, AgentGroup, ClearingAccount, CrowdView, Dealer, DealerView, Fundamentalist, FundamentalView,
    HFTView, HighFrequencyTrader, KirmanTrader, MakerView, PublicView, View, chartists, dealers, fundamentalists,
    high_frequency_traders, kirman_crowd, market_makers, noise_traders, Agent, MarketMaker,
)
from .exchange import EMPTY_TOUCH, best_touch, book_residual, execute, solve_clearing, uncross_book
from .facts import kirman_alpha
from .pricing import TRADING_DAYS, european_call, leland_volatility
from .risk import side_expected_shortfall


BURN_IN = 200
ANALYSIS_STEPS = 1_200
TOTAL_STEPS = BURN_IN + ANALYSIS_STEPS
MINIMUM_AGENTS = 100
MINIMUM_TYPE_SHARE = 0.10
PARAMETERS_PATH = PROJECT_ROOT / "calibrated_parameters.json"


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    fundamental_news_std_daily: float
    noise_flow_std: float
    crowd_position: float
    fundamental_drift_daily: float
    risk_free_rate_annual: float
    initial_volatility_annual: float

    def __post_init__(self):
        if not all(math.isfinite(getattr(self, item.name)) for item in fields(self)):
            raise ValueError("Use finite model parameters.")
        if self.fundamental_news_std_daily < 0 or self.initial_volatility_annual <= 0:
            raise ValueError("Use nonnegative news volatility and positive initial market volatility.")
        if self.noise_flow_std < 0 or self.crowd_position < 0:
            raise ValueError("Use a nonnegative noise flow and crowd position.")


# Price impact rules map the residual that the clearing account fills, in shares, to the reference log return

@dataclass(frozen=True, slots=True)
class LinearImpact:
    """Kyle's linear impact in logs: log P[t] - log P[t-1] = coefficient * R, coefficient per share"""

    coefficient: float

    def __call__(self, residual):
        return self.coefficient * residual


@dataclass(frozen=True, slots=True)
class SqrtImpact:
    """Concave impact: the coefficient times the signed square root of the residual"""

    coefficient: float

    def __call__(self, residual):
        return math.copysign(self.coefficient * math.sqrt(abs(residual)), residual)


HEDGE_TIMINGS = ("same_session", "previous_close")


@dataclass(frozen=True, slots=True, kw_only=True)
class MarketConfig:
    """Agent groups and market rules, ``baseline_config`` gives the calibrated model

    ``external_orders`` holds (session, shares) pairs: orders from outside the population, such as a scheduled sale
    ``debug`` turns off the population rule of the reported runs (at least 100 agents, at least three types, none below 10%)
    ``hedge_timing`` is ``"same_session"``, where dealers send hedge curves solved at the session's clearing price,
    or ``"previous_close"``, where they hedge at the last close
    """

    groups: tuple[AgentGroup, ...]
    price_impact: Callable[[float], float] = LinearImpact(0.001)
    trade_cost: float = 0.001
    initial_spot: float = 100.0
    option_term: int = 30
    volatility_window: int = 20
    volatility_floor: float = 0.05
    risk_window: int = 100
    risk_tail: float = 0.025
    risk_floor: float = 0.005
    return_memory: int = 250
    quote_volatility: Callable[..., float] = leland_volatility
    external_orders: tuple[tuple[int, float], ...] = ()
    hedge_timing: str = "same_session"
    debug: bool = False

    def __post_init__(self):
        object.__setattr__(self, "groups", tuple(self.groups))
        object.__setattr__(self, "external_orders", tuple((s, float(q)) for s, q in self.external_orders))
        if not all(isinstance(group, AgentGroup) for group in self.groups):
            raise TypeError("Pass AgentGroup instances as groups.")
        names = [group.name for group in self.groups]
        if len(set(names)) != len(names):
            raise ValueError(f"Use distinct group names, not {names}.")
        agents = [agent for group in self.groups for agent in group.agents]
        if len({id(agent) for agent in agents}) != len(agents):
            raise ValueError("Use a separate agent instance for each place in the market.")
        keys = [agent.key for agent in agents]
        if len(set(keys)) != len(keys):
            raise ValueError("Use a unique key for every agent; the key seeds its random stream.")
        if not (math.isfinite(self.trade_cost) and self.trade_cost >= 0):
            raise ValueError("Use a finite nonnegative trade cost.")
        if not (math.isfinite(self.initial_spot) and self.initial_spot > 0):
            raise ValueError("Use a positive initial spot price.")
        if self.option_term < 1 or self.volatility_window < 2 or self.risk_window < 1 or self.return_memory < 1:
            raise ValueError("Use an option term, risk window and return memory of at least 1 and a volatility "
                             "window of at least 2.")
        if not (0 < self.risk_tail < 1 and self.volatility_floor > 0 and self.risk_floor >= 0):
            raise ValueError("Use a risk tail in (0, 1), a positive volatility floor, and a nonnegative risk floor.")
        if self.hedge_timing not in HEDGE_TIMINGS:
            raise ValueError(f"Use a hedge timing in {HEDGE_TIMINGS}.")
        if len({step for step, _ in self.external_orders}) != len(self.external_orders):
            raise ValueError("Use at most one external order per session.")
        strategies = {self.quote_volatility}
        strategies.update(agent.quote_volatility for agent in agents
                          if isinstance(agent, Dealer) and agent.quote_volatility is not None)
        for strategy in strategies:
            for is_long in (True, False):
                strategy(self.volatility_floor, is_long, self.trade_cost, self.volatility_floor)
        if not self.debug:
            problem = population_problem(agents)
            if problem:
                raise ValueError(f"{problem} Pass debug=True for a test or exploratory configuration.")

    def group(self, name):
        for group in self.groups:
            if group.name == name:
                return group
        raise KeyError(name)

    def with_group(self, group):
        """Return a copy with the group replacing the one of the same name, or added at the end"""
        groups = [group if existing.name == group.name else existing for existing in self.groups]
        if group.name not in {existing.name for existing in self.groups}:
            groups.append(group)
        return replace(self, groups=tuple(groups))

    def without_group(self, name):
        self.group(name)
        return replace(self, groups=tuple(group for group in self.groups if group.name != name))

    def with_shock(self, step, quantity):
        """Return a copy in which an outside seller sells ``quantity`` shares in session ``step``"""
        if step is None or not quantity > 0:
            raise ValueError("Supply a shock step together with a positive sell quantity.")
        orders = dict(self.external_orders)
        orders[step] = orders.get(step, 0.0) - quantity
        return replace(self, external_orders=tuple(sorted(orders.items())))


def population(agents):
    """Return the number of agents of each kind"""
    counts = {}
    for agent in agents:
        counts[agent.kind] = counts.get(agent.kind, 0) + 1
    return counts


def population_problem(agents):
    """Describe why a population breaks the reporting rule, or return ``None``"""
    counts = population(agents)
    total = sum(counts.values())
    if total < MINIMUM_AGENTS:
        return f"The market has {total} agents; reported runs need at least {MINIMUM_AGENTS}."
    if len(counts) < 3:
        return f"The market has {len(counts)} agent types; reported runs need at least three."
    small = {kind: count for kind, count in counts.items() if count < MINIMUM_TYPE_SHARE * total}
    if small:
        return f"Types {small} hold less than {MINIMUM_TYPE_SHARE:.0%} of {total} agents."
    return None


def baseline_config(long_fraction=0.5, **dealer_fields):
    """Return the baseline: 100 Kirman traders and 40 each of the six other types, 340 agents"""
    return MarketConfig(groups=(
        fundamentalists(), chartists(), noise_traders(), kirman_crowd(),
        dealers(long_fraction=long_fraction, **dealer_fields), market_makers(), high_frequency_traders(),
    ))


@dataclass(frozen=True, slots=True)
class GroupStep:
    order: float
    shares: float
    cash: float


@dataclass(frozen=True, slots=True)
class MarketStep:
    step: int
    reference_price: float
    best_bid: float | None
    best_ask: float | None
    mid: float | None
    price: float
    last_trade_price: float | None
    vwap: float | None
    crossed_volume: float
    book_volume: float
    clearing_volume: float
    taker_flow: float
    external_order: float
    optimist_share: float | None
    fundamental_value: float
    log_return: float
    annualized_volatility: float
    atm_bid: float
    atm_ask: float
    dealer_option_units: float
    dealer_gamma: float
    dealer_feedback_gain: float | None
    stock_trading_fees: float
    clearing_certified: bool | None
    clearing_residual: float | None
    groups: dict[str, GroupStep] = field(compare=True)
    external: GroupStep = GroupStep(0.0, 0.0, 0.0)
    clearing: GroupStep = GroupStep(0.0, 0.0, 0.0)
    maker_crossed_volume: float = 0.0

    def total_shares(self):
        return math.fsum([*(group.shares for group in self.groups.values()), self.external.shares,
                          self.clearing.shares])

    def total_cash(self):
        return math.fsum([*(group.cash for group in self.groups.values()), self.external.cash, self.clearing.cash])


MARKET_COLUMNS = tuple(item.name for item in fields(MarketStep) if item.name not in {"groups", "external", "clearing"})


def _parameter_items(cls, parameters):
    return tuple(sorted((name, getattr(parameters, name)) for name in cls.uses_parameters))


def _optimist_share(crowd):
    return math.fsum(1.0 for agent in crowd if agent.optimist) / len(crowd) if crowd else None


def _initialise_crowd(crowd, seed):
    """Draw the initial optimist share from the stationary law Beta(alpha, alpha) of the crowd"""
    if not crowd:
        return
    rng = random.Random(f"{seed}/kirman-init")
    alpha = kirman_alpha(len(crowd), math.fsum(a.switching for a in crowd) / len(crowd),
                         math.fsum(a.herding for a in crowd) / len(crowd))
    share = 0.5 if math.isinf(alpha) else rng.betavariate(alpha, alpha)
    ordered = sorted(crowd, key=lambda agent: agent.key)
    rng.shuffle(ordered)
    optimists = round(share * len(ordered))
    for index, agent in enumerate(ordered):
        agent.optimist = index < optimists


def crowd_interaction(crowd, rng, duration=1.0):
    """Run the Kirman process for ``duration`` days with the Gillespie algorithm

    With n optimists among N, a pessimist turns optimist at total rate (N - n)(eps + h n/N) and an optimist
    turns pessimist at n(eps + h (N - n)/N), each event picks the trader who changes uniformly among those of
    his view, in key order so that the run does not depend on how the agents are listed
    """
    if not crowd:
        return 0
    size = len(crowd)
    switching = math.fsum(agent.switching for agent in crowd) / size
    herding = math.fsum(agent.herding for agent in crowd) / size
    optimists = [agent for agent in crowd if agent.optimist]
    pessimists = [agent for agent in crowd if not agent.optimist]
    elapsed, events = 0.0, 0
    while True:
        n = len(optimists)
        up = (size - n) * (switching + herding * n / size)
        down = n * (switching + herding * (size - n) / size)
        elapsed += rng.expovariate(up + down)
        if elapsed > duration:
            return events
        source, target = (pessimists, optimists) if rng.random() * (up + down) < up else (optimists, pessimists)
        agent = source.pop(rng.randrange(len(source)))
        agent.optimist = not agent.optimist
        target.append(agent)
        target.sort(key=lambda item: item.key)
        events += 1


def simulate(parameters, *, seed, config: MarketConfig | None=None, steps=TOTAL_STEPS):
    """Yield one market record per session, including the burn-in sessions"""
    config = baseline_config() if config is None else config
    if steps < 1:
        raise ValueError("Use a positive step count.")
    external_orders = dict(config.external_orders)
    if any(not 1 <= step <= steps for step in external_orders):
        raise ValueError("Use external order sessions within the run.")
    names = [group.name for group in config.groups]
    groups = copy.deepcopy([group.agents for group in config.groups])
    agents = [agent for group in groups for agent in group]
    for agent in agents:
        agent.rng = random.Random(f"{seed}/{agent.key}")
    takers = [agent for agent in agents if not agent.is_maker]
    makers = [agent for agent in agents if isinstance(agent, MarketMaker)]
    market_makers_: list[MarketMaker] = [agent for agent in makers if not isinstance(agent, HighFrequencyTrader)]
    fast_makers = [agent for agent in makers if isinstance(agent, HighFrequencyTrader)]
    dealer_agents = [agent for agent in agents if isinstance(agent, Dealer)]
    crowd = sorted((agent for agent in agents if isinstance(agent, KirmanTrader)), key=lambda agent: agent.key)
    meetings = random.Random(f"{seed}/crowd")
    signals = {agent.key: random.Random(f"{seed}/signal/{agent.key}")
               for agent in agents if isinstance(agent, Fundamentalist)}
    news = random.Random(f"{seed}/news")
    _initialise_crowd(crowd, seed)
    net_options = math.fsum(dealer.option_units for dealer in dealer_agents)
    clearing = ClearingAccount()
    outsider = Account()
    slope = config.price_impact.coefficient if isinstance(config.price_impact, LinearImpact) else None
    same_session = config.hedge_timing == "same_session"
    parameter_items = {cls: _parameter_items(cls, parameters) for cls in {type(agent) for agent in agents}}

    rate = parameters.risk_free_rate_annual
    reference = price = config.initial_spot
    log_value = math.log(config.initial_spot)
    volatility = parameters.initial_volatility_annual
    returns = deque(maxlen=config.volatility_window)
    simple_returns = deque(maxlen=config.risk_window)
    memory = deque(maxlen=config.return_memory)
    flow = 0.0
    sentiment = _optimist_share(crowd)

    def closing_book(step, reference_price, net_flow, traded):
        maker_view = MakerView(step=step, reference_price=reference_price)
        slow = [maker.quote(maker_view) for maker in market_makers_]
        slow_touch = best_touch(slow) if slow else EMPTY_TOUCH
        fast_view = HFTView(step=step, reference_price=reference_price, touch=slow_touch, flow=net_flow)
        fast = [maker.quote(fast_view) for maker in fast_makers]
        quotes = {id(maker): quote for maker, quote in zip(market_makers_ + fast_makers, slow + fast)}
        close = uncross_book([quotes[id(maker)] for maker in makers])
        for fill in close.fills:
            maker = makers[fill.account]
            maker.trade(fill.quantity, fill.price)
            traded[id(maker)].append(fill.quantity)
        return close

    book = closing_book(0, reference, flow, {id(maker): [] for maker in makers}).quotes

    for step in range(1, steps + 1):
        log_value += parameters.fundamental_drift_daily + parameters.fundamental_news_std_daily * news.gauss(0, 1)
        value = math.exp(log_value)
        long_es, short_es, normal_long, normal_short = side_expected_shortfall(
            simple_returns, config.risk_tail, volatility / math.sqrt(TRADING_DAYS), config.risk_floor)
        public = dict(step=step, price=price, log_returns=tuple(memory), volatility=volatility, rate=rate,
                      trade_cost=config.trade_cost)
        shared = {}

        def view_for(agent):
            cls = agent.view
            items = parameter_items[type(agent)]
            if cls is FundamentalView:
                estimate = value + agent.signal_std * signals[agent.key].gauss(0, 1)
                return FundamentalView(**public, parameters=items, value_estimate=estimate,
                                       long_es=normal_long if long_es is None else long_es,
                                       short_es=normal_short if short_es is None else short_es,
                                       normal_long_es=normal_long, normal_short_es=normal_short)
            if cls is DealerView:
                return DealerView(**public, parameters=items, strike=agent.strike, days_left=agent.days_left,
                                  renew=renewing.get(id(agent), False), settlement=settlements.get(id(agent), 0.0),
                                  quote_volatility=config.quote_volatility, volatility_floor=config.volatility_floor)
            cached = shared.get((cls, items))
            if cached is None:
                if cls is CrowdView:
                    assert sentiment is not None, "market_model: sentiment is None"
                    cached = CrowdView(step=step, parameters=items, sentiment=sentiment)
                elif cls is View:
                    cached = View(step=step, parameters=items)
                elif cls is PublicView:
                    cached = PublicView(**public, parameters=items)
                else:
                    raise TypeError(f"The market cannot build a {cls.__name__} for a taker.")
                shared[(cls, items)] = cached
            return cached

        renewing, settlements = {}, {}
        for dealer in dealer_agents:
            if dealer.days_left == 0:
                first = dealer.strike is None
                settlements[id(dealer)] = 0.0 if first else max(price - dealer.strike, 0.0)
                renewing[id(dealer)] = True
                dealer.strike = price
                dealer.days_left = (dealer.initial_term or config.option_term) if first else config.option_term

        views = [view_for(agent) for agent in takers]
        for dealer_view, agent in zip(views, takers):
            if isinstance(agent, Dealer) and renewing.get(id(agent)):
                cash_flow = agent.settle(dealer_view)
                agent.cash += cash_flow
                clearing.receive(-cash_flow)

        external = external_orders.get(step, 0.0)
        accounts = takers + [outsider]
        clearing_solution = None
        if same_session and dealer_agents:
            curves = {id(agent): agent.hedge_curve(view) for agent, view in zip(takers, views)
                      if isinstance(agent, Dealer)}
            orders = [None if id(agent) in curves else agent.order(view) for agent, view in zip(takers, views)]
            fixed = math.fsum(order for order in orders if order is not None) + external
            hedges = list(curves.values())
            start = math.log(reference)
            impact = config.price_impact

            def excess(log_price):
                spot = math.exp(log_price)
                net = fixed + math.fsum(curve.order(spot) for curve in hedges)
                return log_price - start - impact(book_residual(net, book))

            certified = (slope is not None
                         and slope * math.fsum(curve.max_log_slope() for curve in hedges) < 1)
            clearing_solution = solve_clearing(excess, start, certified=certified)
            spot = math.exp(clearing_solution.log_price)
            orders = [curves[id(agent)].order(spot) if order is None else order
                      for agent, order in zip(takers, orders)]
            for agent in dealer_agents:
                agent.gamma = curves[id(agent)].gamma(spot)
        else:
            orders = [agent.order(view) for agent, view in zip(takers, views)]
        execution = execute(orders + [external], book, cross_price=price, reference_price=reference,
                            impact=config.price_impact)
        clearing_gap = None
        if clearing_solution is not None:
            clearing_gap = math.log(execution.reference_price) - clearing_solution.log_price
            if abs(clearing_gap) > 1e-9:
                raise ArithmeticError(f"Session {step}: the executed price misses the clearing price by "
                                      f"{clearing_gap:.3g} in logs.")
        traded = {id(agent): [] for agent in agents}
        fees = []
        for fill in execution.fills:
            account = makers[fill.account] if fill.is_maker else accounts[fill.account]
            fee = account.trade(fill.quantity, fill.price, 0.0 if fill.is_maker else config.trade_cost)
            fees.append(fee)
            if id(account) in traded:
                traded[id(account)].append(fill.quantity)
        if execution.clearing_quantity:
            clearing.trade(execution.clearing_quantity, execution.clearing_price)
        fee_total = math.fsum(fees)
        clearing.receive(fee_total)

        reference = execution.reference_price
        flow = math.fsum(orders + [external])
        crowd_interaction(crowd, meetings)
        sentiment = _optimist_share(crowd)
        close = closing_book(step, reference, flow, traded)
        book, touch = close.quotes, close.touch
        mid = touch.mid
        new_price = mid if mid is not None else reference
        log_return = math.log(new_price / price)
        price = new_price

        returns.append(log_return)
        simple_returns.append(math.expm1(log_return))
        memory.append(log_return)
        if len(returns) == config.volatility_window:
            mean = math.fsum(returns) / config.volatility_window
            variance = math.fsum((r - mean)**2 for r in returns) / (config.volatility_window - 1)
            volatility = math.sqrt(TRADING_DAYS * variance)
        for dealer in dealer_agents:
            dealer.days_left -= 1
        quote = config.quote_volatility
        atm_bid, _, _ = european_call(price, price, config.option_term, rate,
                                      quote(volatility, True, config.trade_cost, config.volatility_floor))
        atm_ask, _, _ = european_call(price, price, config.option_term, rate,
                                      quote(volatility, False, config.trade_cost, config.volatility_floor))
        dealer_gamma = math.fsum(dealer.gamma for dealer in dealer_agents)

        yield MarketStep(
            step=step, reference_price=reference, best_bid=touch.bid, best_ask=touch.ask, mid=mid, price=price,
            last_trade_price=close.last_price if close.last_price is not None else execution.last_price,
            vwap=execution.vwap, crossed_volume=execution.crossed_volume, book_volume=execution.book_volume,
            clearing_volume=execution.clearing_volume, maker_crossed_volume=close.volume, taker_flow=flow,
            external_order=external, optimist_share=sentiment, fundamental_value=value, log_return=log_return,
            annualized_volatility=volatility, atm_bid=atm_bid, atm_ask=atm_ask, dealer_option_units=net_options,
            dealer_gamma=dealer_gamma,
            dealer_feedback_gain=None if slope is None else -slope * price * dealer_gamma,
            stock_trading_fees=fee_total,
            clearing_certified=None if clearing_solution is None else clearing_solution.certified,
            clearing_residual=clearing_gap,
            groups={
                name: GroupStep(order=math.fsum(q for agent in group for q in traded[id(agent)]),
                                shares=math.fsum(agent.shares for agent in group),
                                cash=math.fsum(agent.cash for agent in group))
                for name, group in zip(names, groups)
            },
            external=GroupStep(order=external, shares=outsider.shares, cash=outsider.cash),
            clearing=GroupStep(order=execution.clearing_quantity, shares=clearing.shares, cash=clearing.cash),
        )


def write_csv(history, path):
    """Write market records to a CSV file and return the number of rows

    Columns are the market fields, then ``<group>_order``, ``<group>_shares`` and ``<group>_cash`` for each group
    in configuration order, the same three for ``external`` and ``clearing``, and ``in_analysis``
    A group's order is its signed traded quantity, empty cells mark undefined values, such as the mid of a book with an empty side
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        names = None
        for record in history:
            if names is None:
                names = [*record.groups, "external", "clearing"]
                writer.writerow([*MARKET_COLUMNS,
                                 *(f"{name}_{item}" for name in names for item in ("order", "shares", "cash")),
                                 "in_analysis"])
            states = [*record.groups.values(), record.external, record.clearing]
            values = [getattr(record, column) for column in MARKET_COLUMNS]
            writer.writerow([*("" if value is None else value for value in values),
                             *(value for state in states for value in (state.order, state.shares, state.cash)),
                             int(record.step > BURN_IN)])
            rows += 1
    return rows


def load_parameters(path=PARAMETERS_PATH):
    values = json.loads(Path(path).read_text(encoding="utf-8"))["parameters"]
    if "noise_order_scale" in values or "trend_order_limit" in values or "crowd_position" not in values:
        raise ValueError("These parameters belong to a previous model. Refit with calibrate_model.py fit.")
    return Parameters(**values)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parameters", type=Path, default=PARAMETERS_PATH)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--long-fraction", type=float, default=0.5)
    parser.add_argument("--shock-step", type=int)
    parser.add_argument("--sell-quantity", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.shock_step is None) != (args.sell_quantity is None):
        parser.error("Supply --shock-step together with --sell-quantity.")

    try:
        parameters = load_parameters(args.parameters)
        config = baseline_config(args.long_fraction)
        if args.shock_step is not None:
            config = config.with_shock(args.shock_step, args.sell_quantity)
        rows = write_csv(list(simulate(parameters, seed=args.seed, config=config)), args.output)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.exit(1, f"Simulation failed. {exc}\n")
    print(f"Wrote {rows} sessions to {args.output}")


if __name__ == "__main__":
    main()
