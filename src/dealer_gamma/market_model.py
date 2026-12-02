"""Simulate a market with constrained arbitrageurs, noise traders, and Leland dealers"""

import argparse
from collections import deque
from collections.abc import Callable
import copy
import csv
from dataclasses import dataclass, fields, replace
import json
import math
from pathlib import Path
import random
from statistics import NormalDist

from . import PROJECT_ROOT
from .agents import (
    AgentGroup, ClearingAccount, Dealer, History, Session, ShockTrader,
    arbitrageurs, dealers, gaussian_shock, noise_traders, shock_trader,
)
from .pricing import TRADING_DAYS, european_call, leland_volatility


BURN_IN = 200
ANALYSIS_STEPS = 1_200
TOTAL_STEPS = BURN_IN + ANALYSIS_STEPS


@dataclass(frozen=True, slots=True)
class Parameters:
    fundamental_news_std_daily: float
    noise_order_scale: float
    noise_activity_persistence: float
    fundamental_drift_daily: float
    risk_free_rate_annual: float
    initial_volatility_annual: float

    def __post_init__(self):
        if not all(math.isfinite(getattr(self, field.name)) for field in fields(self)):
            raise ValueError("Use finite model parameters.")
        if self.fundamental_news_std_daily <= 0 or self.initial_volatility_annual <= 0:
            raise ValueError("Use positive news and initial market volatility.")
        if self.noise_order_scale <= 0 or not 0 <= self.noise_activity_persistence < 1:
            raise ValueError("Use a positive noise order scale and activity persistence in [0, 1).")


# Price impact strategies map the net order in shares to the session's log return.

@dataclass(frozen=True, slots=True)
class LinearImpact:
    coefficient: float

    def __call__(self, imbalance):
        return self.coefficient * imbalance


@dataclass(frozen=True, slots=True)
class SqrtImpact:
    """Concave impact: the coefficient times the signed square root of the net order."""

    coefficient: float

    def __call__(self, imbalance):
        return math.copysign(self.coefficient * math.sqrt(abs(imbalance)), imbalance)


# Noise activity strategies are factories. ``simulate`` calls one with the parameters at the start
# of each run and gets a fresh process whose ``step(rng)`` returns the session's activity multiplier.

class _AR1Process:
    __slots__ = ("std", "persistence", "innovation", "state")

    def __init__(self, std, persistence):
        self.std = std
        self.persistence = persistence
        self.innovation = math.sqrt(1 - persistence**2)
        self.state = 0.0

    def step(self, rng):
        self.state = self.persistence * self.state + self.innovation * rng.gauss(0, 1)
        return math.exp(self.std * self.state - self.std**2)


@dataclass(frozen=True, slots=True)
class AR1Activity:
    """Log multiplier follows a centered Gaussian AR(1) with standard deviation ``std``, shifted so E[m²] = 1."""

    std: float = 0.7
    uses_parameters = frozenset({"noise_activity_persistence"})

    def __call__(self, parameters):
        return _AR1Process(self.std, parameters.noise_activity_persistence)


class _ConstantProcess:
    __slots__ = ()

    def step(self, rng):
        return 1.0


@dataclass(frozen=True, slots=True)
class ConstantActivity:
    """Constant multiplier of 1. Draws no random numbers."""

    uses_parameters = frozenset()

    def __call__(self, parameters):
        return _ConstantProcess()


@dataclass(frozen=True, slots=True, kw_only=True)
class MarketConfig:
    """Agent groups and market rules. ``baseline_config`` gives the calibrated model."""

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
    quote_volatility: Callable[..., float] = leland_volatility
    noise_activity: Callable = AR1Activity()
    common_shock: Callable[[random.Random], float] = gaussian_shock

    def __post_init__(self):
        object.__setattr__(self, "groups", tuple(self.groups))
        if not all(isinstance(group, AgentGroup) for group in self.groups):
            raise TypeError("Pass AgentGroup instances as groups.")
        names = [group.name for group in self.groups]
        if len(set(names)) != len(names):
            raise ValueError(f"Use distinct group names, not {names}.")
        agents = [agent for group in self.groups for agent in group.agents]
        if len({id(agent) for agent in agents}) != len(agents):
            raise ValueError("Use a separate agent instance for each place in the market.")
        if not (math.isfinite(self.trade_cost) and self.trade_cost >= 0):
            raise ValueError("Use a finite nonnegative trade cost.")
        if not (math.isfinite(self.initial_spot) and self.initial_spot > 0):
            raise ValueError("Use a positive initial spot price.")
        if self.option_term < 1 or self.volatility_window < 2 or self.risk_window < 1:
            raise ValueError("Use an option term of at least 1, a volatility window of at least 2, "
                             "and a risk window of at least 1.")
        if not (0 < self.risk_tail < 1 and self.volatility_floor > 0 and self.risk_floor >= 0):
            raise ValueError("Use a risk tail in (0, 1), a positive volatility floor, and a nonnegative risk floor.")
        strategies = {self.quote_volatility}
        strategies.update(agent.quote_volatility for agent in agents
                          if isinstance(agent, Dealer) and agent.quote_volatility is not None)
        for strategy in strategies:
            for is_long in (True, False):
                strategy(self.volatility_floor, is_long, self.trade_cost, self.volatility_floor)

    def group(self, name):
        for group in self.groups:
            if group.name == name:
                return group
        raise KeyError(name)

    def with_group(self, group):
        """Return a copy with the group replacing the one of the same name, or added at the end."""
        groups = [group if existing.name == group.name else existing for existing in self.groups]
        if group.name not in {existing.name for existing in self.groups}:
            groups.append(group)
        return replace(self, groups=tuple(groups))

    def without_group(self, name):
        self.group(name)
        return replace(self, groups=tuple(group for group in self.groups if group.name != name))

    def with_shock(self, step, quantity, *, name="shock"):
        """Return a copy in which one trader sells ``quantity`` shares in session ``step``."""
        if step is None or not quantity > 0:
            raise ValueError("Supply a shock step together with a positive sell quantity.")
        return self.with_group(shock_trader(step, quantity, name=name))


def baseline_config(long_fraction=0.5):
    """Return the calibrated model: 40 arbitrageurs, 40 noise traders, 20 dealers, and an idle shock trader."""
    return MarketConfig(groups=(arbitrageurs(), noise_traders(), dealers(long_fraction=long_fraction), shock_trader()))


@dataclass(frozen=True, slots=True)
class GroupStep:
    order: float
    shares: float
    cash: float


@dataclass(frozen=True, slots=True)
class MarketStep:
    step: int
    spot: float
    fundamental_value: float
    log_return: float
    annualized_volatility: float
    option_strike: float
    option_days_left: int
    option_bid: float
    option_ask: float
    dealer_option_units: float
    dealer_gamma_at_signal: float
    stock_trading_fees: float
    groups: dict[str, GroupStep]
    clearing: GroupStep

    def total_shares(self):
        return math.fsum([*(group.shares for group in self.groups.values()), self.clearing.shares])

    def total_cash(self):
        return math.fsum([*(group.cash for group in self.groups.values()), self.clearing.cash])


MARKET_COLUMNS = tuple(field.name for field in fields(MarketStep) if field.name not in {"groups", "clearing"})


def tail_risk(simple_returns, volatility, config, normal_factor):
    """Return one-session long ES, short ES, and normal ES as fractions of notional."""
    normal = max(config.risk_floor, normal_factor * volatility / math.sqrt(TRADING_DAYS))
    if len(simple_returns) < config.risk_window:
        return normal, normal, normal
    ordered = sorted(simple_returns)
    mass = len(ordered) * config.risk_tail
    count = math.ceil(mass)
    long_risk = -tail_mean(ordered[:count], mass)
    short_risk = tail_mean(ordered[-count:][::-1], mass)
    return max(config.risk_floor, long_risk), max(config.risk_floor, short_risk), normal


def tail_mean(ordered_tail, mass):
    """Average a sorted tail, with a fractional weight on its boundary observation."""
    return (sum(ordered_tail[:-1]) + (mass - (len(ordered_tail) - 1)) * ordered_tail[-1]) / mass


def simulate(parameters, *, seed, config=None, steps=TOTAL_STEPS):
    """Yield one market record per session, including the burn-in sessions."""
    config = baseline_config() if config is None else config
    if steps < 1:
        raise ValueError("Use a positive step count.")
    names = [group.name for group in config.groups]
    groups = copy.deepcopy([group.agents for group in config.groups])
    agents = [agent for group in groups for agent in group]
    for agent in agents:
        if isinstance(agent, ShockTrader) and agent.step is not None and not 1 <= agent.step <= steps:
            raise ValueError("Use a shock step within the run.")
    dealer_agents = [agent for agent in agents if isinstance(agent, Dealer)]
    net_options = sum(dealer.option_units for dealer in dealer_agents)
    clearing = ClearingAccount()

    rng = random.Random(seed)
    activity = config.noise_activity(parameters)
    normal_factor = NormalDist().pdf(NormalDist().inv_cdf(1 - config.risk_tail)) / config.risk_tail
    log_spot = log_fundamental = math.log(config.initial_spot)
    spot = strike = config.initial_spot
    days_left = 0
    volatility = parameters.initial_volatility_annual
    rate = parameters.risk_free_rate_annual
    returns = deque(maxlen=config.volatility_window)
    simple_returns = deque(maxlen=config.risk_window)
    completed = []
    history = History(completed)

    for step in range(1, steps + 1):
        log_fundamental += parameters.fundamental_drift_daily + rng.gauss(
            0.0, parameters.fundamental_news_std_daily
        )
        renew = days_left == 0
        settlement = 0.0
        if renew:
            settlement = max(spot - strike, 0.0)
            strike = spot
            days_left = config.option_term
        noise_scale = parameters.noise_order_scale * activity.step(rng)
        common_shock = config.common_shock(rng)
        long_es, short_es, normal_es = tail_risk(simple_returns, volatility, config, normal_factor)
        session = Session(
            step=step, spot=spot, log_gap=log_fundamental - log_spot, volatility=volatility, rate=rate,
            trade_cost=config.trade_cost, volatility_floor=config.volatility_floor,
            quote_volatility=config.quote_volatility, long_es=long_es, short_es=short_es, normal_es=normal_es,
            log_returns=history, renew=renew, settlement=settlement, strike=strike, days_left=days_left,
            noise_scale=noise_scale, common_shock=common_shock, parameters=parameters, rng=rng,
        )
        if renew:
            for agent in agents:
                flow = agent.settle(session)
                if flow:
                    agent.cash += flow
                    clearing.receive(-flow)

        group_orders = [[agent.order(session) for agent in group] for group in groups]
        group_totals = [sum(orders, 0.0) for orders in group_orders]
        imbalance = 0.0
        for total in group_totals:
            imbalance += total

        log_return = config.price_impact(imbalance)
        log_spot += log_return
        spot = math.exp(log_spot)
        clearing.fill(imbalance, spot)
        fees = 0.0
        for group, orders in zip(groups, group_orders):
            for agent, order in zip(group, orders):
                fees += agent.trade(order, spot, config.trade_cost)
        clearing.receive(fees)

        returns.append(log_return)
        simple_returns.append(math.expm1(log_return))
        completed.append(log_return)
        if len(returns) == config.volatility_window:
            mean = sum(returns) / config.volatility_window
            variance = sum((value - mean)**2 for value in returns) / (config.volatility_window - 1)
            volatility = math.sqrt(TRADING_DAYS * variance)
        days_left -= 1
        quote = config.quote_volatility
        option_bid, _, _ = european_call(spot, strike, days_left, rate,
                                         quote(volatility, True, config.trade_cost, config.volatility_floor))
        option_ask, _, _ = european_call(spot, strike, days_left, rate,
                                         quote(volatility, False, config.trade_cost, config.volatility_floor))

        yield MarketStep(
            step=step,
            spot=spot,
            fundamental_value=math.exp(log_fundamental),
            log_return=log_return,
            annualized_volatility=volatility,
            option_strike=strike,
            option_days_left=days_left,
            option_bid=option_bid,
            option_ask=option_ask,
            dealer_option_units=net_options,
            dealer_gamma_at_signal=sum((dealer.gamma for dealer in dealer_agents), 0.0),
            stock_trading_fees=fees,
            groups={
                name: GroupStep(order=total, shares=sum((agent.shares for agent in group), 0.0),
                                cash=sum((agent.cash for agent in group), 0.0))
                for name, group, total in zip(names, groups, group_totals)
            },
            clearing=GroupStep(order=-imbalance, shares=clearing.shares, cash=clearing.cash),
        )


def write_csv(history, path):
    """Write market records to a CSV file and return the number of rows.

    Columns are the market fields, then ``<group>_order``, ``<group>_shares``, and ``<group>_cash``
    for each group in configuration order, the same three for ``clearing``, and ``in_analysis``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        names = None
        for record in history:
            if names is None:
                names = [*record.groups, "clearing"]
                writer.writerow([*MARKET_COLUMNS,
                                 *(f"{name}_{item}" for name in names for item in ("order", "shares", "cash")),
                                 "in_analysis"])
            states = [*record.groups.values(), record.clearing]
            writer.writerow([*(getattr(record, column) for column in MARKET_COLUMNS),
                             *(value for state in states for value in (state.order, state.shares, state.cash)),
                             int(record.step > BURN_IN)])
            rows += 1
    return rows


def load_parameters(path):
    values = json.loads(Path(path).read_text(encoding="utf-8"))["parameters"]
    if "trend_order_limit" in values:
        raise ValueError("These parameters belong to the previous model. Refit with calibrate_model.py fit.")
    return Parameters(**values)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parameters", type=Path, default=PROJECT_ROOT / "calibrated_parameters.json")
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
