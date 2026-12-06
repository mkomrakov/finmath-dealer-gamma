"""Simulate a market of heterogeneous agents with Leland option dealers

One session, all decisions simultaneous
1. News moves the fundamental value V*. Expired dealer calls roll into new at-the-money calls at the previous close
2. Every taker returns an order from the view of the previous close, every dealer a hedge curve
3. ``exchange.solve_clearing`` finds the price S at which the curves, the other orders and the impact rule agree,
   using the book of the previous close
4. ``exchange.execute`` walks the book with the net order and gives the residual to the clearing account.
   Every trade settles at S, every taker gets his whole order
5. The crowd switches by Gillespie until the next session and the makers quote around S
"""

import argparse
from collections import deque
import csv
from dataclasses import dataclass, field, fields
import json
import math
from pathlib import Path
import random

from . import PROJECT_ROOT
from .agents import Dealer, KirmanTrader, MarketMaker, View, build_market
from .exchange import GRID_STEP, book_residual, execute, solve_clearing
from .facts import kirman_alpha
from .pricing import TRADING_DAYS, leland_volatility


BURN_IN = 200
ANALYSIS_STEPS = 1_200
TOTAL_STEPS = BURN_IN + ANALYSIS_STEPS
PARAMETERS_PATH = PROJECT_ROOT / "calibrated_parameters.json"

IMPACT = 0.001
TRADE_COST = 0.001
INITIAL_SPOT = 100.0
OPTION_TERM = 30
VOLATILITY_WINDOW = 20
VOLATILITY_FLOOR = 0.05
CLEARING_TOLERANCE = 1e-9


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


MARKET_COLUMNS = tuple(item.name for item in fields(MarketStep) if item.name != "shares")


def _optimist_share(crowd):
    return math.fsum(1.0 for agent in crowd if agent.optimist) / len(crowd) if crowd else None


def _initialise_crowd(crowd, seed):
    """Draw the initial optimist share from the stationary law Beta(alpha, alpha) of the crowd"""
    rng = random.Random(f"{seed}/kirman-init")
    alpha = kirman_alpha(len(crowd), crowd[0].switching, crowd[0].herding)
    share = 0.5 if math.isinf(alpha) else rng.betavariate(alpha, alpha)
    ordered = list(crowd)
    rng.shuffle(ordered)
    optimists = round(share * len(ordered))
    for index, agent in enumerate(ordered):
        agent.optimist = index < optimists


def crowd_interaction(crowd, rng, duration=1.0):
    """Run the Kirman process for ``duration`` days with the Gillespie algorithm

    With n optimists among N, a pessimist turns optimist at total rate (N - n)(eps + h n/N) and an optimist turns
    pessimist at n(eps + h (N - n)/N), each event picks the trader who changes uniformly among those of his view
    """
    size = len(crowd)
    switching, herding = crowd[0].switching, crowd[0].herding
    optimists = [agent for agent in crowd if agent.optimist]
    pessimists = [agent for agent in crowd if not agent.optimist]
    elapsed = 0.0
    while True:
        n = len(optimists)
        up = (size - n) * (switching + herding * n / size)
        down = n * (switching + herding * (size - n) / size)
        elapsed += rng.expovariate(up + down)
        if elapsed > duration:
            return
        source, target = (pessimists, optimists) if rng.random() * (up + down) < up else (optimists, pessimists)
        agent = source.pop(rng.randrange(len(source)))
        agent.optimist = not agent.optimist
        target.append(agent)
        target.sort(key=lambda item: item.key)


def simulate(parameters, *, seed, long_fraction=0.5, units_per_dealer=1.0, with_dealers=True, steps=TOTAL_STEPS):
    """Yield one market record per session, including the burn-in sessions

    News, noise orders and crowd switching draw from streams seeded by ``seed`` and the agent keys only, so runs
    with the same seed and different dealer books share those paths
    """
    if steps < 1:
        raise ValueError("Use a positive step count.")
    leland_volatility(VOLATILITY_FLOOR, True, TRADE_COST, VOLATILITY_FLOOR)
    groups = build_market(parameters, long_fraction=long_fraction, units_per_dealer=units_per_dealer,
                          with_dealers=with_dealers, option_term=OPTION_TERM)
    agents = [agent for group in groups.values() for agent in group]
    for agent in agents:
        agent.rng = random.Random(f"{seed}/{agent.key}")
    makers = [agent for agent in agents if isinstance(agent, MarketMaker)]
    dealer_agents = [agent for agent in agents if isinstance(agent, Dealer)]
    takers = [agent for agent in agents if not isinstance(agent, (MarketMaker, Dealer))]
    crowd = [agent for agent in agents if isinstance(agent, KirmanTrader)]
    news = random.Random(f"{seed}/news")
    meetings = random.Random(f"{seed}/crowd")
    _initialise_crowd(crowd, seed)

    price = INITIAL_SPOT
    log_value = math.log(INITIAL_SPOT)
    volatility = parameters.initial_volatility_annual
    returns = deque(maxlen=VOLATILITY_WINDOW)
    sentiment = _optimist_share(crowd)
    clearing_shares = 0.0
    quotes = [maker.quote(price) for maker in makers]

    for step in range(1, steps + 1):
        log_value += parameters.fundamental_drift_daily + parameters.fundamental_news_std_daily * news.gauss(0, 1)
        for dealer in dealer_agents:
            dealer.roll(price, OPTION_TERM)
        view = View(step=step, price=price, value=math.exp(log_value), log_returns=tuple(returns),
                    volatility=volatility, sentiment=sentiment, rate=parameters.risk_free_rate_annual)
        orders = [agent.order(view) for agent in takers]
        fixed = math.fsum(orders)
        curves = [dealer.hedge_curve(view, TRADE_COST, VOLATILITY_FLOOR) for dealer in dealer_agents]
        start = math.log(price)

        solution = None
        hedges = []
        if curves:
            def excess(log_price):
                net = fixed + math.fsum(curve.order(math.exp(log_price)) for curve in curves)
                return log_price - start - IMPACT * book_residual(net, quotes)

            # |delta| <= 1, so |Q| and |R| stay below this bound and the root lies within IMPACT times it
            bound = IMPACT * (abs(fixed) + math.fsum(abs(c.units) + abs(c.shares) for c in curves)) + GRID_STEP
            certified = IMPACT * math.fsum(curve.max_log_slope() for curve in curves) < 1
            solution = solve_clearing(excess, start, bound, certified=certified)
            hedges = [curve.order(math.exp(solution.log_price)) for curve in curves]

        net = fixed + math.fsum(hedges)
        execution = execute(net, quotes, price, IMPACT)
        residual = None
        if solution is not None:
            residual = math.log(execution.price) - solution.log_price
            if abs(residual) > CLEARING_TOLERANCE:
                raise ArithmeticError(f"Session {step}: the executed price misses the clearing price by "
                                      f"{residual:.3g} in logs.")

        for agent, order in zip(takers, orders):
            agent.shares += order
        for dealer, curve, hedge in zip(dealer_agents, curves, hedges):
            dealer.shares += hedge
            dealer.gamma = curve.gamma(execution.price)
        for maker, fill in zip(makers, execution.maker_fills):
            maker.shares += fill
        clearing_shares -= execution.residual

        log_return = math.log(execution.price / price)
        price = execution.price
        returns.append(log_return)
        if len(returns) == VOLATILITY_WINDOW:
            mean = math.fsum(returns) / VOLATILITY_WINDOW
            variance = math.fsum((r - mean)**2 for r in returns) / (VOLATILITY_WINDOW - 1)
            volatility = math.sqrt(TRADING_DAYS * variance)
        for dealer in dealer_agents:
            dealer.days_left -= 1
        crowd_interaction(crowd, meetings)
        sentiment = _optimist_share(crowd)
        quotes = [maker.quote(price) for maker in makers]

        yield MarketStep(
            step=step, price=price, log_return=log_return, volatility=volatility, optimist_share=sentiment,
            fundamental_value=math.exp(log_value), net_order=net, book_volume=execution.book_volume,
            clearing_volume=abs(execution.residual), clearing_shares=clearing_shares,
            dealer_gamma=math.fsum(dealer.gamma for dealer in dealer_agents),
            clearing_certified=None if solution is None else solution.certified, clearing_residual=residual,
            shares={name: math.fsum(agent.shares for agent in group) for name, group in groups.items()},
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--parameters", type=Path, default=PARAMETERS_PATH)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--long-fraction", type=float, default=0.5)
    parser.add_argument("--units-per-dealer", type=float, default=1.0)
    parser.add_argument("--no-dealers", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        history = simulate(load_parameters(args.parameters), seed=args.seed, long_fraction=args.long_fraction,
                           units_per_dealer=args.units_per_dealer, with_dealers=not args.no_dealers)
        rows = write_csv(history, args.output)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, ArithmeticError) as exc:
        parser.exit(1, f"Simulation failed. {exc}\n")
    print(f"Wrote {rows} sessions to {args.output}")


if __name__ == "__main__":
    main()
