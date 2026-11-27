"""Simulate a market with fundamentalists, trend followers, and option dealers"""

import argparse
from collections import deque
import csv
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parent
TRADING_DAYS = 252
BURN_IN = 200
ANALYSIS_STEPS = 1_200
TOTAL_STEPS = BURN_IN + ANALYSIS_STEPS
INITIAL_SPOT = 100.0
PRICE_IMPACT = 0.001
FUNDAMENTAL_ORDER_LIMIT = 1.6
FUNDAMENTAL_SCALES = tuple(0.055 + 0.070 * i / 39 for i in range(40))
MOMENTUM_SCALES = tuple(0.004 + 0.008 * i / 19 for i in range(20))
DEALER_COUNT = 20
OPTION_UNITS = 2.0
OPTION_TERM = 30
VOLATILITY_WINDOW = 20
VOLATILITY_FLOOR = 0.05


@dataclass(frozen=True, slots=True)
class Parameters:
    fundamental_news_std_daily: float
    trend_order_limit: float
    fundamental_drift_daily: float
    risk_free_rate_annual: float
    initial_volatility_annual: float

    def __post_init__(self):
        if not all(math.isfinite(getattr(self, field.name)) for field in fields(self)):
            raise ValueError("Use finite model parameters.")
        if self.fundamental_news_std_daily <= 0 or self.initial_volatility_annual <= 0:
            raise ValueError("Use positive news and initial market volatility.")
        if self.trend_order_limit < 0:
            raise ValueError("Use a nonnegative trend order limit.")


@dataclass(slots=True)
class Portfolio:
    shares: float = 0.0
    cash: float = 0.0

    def trade(self, shares, price):
        self.shares += shares
        self.cash -= shares * price


@dataclass(frozen=True, slots=True)
class MarketStep:
    step: int
    spot: float
    fundamental_value: float
    log_return: float
    annualized_volatility: float
    option_strike: float
    option_days_left: int
    option_mark: float
    dealer_option_units: float
    dealer_gamma_at_signal: float
    fundamental_order: float
    trend_order: float
    dealer_order: float
    shock_order: float
    liquidity_order: float
    fundamental_shares: float
    trend_shares: float
    dealer_shares: float
    liquidity_shares: float
    shock_trader_shares: float
    fundamental_cash: float
    trend_cash: float
    dealer_cash: float
    liquidity_cash: float
    shock_trader_cash: float


def european_call(spot, strike, days_left, rate, volatility):
    """Return the Black–Scholes price, delta, and gamma of a one-share call."""
    years = days_left / TRADING_DAYS
    if years == 0:
        delta = 1.0 if spot > strike else 0.0
        return max(spot - strike, 0.0), delta, 0.0
    scale = volatility * math.sqrt(years)
    d1 = (math.log(spot / strike) + (rate + volatility**2 / 2) * years) / scale
    d2 = d1 - scale
    delta = 0.5 * math.erfc(-d1 / math.sqrt(2))
    price = spot * delta - strike * math.exp(-rate * years) * 0.5 * math.erfc(-d2 / math.sqrt(2))
    gamma = math.exp(-d1**2 / 2) / (math.sqrt(2 * math.pi) * spot * scale)
    return max(price, 0.0), delta, gamma


def simulate(parameters, *, seed, long_fraction=0.5, steps=TOTAL_STEPS,
             shock_step=None, sell_quantity=0.0):
    """Yield one market record per session, including the burn-in sessions."""
    if not math.isfinite(long_fraction) or not 0 <= long_fraction <= 1:
        raise ValueError("Use a long fraction from 0 to 1.")
    long_dealers = round(DEALER_COUNT * long_fraction)
    if not math.isclose(DEALER_COUNT * long_fraction, long_dealers, rel_tol=0, abs_tol=1e-10):
        raise ValueError("The long fraction must give a whole number of dealers.")
    if steps < 1 or (shock_step is not None and not 1 <= shock_step <= steps):
        raise ValueError("Use a positive step count and a shock step within the run.")
    if not math.isfinite(sell_quantity) or sell_quantity < 0:
        raise ValueError("Use a finite nonnegative sell quantity.")
    if (shock_step is not None) != (sell_quantity > 0):
        raise ValueError("Supply a shock step together with a positive sell quantity.")

    rng = random.Random(seed)
    fundamentalists = [Portfolio() for _ in FUNDAMENTAL_SCALES]
    trend_followers = [Portfolio() for _ in range(2 * len(MOMENTUM_SCALES))]
    dealer_positions = [OPTION_UNITS] * long_dealers + [-OPTION_UNITS] * (DEALER_COUNT - long_dealers)
    dealers = [Portfolio() for _ in dealer_positions]
    net_options = sum(dealer_positions)
    liquidity = Portfolio()
    shock_trader = Portfolio()

    log_spot = log_fundamental = math.log(INITIAL_SPOT)
    spot = strike = INITIAL_SPOT
    days_left = 0
    hedge_shares_per_call = 0.0
    fast_momentum = slow_momentum = 0.0
    volatility = parameters.initial_volatility_annual
    rate = parameters.risk_free_rate_annual
    returns = deque(maxlen=VOLATILITY_WINDOW)

    for step in range(1, steps + 1):
        log_fundamental += parameters.fundamental_drift_daily + rng.gauss(
            0.0, parameters.fundamental_news_std_daily
        )
        if days_left == 0:
            settlement = max(spot - strike, 0.0)
            strike = spot
            days_left = OPTION_TERM
            premium, _, _ = european_call(spot, strike, days_left, rate, max(volatility, VOLATILITY_FLOOR))
            # The liquidity account buys from shorts and writes the contracts for longs.
            cash_per_call = settlement - premium
            liquidity.cash -= net_options * cash_per_call
            for dealer, position in zip(dealers, dealer_positions):
                dealer.cash += position * cash_per_call

        _, delta, gamma = european_call(spot, strike, days_left, rate, max(volatility, VOLATILITY_FLOOR))
        target_hedge = -delta
        hedge_order_per_call = target_hedge - hedge_shares_per_call
        hedge_shares_per_call = target_hedge

        value_gap = log_fundamental - log_spot
        fundamental_orders = [FUNDAMENTAL_ORDER_LIMIT * math.tanh(value_gap / scale)
                              for scale in FUNDAMENTAL_SCALES]
        trend_orders = [parameters.trend_order_limit * math.tanh(momentum / scale)**3
                        for momentum in (fast_momentum, slow_momentum) for scale in MOMENTUM_SCALES]
        fundamental_order = sum(fundamental_orders)
        trend_order = sum(trend_orders)
        dealer_order = net_options * hedge_order_per_call
        shock_order = -sell_quantity if step == shock_step else 0.0
        imbalance = fundamental_order + trend_order + dealer_order + shock_order

        log_return = PRICE_IMPACT * imbalance
        log_spot += log_return
        spot = math.exp(log_spot)
        liquidity.trade(-imbalance, spot)
        shock_trader.trade(shock_order, spot)
        for agent, order in zip(fundamentalists, fundamental_orders):
            agent.trade(order, spot)
        for agent, order in zip(trend_followers, trend_orders):
            agent.trade(order, spot)
        for dealer, position in zip(dealers, dealer_positions):
            dealer.trade(position * hedge_order_per_call, spot)

        returns.append(log_return)
        if len(returns) == VOLATILITY_WINDOW:
            mean = sum(returns) / VOLATILITY_WINDOW
            variance = sum((value - mean)**2 for value in returns) / (VOLATILITY_WINDOW - 1)
            volatility = math.sqrt(TRADING_DAYS * variance)
        fast_momentum += 0.4 * (log_return - fast_momentum)
        slow_momentum += 0.15 * (log_return - slow_momentum)
        days_left -= 1
        option_mark, _, _ = european_call(spot, strike, days_left, rate, max(volatility, VOLATILITY_FLOOR))

        yield MarketStep(
            step=step,
            spot=spot,
            fundamental_value=math.exp(log_fundamental),
            log_return=log_return,
            annualized_volatility=volatility,
            option_strike=strike,
            option_days_left=days_left,
            option_mark=option_mark,
            dealer_option_units=net_options,
            dealer_gamma_at_signal=net_options * gamma,
            fundamental_order=fundamental_order,
            trend_order=trend_order,
            dealer_order=dealer_order,
            shock_order=shock_order,
            liquidity_order=-imbalance,
            fundamental_shares=sum(agent.shares for agent in fundamentalists),
            trend_shares=sum(agent.shares for agent in trend_followers),
            dealer_shares=sum(dealer.shares for dealer in dealers),
            liquidity_shares=liquidity.shares,
            shock_trader_shares=shock_trader.shares,
            fundamental_cash=sum(agent.cash for agent in fundamentalists),
            trend_cash=sum(agent.cash for agent in trend_followers),
            dealer_cash=sum(dealer.cash for dealer in dealers),
            liquidity_cash=liquidity.cash,
            shock_trader_cash=shock_trader.cash,
        )


def load_parameters(path):
    return Parameters(**json.loads(path.read_text(encoding="utf-8"))["parameters"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parameters", type=Path, default=ROOT / "calibrated_parameters.json")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--long-fraction", type=float, default=0.5)
    parser.add_argument("--shock-step", type=int)
    parser.add_argument("--sell-quantity", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    try:
        parameters = load_parameters(args.parameters)
        history = list(simulate(parameters, seed=args.seed, long_fraction=args.long_fraction,
                                shock_step=args.shock_step, sell_quantity=args.sell_quantity))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            columns = [field.name for field in fields(MarketStep)]
            writer.writerow([*columns, "in_analysis"])
            for row in history:
                writer.writerow([*(getattr(row, name) for name in columns), int(row.step > BURN_IN)])
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.exit(1, f"Simulation failed. {exc}\n")
    print(f"Wrote {len(history)} sessions to {args.output}")


if __name__ == "__main__":
    main()
