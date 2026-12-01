"""Simulate a market with constrained arbitrageurs, noise traders, and Leland dealers"""

import argparse
from collections import deque
import csv
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path
import random
from statistics import NormalDist


ROOT = Path(__file__).resolve().parent
TRADING_DAYS = 252
BURN_IN = 200
ANALYSIS_STEPS = 1_200
TOTAL_STEPS = BURN_IN + ANALYSIS_STEPS
INITIAL_SPOT = 100.0
PRICE_IMPACT = 0.001
ARBITRAGE_SCALES = tuple(0.015 + 0.030 * i / 39 for i in range(40))
ARBITRAGE_CAPITAL = 250.0
ARBITRAGE_LEVERAGE = 1.0
ARBITRAGE_SHORT_LIMIT = 1.5
ARBITRAGE_RISK_BUDGET = 0.02
RISK_WINDOW = 100
RISK_TAIL = 0.025
RISK_FLOOR = 0.005
NORMAL_ES_FACTOR = NormalDist().pdf(NormalDist().inv_cdf(1 - RISK_TAIL)) / RISK_TAIL
NOISE_TRADER_COUNT = 40
NOISE_LOG_ACTIVITY_STD = 0.7
DEALER_COUNT = 20
OPTION_UNITS = 2.0
OPTION_TERM = 30
VOLATILITY_WINDOW = 20
VOLATILITY_FLOOR = 0.05
TRADE_COST = 0.001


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


@dataclass(slots=True)
class Portfolio:
    shares: float = 0.0
    cash: float = 0.0

    def trade(self, shares, price, fee_rate=0.0):
        fee = fee_rate * price * abs(shares)
        self.shares += shares
        self.cash -= shares * price + fee
        return fee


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
    arbitrage_order: float
    noise_order: float
    dealer_order: float
    shock_order: float
    liquidity_order: float
    stock_trading_fees: float
    arbitrage_shares: float
    noise_shares: float
    dealer_shares: float
    liquidity_shares: float
    shock_trader_shares: float
    arbitrage_cash: float
    noise_cash: float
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


def leland_volatilities(volatility):
    """Return Leland-adjusted volatilities for the buyer and writer."""
    sigma = max(volatility, VOLATILITY_FLOOR)
    correction = math.sqrt(2 * TRADING_DAYS / math.pi) * (2 * TRADE_COST) / sigma
    return sigma * math.sqrt(1 - correction), sigma * math.sqrt(1 + correction)


def tail_mean(ordered_tail, mass):
    """Average a sorted tail, with a fractional weight on its boundary observation."""
    return (sum(ordered_tail[:-1]) + (mass - (len(ordered_tail) - 1)) * ordered_tail[-1]) / mass


def stock_tail_risk(simple_returns, volatility):
    """Estimate one-session long and short stock ES as fractions of notional."""
    if len(simple_returns) < RISK_WINDOW:
        estimate = max(RISK_FLOOR, NORMAL_ES_FACTOR * volatility / math.sqrt(TRADING_DAYS))
        return estimate, estimate
    ordered = sorted(simple_returns)
    mass = len(ordered) * RISK_TAIL
    count = math.ceil(mass)
    long_risk = -tail_mean(ordered[:count], mass)
    short_risk = tail_mean(ordered[-count:][::-1], mass)
    return max(RISK_FLOOR, long_risk), max(RISK_FLOOR, short_risk)


def arbitrage_orders(portfolios, gap, spot, long_risk, short_risk):
    """Set convergence positions under the cost, capital, borrow, and ES limits."""
    excess_gap = max(0.0, abs(gap) - 2 * TRADE_COST)
    risk = long_risk if gap >= 0 else short_risk
    capacity_per_dollar = min(ARBITRAGE_LEVERAGE, ARBITRAGE_RISK_BUDGET / risk) / spot
    orders = []
    for portfolio, scale in zip(portfolios, ARBITRAGE_SCALES):
        equity = max(0.0, ARBITRAGE_CAPITAL + portfolio.cash + portfolio.shares * spot)
        capacity = equity * capacity_per_dollar
        if gap < 0:
            capacity = min(capacity, ARBITRAGE_SHORT_LIMIT)
        target = math.copysign(capacity * min(1.0, excess_gap / scale), gap)
        orders.append(target - portfolio.shares)
    return orders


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
    arbitrageurs = [Portfolio() for _ in ARBITRAGE_SCALES]
    noise_traders = [Portfolio() for _ in range(NOISE_TRADER_COUNT)]
    dealer_positions = [OPTION_UNITS] * long_dealers + [-OPTION_UNITS] * (DEALER_COUNT - long_dealers)
    dealers = [Portfolio() for _ in dealer_positions]
    net_options = sum(dealer_positions)
    liquidity = Portfolio()
    shock_trader = Portfolio()

    log_spot = log_fundamental = math.log(INITIAL_SPOT)
    spot = strike = INITIAL_SPOT
    days_left = 0
    volatility = parameters.initial_volatility_annual
    rate = parameters.risk_free_rate_annual
    returns = deque(maxlen=VOLATILITY_WINDOW)
    simple_returns = deque(maxlen=RISK_WINDOW)
    persistence = parameters.noise_activity_persistence
    activity_innovation = math.sqrt(1 - persistence**2)
    noise_activity = 0.0

    for step in range(1, steps + 1):
        log_fundamental += parameters.fundamental_drift_daily + rng.gauss(
            0.0, parameters.fundamental_news_std_daily
        )
        renew = days_left == 0
        if renew:
            settlement = max(spot - strike, 0.0)
            strike = spot
            days_left = OPTION_TERM
        buyer_sigma, writer_sigma = leland_volatilities(volatility)
        bid, buyer_delta, buyer_gamma = european_call(spot, strike, days_left, rate, buyer_sigma)
        ask, writer_delta, writer_gamma = european_call(spot, strike, days_left, rate, writer_sigma)
        if renew:
            for dealer, position in zip(dealers, dealer_positions):
                option_cash = position * (settlement - (bid if position > 0 else ask))
                dealer.cash += option_cash
                liquidity.cash -= option_cash
        dealer_orders = [-position * (buyer_delta if position > 0 else writer_delta) - dealer.shares
                         for dealer, position in zip(dealers, dealer_positions)]
        dealer_gamma = OPTION_UNITS * (long_dealers * buyer_gamma - (DEALER_COUNT - long_dealers) * writer_gamma)

        long_risk, short_risk = stock_tail_risk(simple_returns, volatility)
        convergence_orders = arbitrage_orders(arbitrageurs, log_fundamental - log_spot, spot, long_risk, short_risk)
        noise_activity = persistence * noise_activity + activity_innovation * rng.gauss(0, 1)
        noise_scale = parameters.noise_order_scale * math.exp(
            NOISE_LOG_ACTIVITY_STD * noise_activity - NOISE_LOG_ACTIVITY_STD**2
        )
        common_noise = 0.8 * rng.gauss(0, 1)
        noise_orders = [noise_scale * (common_noise + 0.6 * rng.gauss(0, 1)) for _ in noise_traders]
        arbitrage_order = sum(convergence_orders)
        noise_order = sum(noise_orders)
        dealer_order = sum(dealer_orders)
        shock_order = -sell_quantity if step == shock_step else 0.0
        imbalance = arbitrage_order + noise_order + dealer_order + shock_order

        log_return = PRICE_IMPACT * imbalance
        log_spot += log_return
        spot = math.exp(log_spot)
        liquidity.trade(-imbalance, spot)
        fees = shock_trader.trade(shock_order, spot, TRADE_COST)
        for portfolios, orders in ((arbitrageurs, convergence_orders), (noise_traders, noise_orders),
                                   (dealers, dealer_orders)):
            for agent, order in zip(portfolios, orders):
                fees += agent.trade(order, spot, TRADE_COST)
        liquidity.cash += fees

        returns.append(log_return)
        simple_returns.append(math.expm1(log_return))
        if len(returns) == VOLATILITY_WINDOW:
            mean = sum(returns) / VOLATILITY_WINDOW
            variance = sum((value - mean)**2 for value in returns) / (VOLATILITY_WINDOW - 1)
            volatility = math.sqrt(TRADING_DAYS * variance)
        days_left -= 1
        buyer_sigma, writer_sigma = leland_volatilities(volatility)
        option_bid, _, _ = european_call(spot, strike, days_left, rate, buyer_sigma)
        option_ask, _, _ = european_call(spot, strike, days_left, rate, writer_sigma)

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
            dealer_gamma_at_signal=dealer_gamma,
            arbitrage_order=arbitrage_order,
            noise_order=noise_order,
            dealer_order=dealer_order,
            shock_order=shock_order,
            liquidity_order=-imbalance,
            stock_trading_fees=fees,
            arbitrage_shares=sum(agent.shares for agent in arbitrageurs),
            noise_shares=sum(agent.shares for agent in noise_traders),
            dealer_shares=sum(dealer.shares for dealer in dealers),
            liquidity_shares=liquidity.shares,
            shock_trader_shares=shock_trader.shares,
            arbitrage_cash=sum(agent.cash for agent in arbitrageurs),
            noise_cash=sum(agent.cash for agent in noise_traders),
            dealer_cash=sum(dealer.cash for dealer in dealers),
            liquidity_cash=liquidity.cash,
            shock_trader_cash=shock_trader.cash,
        )


def load_parameters(path):
    values = json.loads(path.read_text(encoding="utf-8"))["parameters"]
    if "trend_order_limit" in values:
        raise ValueError("These parameters belong to the previous model. Refit with calibrate_model.py fit.")
    return Parameters(**values)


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
