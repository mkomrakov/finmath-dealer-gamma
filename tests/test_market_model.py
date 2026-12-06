"""The agents' rules, the dealers' hedges and the market's accounting"""

import contextlib
import csv
from dataclasses import asdict
import io
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

from dealer_gamma.agents import (
    Chartist, Dealer, Fundamentalist, KirmanTrader, NoiseTrader, View, build_market, dealers,
)
from dealer_gamma.market_model import (
    BURN_IN, IMPACT, MARKET_COLUMNS, OPTION_TERM, TRADE_COST, VOLATILITY_FLOOR, Parameters, crowd_interaction, main,
    simulate,
)
from dealer_gamma.pricing import european_call, leland_number, leland_volatility


PARAMETERS = Parameters(fundamental_news_std_daily=0.0059, noise_flow_std=4.0, crowd_position=2.0,
                        fundamental_drift_daily=0.0003, risk_free_rate_annual=0.02, initial_volatility_annual=0.2)


def view(**overrides):
    values = dict(step=1, price=100.0, value=100.0, log_returns=(), volatility=0.2, sentiment=0.5, rate=0.02)
    values.update(overrides)
    return View(**values)


def run(steps=60, seed=3, **kwargs):
    return list(simulate(PARAMETERS, seed=seed, steps=steps, **kwargs))


class PricingTests(unittest.TestCase):
    def test_call_price_and_greeks(self):
        price, delta, gamma = european_call(100, 100, 252, 0.05, 0.2)
        self.assertAlmostEqual(price, 10.4506, places=4)
        self.assertAlmostEqual(delta, 0.6368, places=4)
        self.assertAlmostEqual(gamma, 0.018762, places=5)

    def test_leland_number_and_volatility(self):
        # sigma = 20%, round-trip cost k = 20 bp, daily rebalancing: Le = 0.127 and sigma_hat = 21.23%
        self.assertAlmostEqual(leland_number(0.001, 0.2), 0.127, places=3)
        self.assertAlmostEqual(leland_volatility(0.2, False, 0.001, 0.05), 0.2123, places=4)

    def test_leland_correction_is_admissible_at_the_floor(self):
        self.assertLess(leland_number(TRADE_COST, VOLATILITY_FLOOR), 1)
        with self.assertRaisesRegex(ValueError, "undefined"):
            leland_volatility(0.01, True, TRADE_COST, 0.01)
        with self.assertRaisesRegex(ValueError, "positive"):
            leland_volatility(0.2, True, 0.0, 0.05)


class AgentTests(unittest.TestCase):
    def test_fundamentalist_orders_a_times_the_gap(self):
        self.assertAlmostEqual(Fundamentalist(key="f", strength=0.5).order(view(value=102.0)), 1.0)

    def test_chartist_orders_b_times_the_sign_of_the_lookback_move(self):
        chartist = Chartist(key="c", strength=0.1, lookback=2)
        self.assertEqual(chartist.order(view(log_returns=(0.01,))), 0.0)
        self.assertAlmostEqual(chartist.order(view(log_returns=(-0.5, 0.01, -0.02))), -0.1)

    def test_noise_trader_order_has_his_standard_deviation(self):
        trader = NoiseTrader(key="n", flow_std=2.0, rng=random.Random(1))
        draws = [trader.order(view()) for _ in range(20_000)]
        self.assertAlmostEqual(math.sqrt(math.fsum(d * d for d in draws) / len(draws)), 2.0, delta=0.05)

    def test_kirman_trader_trades_to_his_position(self):
        self.assertEqual(KirmanTrader(key="k", position=2.0, optimist=True, shares=0.5).order(view()), 1.5)
        self.assertEqual(KirmanTrader(key="k", position=2.0, optimist=False, shares=0.5).order(view()), -2.5)

    def test_crowd_interaction_follows_the_rates(self):
        crowd = [KirmanTrader(key=f"k{i:03d}", position=1.0, switching=0.5, herding=0.0) for i in range(100)]
        crowd_interaction(crowd, random.Random(4), duration=1.0)
        # Independent switching at rate 0.5 for one day leaves about 100(1 + e^-1)/2 ~ 68 optimists
        self.assertTrue(55 <= sum(agent.optimist for agent in crowd) <= 82)

    def test_dealer_rolls_at_the_previous_close_and_hedges_minus_n_delta(self):
        dealer = Dealer(key="d", option_units=-2.0, initial_term=3)
        dealer.roll(101.0, OPTION_TERM)
        self.assertEqual((dealer.strike, dealer.days_left), (101.0, 3))
        dealer.days_left = 0
        dealer.roll(104.0, OPTION_TERM)
        self.assertEqual((dealer.strike, dealer.days_left), (104.0, OPTION_TERM))
        curve = dealer.hedge_curve(view(price=104.0), TRADE_COST, VOLATILITY_FLOOR)
        _, delta, gamma = european_call(105.0, 104.0, OPTION_TERM, 0.02, leland_volatility(0.2, False, 0.001, 0.05))
        self.assertAlmostEqual(curve.order(105.0), 2.0 * delta)
        self.assertAlmostEqual(curve.gamma(105.0), -2.0 * gamma)
        self.assertGreater(curve.max_log_slope(), 0)
        with self.assertRaises(ValueError):
            Dealer(key="e", option_units=1.0, initial_term=1, strike=100.0).hedge_curve(view(), TRADE_COST, 0.05)

    def test_dealers_split_sides_over_a_fixed_staggered_schedule(self):
        half = dealers(0.5, 1.0, 30)
        quarter = dealers(0.25, 1.0, 30)
        self.assertEqual(sum(d.option_units > 0 for d in half), 20)
        self.assertEqual(sum(d.option_units > 0 for d in quarter), 10)
        self.assertEqual([d.initial_term for d in half], [d.initial_term for d in quarter])
        self.assertEqual(min(d.initial_term for d in half), 1)
        with self.assertRaises(ValueError):
            dealers(0.33, 1.0, 30)

    def test_the_baseline_has_three_hundred_agents_of_six_types(self):
        groups = build_market(PARAMETERS)
        self.assertEqual({name: len(group) for name, group in groups.items()},
                         {"fundamental": 40, "chartist": 40, "noise": 40, "crowd": 100, "dealer": 40, "maker": 40})
        self.assertNotIn("dealer", build_market(PARAMETERS, with_dealers=False))


class MarketTests(unittest.TestCase):
    def test_positions_sum_to_zero_with_the_clearing_account(self):
        for kwargs in (dict(), dict(long_fraction=0.0, units_per_dealer=4.0), dict(with_dealers=False)):
            for record in run(**kwargs):
                total = math.fsum([*record.shares.values(), record.clearing_shares])
                self.assertAlmostEqual(total, 0.0, places=9)

    def test_the_executed_price_solves_the_fixed_point(self):
        for record in run(long_fraction=0.0, units_per_dealer=2.0):
            self.assertLess(abs(record.clearing_residual), 1e-9)
            self.assertIsNotNone(record.clearing_certified)

    def test_without_dealers_the_price_moves_by_lambda_times_the_residual(self):
        history = run(with_dealers=False)
        price = 100.0
        for record in history:
            self.assertIsNone(record.clearing_certified)
            self.assertAlmostEqual(record.price, price * math.exp(IMPACT * record.clearing_volume
                                                                  * math.copysign(1, record.net_order)))
            price = record.price

    def test_the_same_seed_gives_the_same_run(self):
        self.assertEqual(run(seed=5), run(seed=5))

    def test_dealer_books_share_the_news_noise_and_crowd_paths(self):
        short, long = run(long_fraction=0.0), run(long_fraction=1.0)
        none = run(with_dealers=False)
        for paths in zip(short, long, none):
            self.assertEqual(len({record.fundamental_value for record in paths}), 1)
            self.assertEqual(len({record.optimist_share for record in paths}), 1)
        self.assertNotEqual([r.price for r in short], [r.price for r in long])

    def test_cli_writes_the_columns_and_the_clearing_account(self):
        with tempfile.TemporaryDirectory() as folder:
            parameters = Path(folder) / "parameters.json"
            parameters.write_text(json.dumps({"parameters": asdict(PARAMETERS)}))
            output = Path(folder) / "run.csv"
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--parameters", str(parameters), "--seed", "4", "--output", str(output)])
            with output.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        groups = ["fundamental", "chartist", "noise", "crowd", "dealer", "maker"]
        self.assertEqual(list(rows[0]), [*MARKET_COLUMNS, *(f"{name}_shares" for name in groups), "in_analysis"])
        self.assertIn("clearing_shares", rows[0])
        self.assertEqual(sum(int(row["in_analysis"]) for row in rows), len(rows) - BURN_IN)
        for row in rows:
            total = math.fsum([float(row["clearing_shares"]), *(float(row[f"{name}_shares"]) for name in groups)])
            self.assertAlmostEqual(total, 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
