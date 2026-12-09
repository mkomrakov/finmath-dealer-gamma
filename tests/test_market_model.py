"""Test the group orders, price formation, and position accounting."""

import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np

from dealer_gamma import market_model
from dealer_gamma.agents import chartist_order, dealers, fundamental_order, hedge_position, hedge_terms, sentiment
from dealer_gamma.market_model import (
    BURN_IN, IMPACT, MARKET_COLUMNS, OPTION_TERM, TRADE_COST, VOLATILITY_FLOOR, MarketStep, Parameters,
    load_parameters, simulate, write_csv,
)
from dealer_gamma.pricing import european_call, leland_number, leland_volatility


PARAMETERS = Parameters(fundamental_news_std_daily=0.0059, noise_flow_std=4.0, crowd_position=2.0,
                        fundamental_drift_daily=0.0003, risk_free_rate_annual=0.02, initial_volatility_annual=0.2)


def run(steps: int = 60, seed: int = 3, parameters: Parameters = PARAMETERS, **kwargs) -> list[MarketStep]:
    return list(simulate(parameters, seed=seed, steps=steps, **kwargs))


def residual(record: MarketStep) -> float:
    """Return the clearing residual of a session with dealers."""
    assert record.clearing_residual is not None, "a session with dealers records its clearing residual"
    return record.clearing_residual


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
    def test_fundamentalists_trade_the_price_gap(self):
        self.assertAlmostEqual(fundamental_order(102.0, 100.0), 5.0)

    def test_chartists_use_their_own_horizons(self):
        self.assertEqual(chartist_order([0.0, 0.1]), 0.0)
        self.assertEqual(chartist_order([0.0, -0.1, 0.1]), 0.25)
        closes = [0.0] * 21
        for horizon, close in ((2, -1.0), (5, 1.0), (10, -1.0), (20, 1.0)):
            closes[-1 - horizon] = close
        self.assertEqual(chartist_order(closes), 0.0)
        closes[0] = -1.0
        self.assertEqual(chartist_order(closes), 0.5)

    def test_crowd_interaction_follows_the_rates(self):
        count = sentiment(100, np.random.default_rng(4), switching=0.5, herding=0.0)
        # Independent switching leaves about 100(1 + exp(-1))/2 optimists after one session.
        self.assertTrue(55 <= count <= 82)

    def test_dealers_split_sides_over_a_fixed_staggered_schedule(self):
        half, half_terms = dealers(0.5, 1.0, 30)
        quarter, quarter_terms = dealers(0.25, 1.0, 30)
        self.assertEqual(sum(half > 0), 20)
        self.assertEqual(sum(quarter > 0), 10)
        np.testing.assert_array_equal(half_terms, quarter_terms)
        self.assertEqual(min(half_terms), 1)
        with self.assertRaises(ValueError):
            dealers(0.33, 1.0, 30)

    def test_dealer_target_matches_black_scholes_delta_for_both_sides(self):
        units = np.array([-2.0, 1.0])
        days = np.array([3, 20])
        strikes = np.array([104.0, 100.0])
        offset, scale = hedge_terms(np.log(strikes), days, units, 0.2, 0.02, TRADE_COST, VOLATILITY_FLOOR)
        target = hedge_position(math.log(105.0), units, offset, scale)
        expected = [-n * european_call(105.0, strike, term, 0.02,
                                       leland_volatility(0.2, n > 0, TRADE_COST, VOLATILITY_FLOOR))[1]
                    for n, strike, term in zip(units, strikes, days)]
        np.testing.assert_allclose(target, expected)

    def test_dealers_roll_expired_contracts_at_the_previous_close(self):
        original = market_model.hedge_terms
        contracts = []

        def observe(strikes, days, *args):
            contracts.append((strikes.copy(), days.copy()))
            return original(strikes, days, *args)

        with patch.object(market_model, "hedge_terms", side_effect=observe):
            history = run(steps=2)
        first_strikes, first_days = contracts[0]
        second_strikes, second_days = contracts[1]
        expired = first_days == 1
        self.assertTrue(expired.any())
        np.testing.assert_allclose(second_strikes[expired], math.log(history[0].price))
        np.testing.assert_allclose(second_strikes[~expired], first_strikes[~expired])
        np.testing.assert_array_equal(second_days[expired], OPTION_TERM)
        np.testing.assert_array_equal(second_days[~expired], first_days[~expired] - 1)


class MarketTests(unittest.TestCase):
    def test_positions_sum_to_zero_with_the_clearing_account(self):
        cases: tuple[dict[str, Any], ...] = (dict(), dict(long_fraction=0.0, units_per_dealer=4.0),
                                             dict(with_dealers=False))
        for kwargs in cases:
            for record in run(**kwargs):
                total = math.fsum([*record.shares.values(), record.clearing_shares])
                self.assertAlmostEqual(total, 0.0, places=9)

    def test_the_executed_price_solves_the_fixed_point(self):
        for record in run(long_fraction=0.0, units_per_dealer=2.0):
            self.assertLess(abs(residual(record)), 1e-9)
            self.assertIsNotNone(record.clearing_certified)

    def test_a_steep_first_book_segment_can_prevent_certification(self):
        def steep_quotes(price, inventory):
            size = np.full((len(inventory), 1), 0.0001)
            return (np.full_like(size, price - 2), size), (np.full_like(size, price + 2), size)

        with patch.object(market_model, "maker_quotes", side_effect=steep_quotes):
            record = run(steps=1, long_fraction=0.0)[0]
        self.assertFalse(record.clearing_certified)
        self.assertLess(abs(residual(record)), 1e-9)

    def test_makers_unload_half_their_positions_and_move_the_close(self):
        original_walk, original_quote = market_model.walk, market_model.maker_quotes
        for gap in (0.1, -0.1):
            with self.subTest(gap=gap):
                inventories, executions = [], []

                def observe_quote(price, inventory):
                    inventories.append(inventory.copy())
                    return original_quote(price, inventory)

                def observe_walk(order, book):
                    execution = original_walk(order, book)
                    executions.append(execution)
                    return execution

                quiet = replace(PARAMETERS, fundamental_news_std_daily=0.0, fundamental_drift_daily=0.0,
                                noise_flow_std=0.0, crowd_position=0.0, initial_gap=gap)
                with patch.object(market_model, "maker_quotes", side_effect=observe_quote), \
                     patch.object(market_model, "walk", side_effect=observe_walk):
                    first = run(steps=2, with_dealers=False, parameters=quiet)[0]
                fills = executions[0].maker_fills
                np.testing.assert_allclose(inventories[1], 0.5 * fills)
                unload = -0.5 * float(fills.sum())
                self.assertAlmostEqual(first.price, first.session_price * math.exp(IMPACT * unload))
                self.assertGreater((first.price - first.session_price) * gap, 0)
                self.assertAlmostEqual(first.clearing_shares, -executions[0].residual - unload)
                self.assertIsNone(first.clearing_certified)

    def test_starting_gap_sets_the_initial_fundamental_value(self):
        quiet = replace(PARAMETERS, fundamental_drift_daily=0, fundamental_news_std_daily=0, initial_gap=0.1)
        first = run(steps=1, parameters=quiet)[0]
        self.assertAlmostEqual(first.fundamental_value, 100 * math.exp(0.1))

    def test_old_parameter_files_use_zero_initial_gap(self):
        saved = {name: getattr(PARAMETERS, name) for name in PARAMETERS.__dataclass_fields__ if name != "initial_gap"}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "parameters.json"
            path.write_text(json.dumps({"parameters": saved}))
            self.assertEqual(load_parameters(path), PARAMETERS)

    def test_the_same_seed_gives_the_same_run(self):
        self.assertEqual(run(seed=5), run(seed=5))

    def test_dealer_books_share_the_news_noise_and_crowd_paths(self):
        short, long = run(long_fraction=0.0), run(long_fraction=1.0)
        none = run(with_dealers=False)
        for paths in zip(short, long, none):
            self.assertEqual(len({record.fundamental_value for record in paths}), 1)
            self.assertEqual(len({record.optimist_share for record in paths}), 1)
            self.assertEqual(len({record.shares["noise"] for record in paths}), 1)
        self.assertNotEqual([r.price for r in short], [r.price for r in long])

    def test_default_switches_give_the_plain_run(self):
        switched_on = run(crowd=True, fundamentalists=True, chartists=True, herding=market_model.HERDING)
        self.assertEqual(switched_on, run())


class AblationTests(unittest.TestCase):
    SWITCHES = {"fundamental": "fundamentalists", "chartist": "chartists", "crowd": "crowd"}

    @staticmethod
    def orders(**switches):
        """Orders on one shared market state, with more than 20 sessions of rising closes"""
        return market_model.taker_orders(103.0, 100.0, [0.001 * i for i in range(21)], 1.5, -2.0, **switches)

    def test_each_group_contributes_before_clearing(self):
        orders = self.orders()
        for name in market_model.TAKER_GROUPS:
            self.assertNotEqual(orders[name], 0.0, name)

    def test_a_switched_off_group_sends_nothing_and_the_rest_is_unchanged(self):
        orders = self.orders()
        for group, switch in self.SWITCHES.items():
            with self.subTest(group=group):
                ablated = self.orders(**{switch: False})
                self.assertEqual(ablated[group], 0.0)
                self.assertEqual({k: v for k, v in ablated.items() if k != group},
                                 {k: v for k, v in orders.items() if k != group})

    def test_a_switched_off_group_holds_nothing_in_the_market(self):
        baseline = run(steps=80)
        for group, switch in self.SWITCHES.items():
            with self.subTest(group=group):
                switched_off: dict[str, Any] = {switch: False}
                history = run(steps=80, **switched_off)
                self.assertTrue(all(record.shares[group] == 0.0 for record in history))
                self.assertTrue(any(record.shares[group] != 0.0 for record in baseline))
                for record, base in zip(history, baseline):
                    self.assertEqual(record.fundamental_value, base.fundamental_value)
                    self.assertEqual(record.shares["noise"], base.shares["noise"])
                    self.assertAlmostEqual(math.fsum([*record.shares.values(), record.clearing_shares]), 0.0,
                                           places=9)

    def test_no_herding_keeps_news_and_noise_and_the_crowd_orders(self):
        baseline, independent = run(steps=80), run(steps=80, herding=0.0)
        for record, base in zip(independent, baseline):
            self.assertEqual(record.fundamental_value, base.fundamental_value)
            self.assertEqual(record.shares["noise"], base.shares["noise"])
            self.assertTrue(0 <= record.optimist_share <= 1)
        self.assertTrue(any(record.shares["crowd"] != 0.0 for record in independent))

    def test_prediction_outcomes(self):
        from dealer_gamma.checks import prediction_outcome
        self.assertEqual(prediction_outcome((-0.3, -0.1), -1), "confirmed")
        self.assertEqual(prediction_outcome((0.1, 0.3), 1), "confirmed")
        self.assertEqual(prediction_outcome((-0.1, 0.2), -1), "undetermined")
        self.assertEqual(prediction_outcome((0.1, 0.3), -1), "contradicted")


class OutputTests(unittest.TestCase):
    def test_write_csv_writes_the_columns_and_the_clearing_account(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run.csv"
            write_csv(simulate(PARAMETERS, seed=4), output)
            with output.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        groups = ["fundamental", "chartist", "noise", "crowd", "dealer", "maker"]
        self.assertEqual(list(rows[0]), [*MARKET_COLUMNS, *(f"{name}_shares" for name in groups), "in_analysis"])
        self.assertTrue({"clearing_shares", "session_price", "vwap"}.issubset(rows[0]))
        self.assertEqual(sum(int(row["in_analysis"]) for row in rows), len(rows) - BURN_IN)
        for row in rows:
            total = math.fsum([float(row["clearing_shares"]), *(float(row[f"{name}_shares"]) for name in groups)])
            self.assertAlmostEqual(total, 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
