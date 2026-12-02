"""Check pricing, agent strategies, configuration, and the market's accounting"""

import contextlib
import csv
from dataclasses import dataclass, field, replace
import io
import math
from pathlib import Path
import random
import tempfile
import unittest

from dealer_gamma.agents import (
    Agent, AgentGroup, Arbitrageur, BandHedge, ClearingAccount, Dealer, History, NoiseTrader, PartialHedge,
    Session, ShockTrader, StudentTShock, arbitrageurs, dealers, full_hedge, historical_es, linear_response,
    no_risk_limit, noise_traders, normal_es, shock_trader, step_response, tanh_response,
)
from dealer_gamma.market_model import (
    BURN_IN, ConstantActivity, LinearImpact, MarketConfig, Parameters, SqrtImpact, baseline_config, main,
    simulate, tail_risk, write_csv,
)
from dealer_gamma.pricing import black_scholes_volatility, european_call, leland_volatility


PARAMETERS = Parameters(0.01, 0.4, 0.85, 0.0, 0.02, 0.2)
BASE = baseline_config()


def make_session(**overrides):
    values = dict(
        step=1, spot=100.0, log_gap=0.0, volatility=0.2, rate=0.02, trade_cost=BASE.trade_cost,
        volatility_floor=BASE.volatility_floor, quote_volatility=leland_volatility, long_es=0.01, short_es=0.01,
        normal_es=0.01, log_returns=History([]), renew=False, settlement=0.0, strike=100.0, days_left=30,
        noise_scale=0.4, common_shock=0.0, parameters=PARAMETERS, rng=random.Random(0),
    )
    values.update(overrides)
    return Session(**values)


def quote_sigma(volatility, is_long, config=BASE):
    return leland_volatility(volatility, is_long, config.trade_cost, config.volatility_floor)


@dataclass(slots=True, kw_only=True)
class Recorder(Agent):
    """Stateful test agent: counts sessions, remembers history lengths, and earns 1 on each renewal."""

    sessions: int = 0
    history_lengths: list = field(default_factory=list)
    last_returns: list = field(default_factory=list)

    def order(self, session):
        self.sessions += 1
        self.history_lengths.append(len(session.log_returns))
        self.last_returns.append(session.log_returns[-1] if session.log_returns else None)
        return 0.1 * session.rng.gauss(0, 1) - 0.01 * self.shares

    def settle(self, session):
        return 1.0


class PricingTests(unittest.TestCase):
    def test_call_price_and_greeks(self):
        price, delta, gamma = european_call(100, 100, 252, 0.05, 0.2)
        self.assertAlmostEqual(price, 10.4505835722)
        self.assertAlmostEqual(delta, 0.6368306512)
        self.assertAlmostEqual(gamma, 0.0187620173)
        self.assertEqual(european_call(110, 100, 0, 0.05, 0.2), (10, 1.0, 0.0))

    def test_leland_volatility_keeps_both_quotes_valid_at_the_floor(self):
        buyer, writer = quote_sigma(0.2, True), quote_sigma(0.2, False)
        self.assertLess(buyer, 0.2)
        self.assertGreater(writer, 0.2)
        self.assertAlmostEqual((buyer**2 + writer**2) / 2, 0.2**2)
        self.assertGreater(quote_sigma(0.0, True), 0)
        with self.assertRaisesRegex(ValueError, "Leland number"):
            leland_volatility(0.05, True, 0.002, 0.05)
        self.assertEqual(black_scholes_volatility(0.01, True, 0.002, 0.05), 0.05)


class AgentTests(unittest.TestCase):
    def test_arbitrage_position_responds_to_tail_risk_and_capital(self):
        returns = [-0.08, -0.05, -0.03] + [0.0] * 94 + [0.02, 0.04, 0.06]
        normal_factor = 0.0  # unused once the window is full
        long_risk, short_risk, _ = tail_risk(returns, 0.2, BASE, normal_factor)
        self.assertAlmostEqual(long_risk, 0.058)
        self.assertAlmostEqual(short_risk, 0.044)
        agent = Arbitrageur(response_scale=0.015)
        low_risk_order = agent.order(make_session(log_gap=0.1))
        high_risk_order = agent.order(make_session(log_gap=0.1, long_es=long_risk, short_es=short_risk))
        short_order = agent.order(make_session(log_gap=-0.1))
        self.assertGreater(low_risk_order, high_risk_order)
        self.assertGreater(high_risk_order, 0)
        self.assertAlmostEqual(short_order, -1.5)
        depleted = Arbitrageur(response_scale=0.015, shares=1, cash=-400)
        self.assertEqual(depleted.equity(100), 0)
        self.assertEqual(depleted.order(make_session(log_gap=0.1, long_es=long_risk)), -1)

    def test_arbitrage_strategies(self):
        self.assertEqual(linear_response(0.01, 0.02), 0.5)
        self.assertEqual(linear_response(0.05, 0.02), 1.0)
        self.assertEqual((step_response(0.0, 0.02), step_response(1e-9, 0.02)), (0.0, 1.0))
        self.assertAlmostEqual(tanh_response(0.02, 0.02), math.tanh(1))
        session = make_session(long_es=0.03, short_es=0.04, normal_es=0.05)
        self.assertEqual(historical_es(session), (0.03, 0.04))
        self.assertEqual(normal_es(session), (0.05, 0.05))
        self.assertEqual(no_risk_limit(session), (0.0, 0.0))
        # With no risk limit only leverage binds: 250 of equity at a price of 100 buys 2.5 shares.
        unlimited = Arbitrageur(response_scale=0.015, risk=no_risk_limit, response=step_response)
        self.assertEqual(unlimited.order(make_session(log_gap=0.1, long_es=1.0)), 2.5)

    def test_noise_trader_combines_common_and_own_shocks(self):
        rng = random.Random(5)
        own = random.Random(5).gauss(0, 1)
        trader = NoiseTrader(common_weight=0.8, own_weight=0.6)
        self.assertAlmostEqual(trader.order(make_session(noise_scale=2.0, common_shock=1.5, rng=rng)),
                               2.0 * (0.8 * 1.5 + 0.6 * own))
        shock = StudentTShock(5)
        draws = [shock(random.Random(seed)) for seed in range(20_000)]
        self.assertAlmostEqual(sum(value**2 for value in draws) / len(draws), 1.0, delta=0.1)
        with self.assertRaises(ValueError):
            StudentTShock(2)

    def test_dealer_settles_and_hedges_with_its_side_of_the_quote(self):
        session = make_session(renew=True, settlement=3.0)
        long_dealer = Dealer(option_units=2.0)
        short_dealer = Dealer(option_units=-2.0, shares=0.5)
        bid, buyer_delta, buyer_gamma = european_call(100, 100, 30, 0.02, quote_sigma(0.2, True))
        ask, writer_delta, writer_gamma = european_call(100, 100, 30, 0.02, quote_sigma(0.2, False))
        self.assertEqual(long_dealer.settle(session), 2.0 * (3.0 - bid))
        self.assertEqual(short_dealer.settle(session), -2.0 * (3.0 - ask))
        self.assertEqual((long_dealer.cash, short_dealer.cash), (0.0, 0.0))
        self.assertEqual(long_dealer.order(session), -2.0 * buyer_delta)
        self.assertEqual(short_dealer.order(session), 2.0 * writer_delta - 0.5)
        self.assertEqual((long_dealer.gamma, short_dealer.gamma), (2.0 * buyer_gamma, -2.0 * writer_gamma))
        plain = Dealer(option_units=2.0, quote_volatility=black_scholes_volatility)
        self.assertEqual(plain.order(session), -2.0 * european_call(100, 100, 30, 0.02, 0.2)[1])

    def test_hedge_strategies(self):
        self.assertEqual(full_hedge(-1.0, 0.5), -1.5)
        self.assertEqual(PartialHedge(0.5)(-1.0, 0.5), -0.75)
        self.assertEqual(BandHedge(0.2)(-1.0, -0.9), 0.0)
        self.assertEqual(BandHedge(0.2)(-1.0, 0.0), -1.0)
        with self.assertRaises(ValueError):
            PartialHedge(0.0)

    def test_clearing_and_shock_accounts(self):
        clearing = ClearingAccount()
        clearing.fill(3.0, price=10.0)
        clearing.receive(0.5)
        self.assertEqual((clearing.shares, clearing.cash), (-3.0, 30.5))
        trader = ShockTrader(step=5, quantity=25.0)
        self.assertEqual([trader.order(make_session(step=step)) for step in (4, 5, 6)], [0.0, -25.0, 0.0])
        self.assertEqual(ShockTrader().order(make_session()), 0.0)

    def test_builders_and_group_rules(self):
        scales = [agent.response_scale for agent in arbitrageurs(3, scales=(0.01, 0.03)).agents]
        for actual, expected in zip(scales, [0.01, 0.02, 0.03], strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual([agent.response_scale for agent in arbitrageurs().agents],
                         [0.015 + 0.030 * i / 39 for i in range(40)])
        self.assertEqual([agent.response_scale for agent in arbitrageurs(1).agents], [0.015])
        self.assertEqual([agent.option_units for agent in dealers(4, long_fraction=0.25).agents],
                         [2.0, -2.0, -2.0, -2.0])
        self.assertEqual(len(noise_traders(7).agents), 7)
        with self.assertRaisesRegex(ValueError, "whole number"):
            dealers(4, long_fraction=0.3)
        with self.assertRaisesRegex(ValueError, "reserved"):
            AgentGroup("clearing", [])
        with self.assertRaises(ValueError):
            shock_trader(step=3)


class ConfigurationTests(unittest.TestCase):
    def test_group_names_and_instances_must_be_distinct(self):
        with self.assertRaisesRegex(ValueError, "distinct group names"):
            MarketConfig(groups=(noise_traders(2), noise_traders(3)))
        shared = NoiseTrader()
        with self.assertRaisesRegex(ValueError, "separate agent instance"):
            MarketConfig(groups=(AgentGroup("a", [shared]), AgentGroup("b", [shared])))

    def test_with_group_replaces_or_appends(self):
        config = BASE.with_group(dealers(4, long_fraction=0.0))
        self.assertEqual([group.name for group in config.groups], ["arbitrage", "noise", "dealer", "shock"])
        self.assertEqual(len(config.group("dealer").agents), 4)
        config = config.with_group(AgentGroup("trend", [Recorder()])).without_group("noise")
        self.assertEqual([group.name for group in config.groups], ["arbitrage", "dealer", "shock", "trend"])
        with self.assertRaises(ValueError):
            BASE.with_shock(10, 0.0)

    def test_leland_domain_is_checked_wherever_leland_quotes(self):
        with self.assertRaisesRegex(ValueError, "Leland number"):
            replace(BASE, trade_cost=0.002)
        black_scholes_market = MarketConfig(
            groups=(dealers(quote_volatility=black_scholes_volatility),),
            trade_cost=0.002, quote_volatility=black_scholes_volatility,
        )
        self.assertEqual(black_scholes_market.trade_cost, 0.002)
        with self.assertRaisesRegex(ValueError, "Leland number"):
            MarketConfig(groups=(dealers(quote_volatility=leland_volatility),),
                         trade_cost=0.002, quote_volatility=black_scholes_volatility)

    def test_market_strategies(self):
        self.assertEqual(LinearImpact(0.001)(-25.0), -0.025)
        self.assertAlmostEqual(SqrtImpact(0.002)(-25.0), -0.01)
        rng = random.Random(3)
        state = rng.getstate()
        self.assertEqual(ConstantActivity()(PARAMETERS).step(rng), 1.0)
        self.assertEqual(rng.getstate(), state)


class SimulationTests(unittest.TestCase):
    def test_clearing_and_renewal_preserve_stock_and_cash(self):
        config = baseline_config(1.0).with_shock(4, 25.0)
        days = list(simulate(PARAMETERS, seed=13, config=config, steps=61))
        for day in days:
            self.assertAlmostEqual(day.total_shares(), 0.0, places=10)
            self.assertAlmostEqual(day.total_cash(), 0.0, places=8)
            self.assertGreaterEqual(day.option_ask, day.option_bid)

        first, expiry, renewal = days[0], days[29], days[30]
        premium, delta, _ = european_call(BASE.initial_spot, BASE.initial_spot, BASE.option_term,
                                          PARAMETERS.risk_free_rate_annual,
                                          quote_sigma(PARAMETERS.initial_volatility_annual, True))
        dealer_first = first.groups["dealer"]
        self.assertAlmostEqual(dealer_first.shares, -first.dealer_option_units * delta)
        first_dealer_fee = abs(dealer_first.order) * BASE.trade_cost * first.spot
        self.assertAlmostEqual(dealer_first.cash, -first.dealer_option_units * premium
                               - dealer_first.order * first.spot - first_dealer_fee)
        self.assertGreaterEqual(first.stock_trading_fees, first_dealer_fee)
        self.assertEqual(expiry.option_days_left, 0)
        self.assertEqual(expiry.option_bid, max(expiry.spot - expiry.option_strike, 0.0))
        self.assertEqual(expiry.option_bid, expiry.option_ask)
        self.assertEqual(renewal.option_strike, expiry.spot)
        new_premium, _, _ = european_call(expiry.spot, renewal.option_strike, BASE.option_term,
                                          PARAMETERS.risk_free_rate_annual,
                                          quote_sigma(expiry.annualized_volatility, True))
        expected_change = renewal.dealer_option_units * (expiry.option_bid - new_premium)
        renewal_order = renewal.groups["dealer"].order
        renewal_fee = abs(renewal_order) * BASE.trade_cost * renewal.spot
        self.assertAlmostEqual(renewal.groups["dealer"].cash - expiry.groups["dealer"].cash,
                               expected_change - renewal_order * renewal.spot - renewal_fee)

    def test_balanced_calls_have_distinct_hedges_and_shock_enters_once(self):
        baseline = list(simulate(PARAMETERS, seed=7, steps=3))
        shocked = list(simulate(PARAMETERS, seed=7, steps=3, config=BASE.with_shock(2, 25.0)))
        self.assertEqual(baseline[0], shocked[0])
        self.assertAlmostEqual(shocked[1].log_return - baseline[1].log_return, -25 * 0.001)
        self.assertEqual([row.groups["shock"].order for row in shocked], [0, -25, 0])
        self.assertEqual([row.groups["shock"].order for row in baseline], [0, 0, 0])
        self.assertTrue(all(day.dealer_option_units == 0 for day in shocked))
        self.assertNotEqual(baseline[0].groups["dealer"].order, 0.0)
        self.assertNotEqual(baseline[0].dealer_gamma_at_signal, 0.0)
        with self.assertRaisesRegex(ValueError, "within the run"):
            list(simulate(PARAMETERS, seed=7, steps=3, config=BASE.with_shock(4, 25.0)))

    def test_custom_agent_sees_completed_history_and_settles_without_double_booking(self):
        recorder = Recorder()
        config = BASE.with_group(AgentGroup("recorder", [recorder]))
        days = list(simulate(PARAMETERS, seed=11, config=config, steps=65))
        for day in days:
            self.assertAlmostEqual(day.total_shares(), 0.0, places=10)
            self.assertAlmostEqual(day.total_cash(), 0.0, places=8)
        # Calls renew on sessions 1, 31, and 61. The recorder's settle returns 1 each time, booked once.
        self.assertEqual(sum(day.option_days_left == BASE.option_term - 1 for day in days), 3)
        traded = math.fsum(day.groups["recorder"].order * day.spot * (1 + math.copysign(BASE.trade_cost,
                                                                                        day.groups["recorder"].order))
                           for day in days)
        self.assertAlmostEqual(days[-1].groups["recorder"].cash, 3.0 - traded, places=10)
        self.assertEqual(recorder.sessions, 0, "simulate must not change the configured agent")
        self.assertEqual(list(simulate(PARAMETERS, seed=11, config=config, steps=65)), days)

    def test_history_lengths_and_repeatability_with_stateful_agents(self):
        config = BASE.with_group(AgentGroup("recorder", [Recorder()]))
        runs = []
        for _ in range(2):
            days = []
            probe = []

            @dataclass(slots=True, kw_only=True)
            class Probe(Agent):
                def order(self, session):
                    probe.append((len(session.log_returns), tuple(session.log_returns[-2:])))
                    return 0.0

            probe_config = config.with_group(AgentGroup("probe", [Probe()]))
            days = list(simulate(PARAMETERS, seed=21, config=probe_config, steps=40))
            for step, (length, tail) in enumerate(probe, start=1):
                self.assertEqual(length, step - 1)
                self.assertEqual(tail, tuple(day.log_return for day in days[max(0, step - 3):step - 1]))
            runs.append([(day.spot, day.groups["recorder"].cash, day.groups["recorder"].shares) for day in days])
        self.assertEqual(runs[0], runs[1])
        template = config.group("recorder").agents[0]
        self.assertEqual((template.sessions, template.history_lengths, template.cash), (0, [], 0.0))

    def test_market_without_dealers_still_quotes_calls(self):
        config = BASE.without_group("dealer")
        days = list(simulate(PARAMETERS, seed=3, config=config, steps=35))
        for day in days:
            self.assertTrue(math.isfinite(day.option_bid) and math.isfinite(day.option_ask))
            self.assertLessEqual(day.option_bid, day.option_ask)
            self.assertEqual((day.dealer_option_units, day.dealer_gamma_at_signal), (0, 0.0))

    def test_write_csv_reports_every_group(self):
        config = BASE.with_group(AgentGroup("recorder", [Recorder()]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "run.csv"
            rows = write_csv(simulate(PARAMETERS, seed=2, config=config, steps=BURN_IN + 3), path)
            with path.open(newline="") as handle:
                records = list(csv.DictReader(handle))
        self.assertEqual(rows, BURN_IN + 3)
        header = list(records[0])
        self.assertIn("recorder_order", header)
        self.assertEqual(header[-4:], ["clearing_order", "clearing_shares", "clearing_cash", "in_analysis"])
        self.assertTrue(all(float(row["shock_order"]) == 0 and float(row["shock_cash"]) == 0 for row in records))
        self.assertEqual([row["in_analysis"] for row in records[-4:]], ["0", "1", "1", "1"])


class CommandLineTests(unittest.TestCase):
    def test_main_writes_csv_and_requires_both_shock_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "shock.csv"
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--seed", "5", "--long-fraction", "0", "--shock-step", "601", "--sell-quantity", "25",
                      "--output", str(output)])
            with output.open(newline="") as handle:
                records = list(csv.DictReader(handle))
        self.assertEqual(len(records), 1_400)
        self.assertEqual(float(records[600]["shock_order"]), -25.0)
        for arguments in (["--shock-step", "601"], ["--sell-quantity", "25"]):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    main(["--seed", "5", "--output", "unused.csv", *arguments])
                self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
