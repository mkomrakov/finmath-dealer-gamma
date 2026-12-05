"""Check the agents' rules, the builders, the population rule and the market's accounting"""

import contextlib
import csv
from dataclasses import dataclass, replace
import io
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

from dealer_gamma.agents import (
    Agent, AgentGroup, Chartist, CrowdView, Dealer, DealerView, FundamentalView, Fundamentalist, HFTView,
    HighFrequencyTrader, KirmanTrader, MakerView, MarketMaker, NoiseTrader, PublicView, View, chartists, dealers,
    fundamentalists, high_frequency_traders, historical_es, kirman_crowd, market_makers, no_risk_limit,
    noise_traders, normal_es,
)
from dealer_gamma.exchange import Touch
from dealer_gamma.market_model import (
    BURN_IN, LinearImpact, MarketConfig, Parameters, SqrtImpact, baseline_config, crowd_interaction,
    load_parameters, main, population, simulate, write_csv,
)
from dealer_gamma.pricing import black_scholes_volatility, european_call, leland_volatility


PARAMETERS = Parameters(fundamental_news_std_daily=0.0059, noise_flow_std=4.0, crowd_position=2.0,
                        fundamental_drift_daily=0.0003, risk_free_rate_annual=0.02, initial_volatility_annual=0.2)
BASE = baseline_config()


def public(**overrides):
    values = dict(step=1, price=100.0, log_returns=(), volatility=0.2, rate=0.02, trade_cost=0.001)
    values.update(overrides)
    return PublicView(**values)


def fundamental_view(**overrides):
    values = dict(step=1, price=100.0, log_returns=(), volatility=0.2, rate=0.02, trade_cost=0.001,
                  value_estimate=100.0, long_es=0.01, short_es=0.01, normal_long_es=0.02, normal_short_es=0.03)
    values.update(overrides)
    return FundamentalView(**values)


def dealer_view(**overrides):
    values = dict(step=1, price=100.0, log_returns=(), volatility=0.2, rate=0.02, trade_cost=0.001, strike=100.0,
                  days_left=30, renew=False, settlement=0.0, quote_volatility=leland_volatility,
                  volatility_floor=0.05)
    values.update(overrides)
    return DealerView(**values)


def run(config, steps=60, seed=3, parameters=PARAMETERS):
    return list(simulate(parameters, seed=seed, config=config, steps=steps))


class PricingTests(unittest.TestCase):
    def test_call_price_and_greeks(self):
        price, delta, gamma = european_call(100, 100, 252, 0.05, 0.2)
        self.assertAlmostEqual(price, 10.4505835722)
        self.assertAlmostEqual(delta, 0.6368306512)
        self.assertAlmostEqual(gamma, 0.0187620173)
        self.assertEqual(european_call(110, 100, 0, 0.05, 0.2), (10, 1.0, 0.0))

    def test_leland_volatility_keeps_both_quotes_valid_at_the_floor(self):
        buyer, writer = leland_volatility(0.2, True, 0.001, 0.05), leland_volatility(0.2, False, 0.001, 0.05)
        self.assertLess(buyer, 0.2)
        self.assertGreater(writer, 0.2)
        self.assertAlmostEqual((buyer**2 + writer**2) / 2, 0.2**2)
        self.assertGreater(leland_volatility(0.0, True, 0.001, 0.05), 0)
        with self.assertRaisesRegex(ValueError, "Leland number"):
            leland_volatility(0.05, True, 0.002, 0.05)
        self.assertEqual(black_scholes_volatility(0.01, True, 0.002, 0.05), 0.05)


class AgentRuleTests(unittest.TestCase):
    def test_fundamentalist_orders_a_times_the_gap_inside_his_limits(self):
        agent = Fundamentalist(strength=0.05)
        self.assertAlmostEqual(agent.order(fundamental_view(value_estimate=104.0)), 0.2)
        self.assertAlmostEqual(agent.order(fundamental_view(value_estimate=96.0)), -0.2)
        # Upper bound: equity 2500 * min(1, 0.02/0.01) / 100 = 25 shares
        strong = Fundamentalist(strength=10.0)
        self.assertAlmostEqual(strong.order(fundamental_view(value_estimate=110.0)), 25.0)
        # The ES budget binds when ES exceeds 2%: 0.02/0.04 = half the equity
        self.assertAlmostEqual(strong.order(fundamental_view(value_estimate=110.0, long_es=0.04)), 12.5)
        # Lower bound: min(25, short limit 15)
        self.assertAlmostEqual(strong.order(fundamental_view(value_estimate=90.0)), -15.0)
        # A position above the bound is cut back even when the gap says buy, as a margin call
        loaded = Fundamentalist(strength=0.05, shares=30.0, cash=-3000.0)
        self.assertLess(loaded.order(fundamental_view(value_estimate=101.0)), 0)
        depleted = Fundamentalist(strength=0.05, shares=1.0, cash=-4000.0)
        self.assertEqual(depleted.equity(100.0), 0.0)
        self.assertEqual(depleted.order(fundamental_view(value_estimate=110.0)), -1.0)

    def test_fundamentalist_risk_rules(self):
        view = fundamental_view()
        self.assertEqual(historical_es(view), (0.01, 0.01))
        self.assertEqual(normal_es(view), (0.02, 0.03))
        self.assertEqual(no_risk_limit(view), (0.0, 0.0))
        unlimited = Fundamentalist(strength=10.0, risk=no_risk_limit)
        self.assertAlmostEqual(unlimited.order(fundamental_view(value_estimate=110.0, long_es=1.0)), 25.0)

    def test_chartist_orders_b_times_the_sign_of_the_lookback_move(self):
        agent = Chartist(strength=0.025, lookback=3)
        self.assertEqual(agent.order(public(log_returns=(0.01, 0.01))), 0.0)
        self.assertEqual(agent.order(public(log_returns=(-0.5, 0.01, 0.01, -0.01))), 0.025)
        self.assertEqual(agent.order(public(log_returns=(0.01, -0.02, 0.0))), -0.025)
        self.assertEqual(agent.order(public(log_returns=(0.01, -0.01, 0.0))), 0.0)

    def test_noise_trader_order_is_gaussian_with_the_group_flow_share(self):
        group = noise_traders(16)
        self.assertEqual(group.agents[0].flow_share, 0.25)
        trader = NoiseTrader(flow_share=0.25, rng=random.Random(1))
        view = View(step=1, parameters=(("noise_flow_std", 4.0),))
        draws = [trader.order(view) for _ in range(20_000)]
        self.assertAlmostEqual(sum(draws) / len(draws), 0.0, delta=0.03)
        self.assertAlmostEqual(math.fsum(d * d for d in draws) / len(draws), 1.0, delta=0.05)

    def test_kirman_trader_trades_to_his_position(self):
        view = CrowdView(step=1, parameters=(("crowd_position", 2.0),), sentiment=0.3)
        self.assertEqual(KirmanTrader(optimist=True, shares=0.5).order(view), 1.5)
        self.assertEqual(KirmanTrader(optimist=False, shares=0.5).order(view), -2.5)

    def test_crowd_interaction_keeps_the_crowd_and_follows_the_rates(self):
        crowd = list(kirman_crowd(100, herding=0.0, switching=0.5).agents)
        for agent in crowd:
            agent.optimist = True
        rng = random.Random(4)
        events = crowd_interaction(crowd, rng, duration=1.0)
        optimists = sum(agent.optimist for agent in crowd)
        self.assertGreater(events, 20)
        # Independent switching at rate 0.5 for one day leaves about 100(1 + e^-1)/2 ~ 68 optimists
        self.assertTrue(55 <= optimists <= 82, optimists)
        self.assertEqual(crowd_interaction([], rng), 0)

    def test_dealer_settles_and_holds_minus_n_delta(self):
        dealer = Dealer(option_units=-2.0)
        view = dealer_view(renew=True, settlement=3.0)
        price, delta, gamma = view.quote(leland_volatility, False)
        self.assertAlmostEqual(dealer.settle(view), -2.0 * (3.0 - price))
        self.assertAlmostEqual(dealer.order(view), 2.0 * delta)
        self.assertAlmostEqual(dealer.gamma, -2.0 * gamma)
        long = Dealer(option_units=1.0, shares=-0.2, quote_volatility=black_scholes_volatility)
        _, long_delta, _ = view.quote(black_scholes_volatility, True)
        self.assertAlmostEqual(long.order(view), -long_delta + 0.2)

    def test_market_maker_quotes_eq_11_3_and_withdraws_at_the_limit(self):
        maker = MarketMaker(half_spread=0.03, skew=2.0, size=0.1, inventory_limit=0.6, shares=0.25)
        quote = maker.quote(MakerView(step=1, reference_price=100.0))
        self.assertAlmostEqual(quote.bid, 100.0 - 0.03 - 2.0 * 0.25)
        self.assertAlmostEqual(quote.ask, 100.0 + 0.03 - 2.0 * 0.25)
        self.assertEqual((quote.bid_size, quote.ask_size), (0.1, 0.1))
        full = MarketMaker(size=0.1, inventory_limit=0.6, shares=0.6).quote(MakerView(step=1, reference_price=100.0))
        self.assertEqual((full.bid_size, full.ask_size), (0.0, 0.1))
        near = MarketMaker(size=0.1, inventory_limit=0.6, shares=-0.55).quote(MakerView(step=1, reference_price=100.0))
        self.assertAlmostEqual(near.ask_size, 0.05)

    def test_hft_cancels_after_volume_beyond_the_makers_depth(self):
        hft = HighFrequencyTrader(half_spread=0.01, size=0.05)
        touch = Touch(99.97, 4.0, 100.03, 4.0)
        quiet = hft.quote(HFTView(step=1, reference_price=100.0, touch=touch, flow=3.0))
        self.assertEqual((quiet.bid_size, quiet.ask_size), (0.05, 0.05))
        self.assertAlmostEqual(quiet.ask - quiet.bid, 0.02)
        busy = hft.quote(HFTView(step=1, reference_price=100.0, touch=touch, flow=-5.0))
        self.assertEqual((busy.bid_size, busy.ask_size), (0.0, 0.0))


class BuilderTests(unittest.TestCase):
    def test_group_totals_set_the_agent_sizes(self):
        group = fundamentalists(40, total_strength=5.0)
        strengths = [agent.strength for agent in group.agents]
        self.assertAlmostEqual(math.fsum(strengths), 5.0)
        self.assertAlmostEqual(min(strengths), 0.0625)
        self.assertAlmostEqual(max(strengths), 0.1875)
        self.assertAlmostEqual(math.fsum(agent.strength for agent in chartists(40).agents), 1.0)
        makers = market_makers(40, depth=4.0, inventory=24.0, skew_total=0.05)
        self.assertAlmostEqual(makers.agents[0].size, 0.1)
        self.assertAlmostEqual(makers.agents[0].inventory_limit, 0.6)
        self.assertAlmostEqual(makers.agents[0].skew, 2.0)
        self.assertTrue(all(isinstance(agent, HighFrequencyTrader) for agent in high_frequency_traders().agents))

    def test_dealers_split_sides_and_stagger_expiries(self):
        initial_terms = {agent.key: agent.initial_term for agent in dealers(40, long_fraction=0.0).agents}
        self.assertEqual(set(initial_terms.values()), set(range(1, 31)))
        for long_count in (0, 10, 20, 30, 40):
            with self.subTest(long_count=long_count):
                group = dealers(40, long_fraction=long_count / 40, total_units=40.0, option_term=30)
                self.assertEqual(sum(agent.is_long for agent in group.agents), long_count)
                self.assertTrue(all(abs(agent.option_units) == 1.0 for agent in group.agents))
                self.assertEqual({agent.key: agent.initial_term for agent in group.agents}, initial_terms)
        self.assertEqual({agent.initial_term for agent in dealers(4, stagger=False).agents}, {30})
        with self.assertRaisesRegex(ValueError, "whole number"):
            dealers(40, long_fraction=0.33)

    def test_keys_are_unique_and_stable(self):
        keys = [agent.key for group in BASE.groups for agent in group.agents]
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(BASE.group("crowd").agents[7].key, "crowd-007")
        self.assertEqual(AgentGroup("probe", [NoiseTrader()]).agents[0].key, "probe-000")


class PopulationTests(unittest.TestCase):
    def test_baseline_meets_the_reporting_rule(self):
        agents = [agent for group in BASE.groups for agent in group.agents]
        counts = population(agents)
        self.assertEqual(sum(counts.values()), 340)
        self.assertEqual(counts["kirman"], 100)
        self.assertTrue(all(count >= 34 for count in counts.values()))
        self.assertEqual([group.name for group in BASE.groups],
                         ["fundamental", "chartist", "noise", "crowd", "dealer", "maker", "hft"])

    def test_small_or_unbalanced_populations_need_debug(self):
        with self.assertRaisesRegex(ValueError, "at least 100"):
            MarketConfig(groups=(noise_traders(10),))
        with self.assertRaisesRegex(ValueError, "less than 10%"):
            MarketConfig(groups=(noise_traders(200), chartists(10), fundamentalists(40)))
        MarketConfig(groups=(noise_traders(10),), debug=True)
        with self.assertRaisesRegex(ValueError, "unique key"):
            MarketConfig(groups=(AgentGroup("a", [NoiseTrader(key="x")]), AgentGroup("b", [NoiseTrader(key="x")])),
                         debug=True)


@dataclass(slots=True, kw_only=True)
class Gambler(Agent):
    """Draws ``draws`` random numbers each session and never trades"""

    draws: int = 0
    kind = "gambler"

    def order(self, view):
        for _ in range(self.draws):
            self.rng.random()
        return 0.0


class SimulationTests(unittest.TestCase):
    def test_stock_and_cash_are_conserved_every_session(self):
        for record in run(BASE.with_shock(30, 20.0), steps=80):
            self.assertAlmostEqual(record.total_shares(), 0.0, places=8)
            self.assertAlmostEqual(record.total_cash(), 0.0, places=6)
        self.assertEqual(record.external.shares, -20.0)

    def test_closing_maker_crosses_leave_an_uncrossed_book(self):
        history = run(BASE, steps=220)
        self.assertTrue(any(record.maker_crossed_volume > 0 for record in history))
        for record in history:
            if record.best_bid is not None and record.best_ask is not None:
                self.assertLessEqual(record.best_bid, record.best_ask)
            self.assertAlmostEqual(record.total_shares(), 0.0, places=8)
            self.assertAlmostEqual(record.total_cash(), 0.0, places=6)

    def test_the_same_seed_gives_the_same_run(self):
        self.assertEqual(run(BASE, steps=40), run(BASE, steps=40))
        self.assertNotEqual(run(BASE, steps=40, seed=4)[-1].price, run(BASE, steps=40)[-1].price)

    def test_permuting_agents_and_groups_leaves_the_run_unchanged(self):
        permuted = replace(BASE, groups=tuple(AgentGroup(group.name, group.agents[::-1])
                                              for group in BASE.groups[::-1]))
        for a, b in zip(run(BASE), run(permuted)):
            self.assertEqual(a.price, b.price)
            self.assertEqual(a.reference_price, b.reference_price)
            self.assertEqual(a.optimist_share, b.optimist_share)
            self.assertEqual(a.groups, b.groups)

    def test_extra_random_draws_do_not_shift_other_streams(self):
        base = replace(BASE, debug=True)
        quiet = base.with_group(AgentGroup("gamblers", [Gambler(draws=0)]))
        noisy = base.with_group(AgentGroup("gamblers", [Gambler(draws=7)]))
        for a, b in zip(run(quiet), run(noisy)):
            self.assertEqual(a.price, b.price)

    def test_removing_noise_traders_preserves_news_and_crowd_paths(self):
        baseline = run(BASE, seed=7)
        without_noise = run(BASE.without_group("noise"), seed=7)
        self.assertEqual([r.fundamental_value for r in baseline], [r.fundamental_value for r in without_noise])
        self.assertEqual([r.optimist_share for r in baseline], [r.optimist_share for r in without_noise])
        self.assertNotEqual([r.price for r in baseline], [r.price for r in without_noise])

    def test_fundamentalists_bring_the_price_back_to_a_fixed_value(self):
        group = fundamentalists(40, total_strength=5.0, signal_std=0.0)
        config = MarketConfig(groups=(group,), external_orders=((5, -40.0),), debug=True)
        parameters = replace(PARAMETERS, fundamental_news_std_daily=0.0, fundamental_drift_daily=0.0)
        history = run(config, steps=30, parameters=parameters)
        gaps = [record.price - record.fundamental_value for record in history]
        for gap in gaps[:4]:
            self.assertAlmostEqual(gap, 0.0, places=10)
        self.assertLess(gaps[4], -3.0)
        ratios = [b / a for a, b in zip(gaps[5:12], gaps[6:13])]
        # Each session the fundamentalists close about G = p*lambda*sum a ~ 0.48 of the gap (p ~ 96)
        for ratio in ratios:
            self.assertAlmostEqual(ratio, 0.52, delta=0.03)
        self.assertLess(abs(gaps[-1]), 0.01 * history[-1].fundamental_value)

    def test_without_makers_the_reference_moves_by_lambda_times_the_net_order(self):
        config = MarketConfig(groups=(noise_traders(5),), external_orders=((3, -25.0),), debug=True)
        quiet = replace(PARAMETERS, noise_flow_std=0.0)
        history = run(config, steps=5, parameters=quiet)
        self.assertAlmostEqual(history[2].log_return, -0.025)
        self.assertIsNone(history[2].mid)
        self.assertEqual(history[2].price, history[2].reference_price)
        sqrt = run(replace(config, price_impact=SqrtImpact(0.002)), steps=5, parameters=quiet)
        self.assertAlmostEqual(sqrt[2].log_return, -0.01)

    def test_same_session_hedges_solve_eq_11_10(self):
        config = baseline_config(0.0)
        history = run(config, steps=60)
        for record in history:
            self.assertTrue(record.clearing_residual is not None and abs(record.clearing_residual) < 1e-9)
            self.assertIsInstance(record.clearing_certified, bool)
        lagged = run(replace(config, hedge_timing="previous_close"), steps=60)
        self.assertTrue(all(record.clearing_residual is None for record in lagged))
        self.assertNotEqual(history[-1].price, lagged[-1].price)

    def test_hedge_timing_only_matters_with_dealers(self):
        config = replace(BASE, debug=True).without_group("dealer")
        same = run(config, steps=40)
        late = run(replace(config, hedge_timing="previous_close"), steps=40)
        self.assertEqual([r.price for r in same], [r.price for r in late])
        with self.assertRaisesRegex(ValueError, "hedge timing"):
            replace(BASE, hedge_timing="later")

    def test_dealer_curve_is_minus_n_delta_at_the_clearing_price(self):
        view = dealer_view(days_left=10)
        dealer = Dealer(option_units=-2.0, shares=0.3)
        curve = dealer.hedge_curve(view)
        _, delta, gamma = european_call(103.0, 100.0, 10, 0.02, curve.sigma)
        self.assertAlmostEqual(curve.order(103.0), 2.0 * delta - 0.3)
        self.assertAlmostEqual(curve.gamma(103.0), -2.0 * gamma)
        self.assertAlmostEqual(curve.sigma, leland_volatility(0.2, False, 0.001, 0.05))
        # The slope of the short book's order in log S peaks at |n| phi(0)/(sigma sqrt(tau))
        steps = [math.log(90 + i / 20) for i in range(400)]
        slopes = [(curve.order(math.exp(b)) - curve.order(math.exp(a))) / (b - a) for a, b in zip(steps, steps[1:])]
        self.assertLessEqual(max(slopes), curve.max_log_slope() * (1 + 1e-6))
        self.assertGreater(max(slopes), 0.99 * curve.max_log_slope())
        self.assertEqual(Dealer(option_units=1.0).hedge_curve(view).max_log_slope(), 0.0)
        with self.assertRaisesRegex(ValueError, "one session"):
            Dealer(option_units=1.0).hedge_curve(dealer_view(days_left=0))

    def test_records_keep_the_four_prices_apart(self):
        record = next(record for record in run(BASE, steps=30)[::-1] if record.mid is not None)
        self.assertAlmostEqual(record.mid, (record.best_bid + record.best_ask) / 2)
        self.assertEqual(record.price, record.mid)
        self.assertIsNotNone(record.vwap)
        self.assertIsNotNone(record.last_trade_price)
        self.assertGreater(record.atm_ask, record.atm_bid)
        self.assertAlmostEqual(record.dealer_feedback_gain, -0.001 * record.price * record.dealer_gamma)

    def test_kirman_crowd_starts_from_the_stationary_law(self):
        starts = [run(BASE, steps=1, seed=seed)[0].optimist_share for seed in range(30)]
        self.assertGreater(sum(share < 0.2 or share > 0.8 for share in starts), 20)

    def test_csv_columns_and_empty_cells(self):
        config = MarketConfig(groups=(noise_traders(2),), debug=True)
        history = run(config, steps=BURN_IN + 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.csv"
            self.assertEqual(write_csv(history, path), BURN_IN + 2)
            with path.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(rows[0]["mid"], "")
        self.assertIn("noise_order", rows[0])
        self.assertIn("external_cash", rows[0])
        self.assertIn("clearing_shares", rows[0])
        self.assertEqual([row["in_analysis"] for row in rows[BURN_IN - 1:]], ["0", "1", "1"])

    def test_parameter_files_from_the_previous_model_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            old = Path(directory) / "old.json"
            old.write_text(json.dumps({"parameters": {"noise_order_scale": 0.4}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "previous model"):
                load_parameters(old)
            new = Path(directory) / "new.json"
            new.write_text(json.dumps({"parameters": {
                "fundamental_news_std_daily": 0.0059, "noise_flow_std": 4.0, "crowd_position": 2.0,
                "fundamental_drift_daily": 0.0, "risk_free_rate_annual": 0.01, "initial_volatility_annual": 0.2,
            }}), encoding="utf-8")
            self.assertEqual(load_parameters(new).crowd_position, 2.0)
            output = Path(directory) / "out.csv"
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--parameters", str(new), "--seed", "1", "--long-fraction", "0",
                      "--shock-step", "601", "--sell-quantity", "25", "--output", str(output)])
            self.assertTrue(output.exists())


if __name__ == "__main__":
    unittest.main()
