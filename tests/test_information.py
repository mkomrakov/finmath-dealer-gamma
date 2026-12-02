"""Check what each agent can see: views hold values only, never the market, other agents or the fundamental value"""

import copy
from dataclasses import FrozenInstanceError, dataclass, field, fields, replace
import unittest

from dealer_gamma.agents import (
    Agent, AgentGroup, Chartist, ClearingAccount, CrowdView, Dealer, DealerView, FundamentalView, Fundamentalist,
    HFTView, HighFrequencyTrader, KirmanTrader, MakerView, MarketMaker, NoiseTrader, PublicView, View,
)
from dealer_gamma.exchange import Quote, Touch
from dealer_gamma.market_model import MarketConfig, Parameters, baseline_config, simulate


PARAMETERS = Parameters(fundamental_news_std_daily=0.0059, noise_flow_std=4.0, crowd_position=2.0,
                        fundamental_drift_daily=0.0003, risk_free_rate_annual=0.02, initial_volatility_annual=0.2)
PUBLIC = {"step", "parameters", "price", "log_returns", "volatility", "rate", "trade_cost"}
WHITELIST = {
    View: {"step", "parameters"},
    PublicView: PUBLIC,
    FundamentalView: PUBLIC | {"value_estimate", "long_es", "short_es", "normal_long_es", "normal_short_es"},
    CrowdView: {"step", "parameters", "sentiment"},
    DealerView: PUBLIC | {"strike", "days_left", "renew", "settlement", "quote_volatility", "volatility_floor"},
    MakerView: {"step", "parameters", "reference_price"},
    HFTView: {"step", "parameters", "reference_price", "touch", "flow"},
}
FORBIDDEN = ("fundamental", "gap", "order", "agent", "group", "config", "clearing", "market", "book", "quotes")


def walk(value, seen=None):
    """Yield every object reachable from a view through its fields and containers"""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return
    seen.add(id(value))
    yield value
    if isinstance(value, (tuple, list, set, frozenset)):
        for item in value:
            yield from walk(item, seen)
    elif isinstance(value, dict):
        for item in value.values():
            yield from walk(item, seen)
    elif hasattr(value, "__dataclass_fields__"):
        for item in fields(value):
            yield from walk(getattr(value, item.name), seen)


def recorded(cls):
    """Subclass ``cls`` with a list of the views it receives"""

    @dataclass(slots=True, kw_only=True)
    class Recording(cls):
        seen: list = field(default_factory=list)

        def order(self, view):
            self.seen.append(view)
            return cls.order(self, view)

        def quote(self, view):
            self.seen.append(view)
            return cls.quote(self, view)

        def hedge_curve(self, view):
            self.seen.append(view)
            return cls.hedge_curve(self, view)

    Recording.__name__ = f"Recording{cls.__name__}"
    return Recording


class ViewFieldTests(unittest.TestCase):
    def test_each_view_has_exactly_its_whitelisted_fields(self):
        for cls, allowed in WHITELIST.items():
            self.assertEqual({item.name for item in fields(cls)}, allowed, cls.__name__)

    def test_no_view_field_names_hidden_market_state(self):
        for cls in WHITELIST:
            for item in fields(cls):
                for word in FORBIDDEN:
                    self.assertNotIn(word, item.name, f"{cls.__name__}.{item.name}")

    def test_views_are_frozen(self):
        view = View(step=1)
        with self.assertRaises(FrozenInstanceError):
            view.step = 2


class RunViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        probes = {
            "fundamental": recorded(Fundamentalist)(strength=0.05, key="probe-fund"),
            "chartist": recorded(Chartist)(strength=0.01, key="probe-chart"),
            "noise": recorded(NoiseTrader)(key="probe-noise"),
            "crowd": recorded(KirmanTrader)(key="probe-crowd"),
            "dealer": recorded(Dealer)(option_units=-1.0, key="probe-dealer"),
            "maker": recorded(MarketMaker)(key="probe-maker"),
            "hft": recorded(HighFrequencyTrader)(key="probe-hft"),
        }
        base = replace(baseline_config(), debug=True)
        config = base.with_group(AgentGroup("probes", list(probes.values())))
        cls.history = []
        cls.snapshots = {}
        run = simulate(PARAMETERS, seed=5, config=config, steps=80)
        # simulate copies the agents, fetch the copies through the first record's generator frame
        cls.history.append(next(run))
        agents = run.gi_frame.f_locals["agents"]
        cls.probes = {name: next(agent for agent in agents if agent.key == probe.key)
                      for name, probe in probes.items()}
        for record in run:
            cls.history.append(record)
            if record.step == 20:
                cls.snapshots = {name: (probe.seen[-1], copy.deepcopy(probe.seen[-1]))
                                 for name, probe in cls.probes.items()}

    def test_every_view_holds_only_values(self):
        banned = (Agent, AgentGroup, MarketConfig, ClearingAccount, list, dict, set)
        for name, probe in self.probes.items():
            self.assertGreater(len(probe.seen), 50, name)
            for view in probe.seen[:5] + probe.seen[-5:]:
                self.assertIn(type(view), WHITELIST, name)
                for value in walk(view):
                    self.assertNotIsInstance(value, banned, f"{name}: {type(value).__name__}")

    def test_a_saved_view_does_not_change_after_later_sessions(self):
        for name, (saved, frozen_copy) in self.snapshots.items():
            self.assertEqual(saved, frozen_copy, name)
            self.assertEqual(saved.step, 20, name)

    def test_the_fundamentalist_sees_an_estimate_not_the_value(self):
        views = self.probes["fundamental"].seen
        values = [record.fundamental_value for record in self.history]
        self.assertEqual(len(views), len(values))
        self.assertTrue(all(view.value_estimate != value for view, value in zip(views, values)))
        errors = [view.value_estimate - value for view, value in zip(views, values)]
        self.assertLess(max(map(abs, errors)), 5.0)

    def test_the_crowd_sees_the_previous_close(self):
        views = self.probes["crowd"].seen
        for view, previous in zip(views[1:], self.history):
            self.assertEqual(view.sentiment, previous.optimist_share)
            self.assertEqual(dict(view.parameters), {"crowd_position": 2.0})

    def test_takers_see_the_previous_close_price_and_returns(self):
        views = self.probes["chartist"].seen
        for view, previous in zip(views[1:], self.history):
            self.assertEqual(view.price, previous.price)
            self.assertEqual(view.log_returns[-1], previous.log_return)
        self.assertEqual(views[0].log_returns, ())
        self.assertEqual(views[0].parameters, ())

    def test_the_hft_sees_the_last_session_flow_and_the_market_makers_touch(self):
        views = self.probes["hft"].seen
        # views[0] sets the opening book, views[t] is formed at the close of session t
        for view, record in zip(views[1:], self.history):
            self.assertEqual(view.flow, record.taker_flow)
            self.assertEqual(view.reference_price, record.reference_price)
            self.assertIsInstance(view.touch, Touch)

    def test_makers_see_only_the_reference_price(self):
        views = self.probes["maker"].seen
        for view, record in zip(views[1:], self.history):
            self.assertEqual(view.reference_price, record.reference_price)
        self.assertIsInstance(self.probes["maker"].quote(views[-1]), Quote)


if __name__ == "__main__":
    unittest.main()
