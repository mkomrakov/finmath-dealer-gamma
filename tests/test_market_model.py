"""Check the clearing and option accounting"""

import math
import unittest

from market_model import (
    INITIAL_SPOT, OPTION_TERM, PRICE_IMPACT, TRADE_COST, Parameters, Portfolio,
    arbitrage_orders, european_call, leland_volatilities, simulate, stock_tail_risk,
)


PARAMETERS = Parameters(0.01, 0.4, 0.85, 0.0, 0.02, 0.2)


class MarketModelTests(unittest.TestCase):
    def test_call_price_and_greeks(self):
        price, delta, gamma = european_call(100, 100, 252, 0.05, 0.2)
        self.assertAlmostEqual(price, 10.4505835722)
        self.assertAlmostEqual(delta, 0.6368306512)
        self.assertAlmostEqual(gamma, 0.0187620173)
        self.assertEqual(european_call(110, 100, 0, 0.05, 0.2), (10, 1.0, 0.0))

    def test_clearing_and_renewal_preserve_stock_and_cash(self):
        days = list(simulate(PARAMETERS, seed=13, long_fraction=1.0, steps=61,
                             shock_step=4, sell_quantity=25.0))
        for day in days:
            stock = math.fsum((day.arbitrage_shares, day.noise_shares, day.dealer_shares,
                               day.liquidity_shares, day.shock_trader_shares))
            cash = math.fsum((day.arbitrage_cash, day.noise_cash, day.dealer_cash,
                              day.liquidity_cash, day.shock_trader_cash))
            self.assertAlmostEqual(stock, 0.0, places=10)
            self.assertAlmostEqual(cash, 0.0, places=8)
            self.assertGreaterEqual(day.option_ask, day.option_bid)

        first, expiry, renewal = days[0], days[29], days[30]
        buyer_volatility, _ = leland_volatilities(PARAMETERS.initial_volatility_annual)
        premium, delta, _ = european_call(INITIAL_SPOT, INITIAL_SPOT, OPTION_TERM,
                                          PARAMETERS.risk_free_rate_annual, buyer_volatility)
        self.assertAlmostEqual(first.dealer_shares, -first.dealer_option_units * delta)
        first_dealer_fee = abs(first.dealer_order) * TRADE_COST * first.spot
        self.assertAlmostEqual(first.dealer_cash,
                               -first.dealer_option_units * premium - first.dealer_order * first.spot - first_dealer_fee)
        self.assertGreaterEqual(first.stock_trading_fees, first_dealer_fee)
        self.assertEqual(expiry.option_days_left, 0)
        self.assertEqual(expiry.option_bid, max(expiry.spot - expiry.option_strike, 0.0))
        self.assertEqual(expiry.option_bid, expiry.option_ask)
        self.assertEqual(renewal.option_strike, expiry.spot)
        buyer_volatility, _ = leland_volatilities(expiry.annualized_volatility)
        new_premium, _, _ = european_call(expiry.spot, renewal.option_strike, OPTION_TERM,
                                          PARAMETERS.risk_free_rate_annual, buyer_volatility)
        expected_change = renewal.dealer_option_units * (expiry.option_bid - new_premium)
        renewal_fee = abs(renewal.dealer_order) * TRADE_COST * renewal.spot
        self.assertAlmostEqual(renewal.dealer_cash - expiry.dealer_cash,
                               expected_change - renewal.dealer_order * renewal.spot - renewal_fee)

    def test_balanced_calls_have_distinct_hedges_and_shock_enters_once(self):
        baseline = list(simulate(PARAMETERS, seed=7, steps=3))
        shocked = list(simulate(PARAMETERS, seed=7, steps=3, shock_step=2, sell_quantity=25.0))
        self.assertEqual(baseline[0], shocked[0])
        self.assertAlmostEqual(shocked[1].log_return - baseline[1].log_return, -25 * PRICE_IMPACT)
        self.assertEqual([row.shock_order for row in shocked], [0, -25, 0])
        self.assertTrue(all(day.dealer_option_units == 0 for day in shocked))
        self.assertNotEqual(baseline[0].dealer_order, 0.0)
        self.assertNotEqual(baseline[0].dealer_gamma_at_signal, 0.0)

    def test_leland_volatility_keeps_both_quotes_valid_at_the_floor(self):
        buyer, writer = leland_volatilities(0.2)
        self.assertLess(buyer, 0.2)
        self.assertGreater(writer, 0.2)
        self.assertAlmostEqual((buyer**2 + writer**2) / 2, 0.2**2)
        self.assertGreater(leland_volatilities(0.0)[0], 0)

    def test_arbitrage_position_responds_to_tail_risk_and_capital(self):
        returns = [-0.08, -0.05, -0.03] + [0.0] * 94 + [0.02, 0.04, 0.06]
        long_risk, short_risk = stock_tail_risk(returns, 0.2)
        self.assertAlmostEqual(long_risk, 0.058)
        self.assertAlmostEqual(short_risk, 0.044)
        agent = Portfolio()
        low_risk_order, = arbitrage_orders([agent], 0.1, 100, 0.01, 0.01)
        high_risk_order, = arbitrage_orders([agent], 0.1, 100, long_risk, short_risk)
        short_order, = arbitrage_orders([agent], -0.1, 100, 0.01, 0.01)
        self.assertGreater(low_risk_order, high_risk_order)
        self.assertGreater(high_risk_order, 0)
        self.assertAlmostEqual(short_order, -1.5)
        depleted_order, = arbitrage_orders([Portfolio(shares=1, cash=-400)], 0.1, 100, long_risk, short_risk)
        self.assertEqual(depleted_order, -1)


if __name__ == "__main__":
    unittest.main()
