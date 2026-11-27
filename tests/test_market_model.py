"""Check the clearing and option accounting"""

import math
import unittest

from market_model import INITIAL_SPOT, OPTION_TERM, PRICE_IMPACT, VOLATILITY_FLOOR, Parameters, european_call, simulate


PARAMETERS = Parameters(0.01, 0.75, 0.0, 0.02, 0.2)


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
            stock = math.fsum((day.fundamental_shares, day.trend_shares, day.dealer_shares,
                               day.liquidity_shares, day.shock_trader_shares))
            cash = math.fsum((day.fundamental_cash, day.trend_cash, day.dealer_cash,
                              day.liquidity_cash, day.shock_trader_cash))
            self.assertAlmostEqual(stock, 0.0, places=10)
            self.assertAlmostEqual(cash, 0.0, places=8)

        first, expiry, renewal = days[0], days[29], days[30]
        premium, delta, _ = european_call(INITIAL_SPOT, INITIAL_SPOT, OPTION_TERM,
                                          PARAMETERS.risk_free_rate_annual, PARAMETERS.initial_volatility_annual)
        self.assertAlmostEqual(first.dealer_shares, -first.dealer_option_units * delta)
        self.assertAlmostEqual(first.dealer_cash, -first.dealer_option_units * premium - first.dealer_order * first.spot)
        self.assertEqual(expiry.option_days_left, 0)
        self.assertEqual(expiry.option_mark, max(expiry.spot - expiry.option_strike, 0.0))
        self.assertEqual(renewal.option_strike, expiry.spot)
        new_premium, _, _ = european_call(expiry.spot, renewal.option_strike, OPTION_TERM,
                                          PARAMETERS.risk_free_rate_annual,
                                          max(expiry.annualized_volatility, VOLATILITY_FLOOR))
        expected_change = renewal.dealer_option_units * (expiry.option_mark - new_premium)
        self.assertAlmostEqual(renewal.dealer_cash - expiry.dealer_cash,
                               expected_change - renewal.dealer_order * renewal.spot)

    def test_neutral_book_cancels_and_shock_enters_once(self):
        baseline = list(simulate(PARAMETERS, seed=7, steps=3))
        shocked = list(simulate(PARAMETERS, seed=7, steps=3, shock_step=2, sell_quantity=25.0))
        self.assertEqual(baseline[0], shocked[0])
        self.assertAlmostEqual(shocked[1].log_return - baseline[1].log_return, -25 * PRICE_IMPACT)
        self.assertEqual([row.shock_order for row in shocked], [0, -25, 0])
        for day in shocked:
            self.assertEqual(day.dealer_order, 0.0)
            self.assertEqual(day.dealer_gamma_at_signal, 0.0)


if __name__ == "__main__":
    unittest.main()
