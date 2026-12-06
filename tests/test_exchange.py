"""The makers' book, the clearing account and the clearing solver"""

import math
import unittest

from dealer_gamma.agents import MarketMaker
from dealer_gamma.exchange import Quote, book_residual, execute, solve_clearing, walk_book


IMPACT = 0.001


def book(*levels):
    """Quotes from (ask, ask_size) pairs, bids mirrored around 100"""
    return [Quote(bid=200.0 - ask, bid_size=size, ask=ask, ask_size=size) for ask, size in levels]


class BookTests(unittest.TestCase):
    def assertFills(self, fills, expected):
        self.assertEqual(len(fills), len(expected))
        for fill, value in zip(fills, expected):
            self.assertAlmostEqual(fill, value)

    def test_a_buy_inside_the_depth_fills_in_the_book_and_leaves_the_price(self):
        quotes = book((100.03, 0.1), (100.05, 0.1))
        result = execute(0.15, quotes, 100.0, IMPACT)
        self.assertFills(result.maker_fills, (-0.1, -0.05))
        self.assertAlmostEqual(result.book_volume, 0.15)
        self.assertAlmostEqual(result.residual, 0.0)
        self.assertEqual(result.price, 100.0)

    def test_the_residual_goes_to_clearing_and_moves_the_price(self):
        quotes = book((100.03, 0.1), (100.05, 0.1))
        result = execute(-1.2, quotes, 100.0, IMPACT)
        self.assertEqual(result.maker_fills, (0.1, 0.1))
        self.assertAlmostEqual(result.residual, -1.0)
        self.assertAlmostEqual(result.price, 100.0 * math.exp(-IMPACT))
        self.assertAlmostEqual(book_residual(-1.2, quotes), result.residual)
        self.assertAlmostEqual(-1.2 + math.fsum(result.maker_fills) - result.residual, 0.0)

    def test_the_best_level_fills_first_and_equal_levels_in_quote_order(self):
        quotes = book((100.05, 0.1), (100.03, 0.1), (100.03, 0.1))
        self.assertFills(walk_book(0.15, quotes), (0.0, -0.1, -0.05))
        self.assertFills(walk_book(-0.15, quotes), (0.0, 0.1, 0.05))

    def test_an_empty_side_sends_the_whole_order_to_clearing(self):
        quotes = [Quote(bid=99.97, bid_size=0.1, ask=100.03, ask_size=0.0)]
        result = execute(0.4, quotes, 100.0, IMPACT)
        self.assertEqual(result.maker_fills, (0.0,))
        self.assertAlmostEqual(result.residual, 0.4)


class MakerTests(unittest.TestCase):
    def maker(self, shares):
        return MarketMaker(key="m", half_spread=0.03, skew=2.0, size=0.1, inventory_limit=0.6, shares=shares)

    def test_quotes_s_plus_minus_half_spread_minus_theta_i(self):
        quote = self.maker(0.01).quote(100.0)
        self.assertAlmostEqual(quote.bid, 100.0 - 0.03 - 0.02)
        self.assertAlmostEqual(quote.ask, 100.0 + 0.03 - 0.02)

    def test_the_skew_is_capped_so_the_price_stays_inside_the_quote(self):
        for shares in (-0.6, -0.3, 0.3, 0.6):
            quote = self.maker(shares).quote(100.0)
            self.assertLess(quote.bid, 100.0)
            self.assertGreater(quote.ask, 100.0)

    def test_the_limit_cuts_and_then_withdraws_the_side_that_adds_inventory(self):
        near = self.maker(0.58).quote(100.0)
        self.assertAlmostEqual(near.bid_size, 0.02)
        self.assertEqual(near.ask_size, 0.1)
        full = self.maker(0.6).quote(100.0)
        self.assertEqual((full.bid_size, full.ask_size), (0.0, 0.1))
        short = self.maker(-0.6).quote(100.0)
        self.assertEqual((short.bid_size, short.ask_size), (0.1, 0.0))


class SolverTests(unittest.TestCase):
    def test_an_increasing_excess_has_its_root_found(self):
        result = solve_clearing(lambda x: x - 0.0123, 0.0, 1.0, certified=True)
        self.assertAlmostEqual(result.log_price, 0.0123, places=11)
        self.assertTrue(result.certified)

    def test_the_first_grid_interval_with_a_sign_change_is_kept(self):
        # Roots at 0.0002, 0.0004 and 0.0014: the first two lie inside the first grid interval [0, 0.001], whose
        # end points have the same sign, so the solver keeps the interval [0.001, 0.002]
        def excess(x):
            return (x - 0.0002) * (x - 0.0004) * (x - 0.0014)

        result = solve_clearing(excess, 0.0, 1.0, certified=False, step=0.001)
        self.assertAlmostEqual(result.log_price, 0.0014, places=10)
        self.assertEqual(result.bracket, (0.001, 0.002))

    def test_the_end_point_is_checked_when_the_grid_misses_the_root(self):
        result = solve_clearing(lambda x: x - 0.0025, 0.0, 0.0025, certified=True, step=0.001)
        self.assertAlmostEqual(result.log_price, 0.0025, places=11)
        self.assertEqual(result.bracket[1], 0.0025)
        with self.assertRaises(ArithmeticError):
            solve_clearing(lambda x: x - 0.01, 0.0, 0.005, certified=True)

    def test_a_downward_push_searches_below_the_start(self):
        result = solve_clearing(lambda x: x + 0.004, 0.0, 1.0, certified=True)
        self.assertAlmostEqual(result.log_price, -0.004, places=11)


if __name__ == "__main__":
    unittest.main()
