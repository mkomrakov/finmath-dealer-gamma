"""Check quote construction, execution, and the clearing solver."""

import math
import unittest

import numpy as np

from dealer_gamma.agents import MARKET_MAKER_COUNT, SIZES, maker_quotes
from dealer_gamma.exchange import Book, Execution, book_levels, solve_clearing, walk


IMPACT = 0.001
START = math.log(100.0)


def book(*levels: tuple[float, float]) -> Book:
    """Build one quote per maker, with bids mirrored around 100."""
    asks, sizes = np.asarray(levels, dtype=float).reshape(-1, 2).T
    return book_levels(((200.0 - asks[:, None], sizes[:, None]), (asks[:, None], sizes[:, None])), START, IMPACT)


def vwap(fill: Execution) -> float:
    """Return the average fill price of an order that met the book."""
    assert fill.vwap is not None, "an order that meets the book has an average price"
    return fill.vwap


class BookTests(unittest.TestCase):
    def test_equal_levels_are_merged_and_fill_in_maker_order(self):
        ladder = book((100.05, 0.1), (100.03, 0.1), (100.03, 0.1))
        np.testing.assert_allclose(ladder.asks.depth, [0.0, 0.2, 0.3])
        np.testing.assert_allclose(ladder.asks.log_prices, [START, math.log(100.03), math.log(100.05)])
        for quantity in (-0.15, 0.15):
            fill = walk(quantity, ladder)
            sign = math.copysign(1, quantity)
            np.testing.assert_allclose(fill.maker_fills, [0.0, -0.1 * sign, -0.05 * sign])
            self.assertAlmostEqual(fill.residual, 0.0)
            self.assertAlmostEqual(fill.log_price, ladder.log_price(quantity))

    def test_nonpositive_prices_and_empty_quotes_do_not_set_the_price(self):
        ladder = book((101.0, 0.1), (102.0, 0.0), (0.0, 0.2), (-10.0, 1.0))
        self.assertAlmostEqual(ladder.log_price(0.1), math.log(101.0))
        self.assertEqual(len(ladder.asks.depth), 2)
        self.assertAlmostEqual(vwap(walk(0.1, ladder)), 101.0)

    def test_vwap_excludes_the_clearing_account_residual(self):
        ladder = book((100.03, 0.1), (100.05, 0.2))
        for order in (-1.3, 1.3):
            fill = walk(order, ladder)
            sign = math.copysign(1, order)
            self.assertAlmostEqual(fill.residual, sign)
            self.assertEqual(fill.residual, order + math.fsum(fill.maker_fills))
            self.assertAlmostEqual(fill.book_volume, 0.3)
            self.assertAlmostEqual(vwap(fill), 100 + sign * (0.03 + 2 * 0.05) / 3)
            self.assertAlmostEqual(fill.log_price, math.log(100 + sign * 0.05) + IMPACT * sign)
            self.assertLess(abs(fill.log_price - ladder.log_price(order)), 1e-9)
        self.assertIsNone(walk(0, ladder).vwap)

    def test_a_fully_empty_book_prices_both_directions_from_the_previous_close(self):
        ladder = book()
        for order in (-0.5, 0.0, 0.5):
            fill = walk(order, ladder)
            self.assertIsNone(fill.vwap)
            self.assertEqual(fill.book_volume, 0.0)
            self.assertEqual(fill.residual, order)
            self.assertAlmostEqual(fill.log_price, START + IMPACT * order)
            self.assertEqual(fill.log_price, ladder.log_price(order))

    def test_a_side_can_be_empty_while_the_other_executes(self):
        quotes = ((np.array([[99.0]]), np.array([[0.1]])), (np.array([[101.0]]), np.array([[0.0]])))
        ladder = book_levels(quotes, START, IMPACT)
        self.assertAlmostEqual(ladder.log_price(0.4), START + IMPACT * 0.4)
        self.assertIsNone(walk(0.4, ladder).vwap)
        self.assertAlmostEqual(vwap(walk(-0.1, ladder)), 99.0)

    def test_the_first_segment_starts_at_zero_and_the_curve_is_monotone(self):
        ladder = book((100.03, 0.1), (100.05, 0.1))
        self.assertEqual(ladder.log_price(0.0), START)
        self.assertAlmostEqual(ladder.log_price(0.05), (START + math.log(100.03)) / 2)
        marks = [ladder.log_price(order) for order in np.linspace(-1, 1, 201)]
        self.assertTrue(all(b >= a for a, b in zip(marks, marks[1:])))
        for boundary in (-0.2, -0.1, 0.0, 0.1, 0.2):
            self.assertLess(abs(ladder.log_price(boundary - 1e-8) - ladder.log_price(boundary + 1e-8)), 1e-9)

    def test_the_first_session_uses_all_makers_depth_at_the_inside_price(self):
        ladder = book_levels(maker_quotes(100.0, np.zeros(MARKET_MAKER_COUNT)), START, IMPACT)
        first_slope = (ladder.asks.log_prices[1] - START) / ladder.asks.depth[1]
        self.assertAlmostEqual(first_slope, 0.000825, places=6)
        np.testing.assert_allclose(ladder.asks.depth[1:], np.cumsum(SIZES) * MARKET_MAKER_COUNT)

    def test_the_slope_bound_includes_a_steep_first_segment(self):
        ladder = book((101.0, 0.01), (101.01, 1.0))
        expected = max(math.log(101 / 100), math.log(100 / 99)) / 0.01
        self.assertAlmostEqual(ladder.max_slope, expected)


class MakerTests(unittest.TestCase):
    def test_quotes_use_the_inventory_skew_and_four_levels(self):
        (bids, bid_sizes), (asks, ask_sizes) = maker_quotes(100.0, np.array([0.01, 0.6, -0.6]))
        np.testing.assert_allclose(bids[0], [99.95, 99.94, 99.93, 99.92])
        np.testing.assert_allclose(asks[0], [100.01, 100.02, 100.03, 100.04])
        np.testing.assert_allclose(bid_sizes[0], 0.1 * np.array([500, 800, 1200, 3000]) / 5500)
        np.testing.assert_allclose(ask_sizes[0], SIZES)
        self.assertTrue(np.all(bids < 100))
        self.assertTrue(np.all(asks > 100))

    def test_inventory_limit_clips_best_levels_first(self):
        (_, bid_sizes), (_, ask_sizes) = maker_quotes(100.0, np.array([0.58, 0.6, -0.6]))
        np.testing.assert_allclose(bid_sizes[0], [SIZES[0], 0.02 - SIZES[0], 0.0, 0.0])
        np.testing.assert_allclose(bid_sizes.sum(axis=1), [0.02, 0.0, 0.1])
        np.testing.assert_allclose(ask_sizes.sum(axis=1), [0.1, 0.1, 0.0])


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
