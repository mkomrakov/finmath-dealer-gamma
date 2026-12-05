"""Check trade-by-trade execution: cross, book walk, clearing residual, ties and empty sides"""

import math
import unittest

from dealer_gamma.exchange import EMPTY_TOUCH, Quote, best_touch, book_residual, execute, solve_clearing, uncross_book
from dealer_gamma.market_model import LinearImpact


IMPACT = LinearImpact(0.001)


class ClosingBookTests(unittest.TestCase):
    def test_crosses_best_quotes_pro_rata_and_keeps_remaining_depth(self):
        quotes = [Quote(103.0, 3.0, 104.0, 1.0), Quote(103.0, 1.0, 105.0, 1.0),
                  Quote(102.0, 2.0, 104.0, 1.0), Quote(99.0, 1.0, 101.0, 2.0)]
        close = uncross_book(quotes)
        self.assertEqual(close.volume, 2.0)
        self.assertEqual(close.last_price, 102.0)
        self.assertEqual([(fill.account, fill.quantity) for fill in close.fills],
                         [(0, 1.5), (1, 0.5), (3, -2.0)])
        self.assertTrue(all(fill.is_maker and fill.price == 102.0 for fill in close.fills))
        self.assertEqual([quote.bid_size for quote in close.quotes], [1.5, 0.5, 2.0, 1.0])
        self.assertEqual([quote.ask_size for quote in close.quotes], [1.0, 1.0, 1.0, 0.0])
        self.assertEqual((close.touch.bid, close.touch.ask), (103.0, 104.0))

    def test_stops_at_a_locked_price_after_trading_across_levels(self):
        quotes = [Quote(105.0, 2.0, 106.0, 0.0), Quote(104.0, 2.0, 106.0, 0.0),
                  Quote(98.0, 0.0, 101.0, 1.0), Quote(98.0, 0.0, 104.0, 2.0)]
        close = uncross_book(quotes)
        self.assertEqual(close.volume, 2.0)
        self.assertEqual(close.last_price, 104.5)
        self.assertEqual((close.touch.bid, close.touch.ask), (104.0, 104.0))
        self.assertEqual((close.touch.bid_size, close.touch.ask_size), (2.0, 1.0))
        self.assertEqual(uncross_book(close.quotes).fills, ())


def run(orders, quotes=(), cross=100.0, reference=100.0):
    return execute(list(orders), list(quotes), cross_price=cross, reference_price=reference, impact=IMPACT)


def taker_totals(execution, count):
    totals = [0.0] * count
    for fill in execution.fills:
        if not fill.is_maker:
            totals[fill.account] += fill.quantity
    return totals


def balance(execution):
    """Shares and cash of all takers, makers and the clearing account together"""
    shares = math.fsum(fill.quantity for fill in execution.fills) + execution.clearing_quantity
    cash = (math.fsum(-fill.quantity * fill.price for fill in execution.fills)
            - execution.clearing_quantity * execution.clearing_price)
    return shares, cash


class ExecutionTests(unittest.TestCase):
    def test_opposite_orders_cross_at_the_cross_price_and_only_the_net_walks_on(self):
        quotes = [Quote(99.9, 1.0, 100.1, 1.0)]
        execution = run([10.0, -7.0], quotes, cross=100.0, reference=100.0)
        self.assertEqual(execution.crossed_volume, 7.0)
        self.assertEqual(execution.book_volume, 1.0)
        self.assertAlmostEqual(execution.clearing_volume, 2.0)
        self.assertEqual(taker_totals(execution, 2), [10.0, -7.0])
        crossed = [fill for fill in execution.fills if fill.venue == "cross"]
        self.assertEqual({(fill.account, fill.quantity, fill.price) for fill in crossed},
                         {(0, 7.0, 100.0), (1, -7.0, 100.0)})
        self.assertAlmostEqual(execution.reference_price, 100 * math.exp(0.001 * 2.0))
        self.assertEqual(execution.last_price, execution.reference_price)
        self.assertAlmostEqual(balance(execution)[0], 0.0)
        self.assertAlmostEqual(balance(execution)[1], 0.0)

    def test_balanced_orders_cross_entirely_and_vwap_uses_gross_volume(self):
        execution = run([10.0, -4.0, -6.0], [Quote(99.0, 5.0, 101.0, 5.0)], cross=100.5)
        self.assertEqual((execution.crossed_volume, execution.book_volume, execution.clearing_volume), (10.0, 0.0, 0.0))
        self.assertEqual(execution.vwap, 100.5)
        self.assertEqual(execution.last_price, 100.5)
        self.assertEqual(execution.reference_price, 100.0)
        self.assertEqual(taker_totals(execution, 3), [10.0, -4.0, -6.0])

    def test_book_levels_fill_best_first_with_pro_rata_ties(self):
        quotes = [Quote(99.0, 1.0, 100.2, 1.0), Quote(99.0, 1.0, 100.1, 1.0), Quote(99.0, 1.0, 100.1, 3.0)]
        execution = run([2.0, 6.0], quotes)
        maker = {}
        for fill in execution.fills:
            if fill.is_maker:
                maker[fill.account] = maker.get(fill.account, 0.0) + fill.quantity
        self.assertEqual(maker, {1: -1.0, 2: -3.0, 0: -1.0})
        self.assertAlmostEqual(execution.clearing_volume, 3.0)
        buyer_level = [fill.quantity for fill in execution.fills
                       if not fill.is_maker and fill.price == 100.1]
        self.assertEqual(buyer_level, [1.0, 3.0])  # four shares split 2:6 between the takers
        self.assertAlmostEqual(execution.vwap, (4 * 100.1 + 100.2 + 3 * execution.reference_price) / 8)

    def test_empty_side_sends_the_whole_net_order_to_clearing(self):
        quotes = [Quote(99.0, 2.0, 101.0, 0.0)]
        execution = run([3.0], quotes)
        self.assertEqual(execution.book_volume, 0.0)
        self.assertEqual(execution.clearing_quantity, -3.0)
        sells = run([-3.0], quotes)
        self.assertEqual(sells.book_volume, 2.0)
        self.assertEqual(sells.clearing_quantity, 1.0)
        self.assertAlmostEqual(sells.reference_price, 100 * math.exp(-0.001))

    def test_no_orders_trade_nothing(self):
        execution = run([0.0, 0.0])
        self.assertEqual(execution.fills, ())
        self.assertIsNone(execution.vwap)
        self.assertIsNone(execution.last_price)
        self.assertEqual(execution.reference_price, 100.0)

    def test_touch_pools_equal_prices_and_marks_empty_sides(self):
        touch = best_touch([Quote(99.0, 1.0, 101.0, 2.0), Quote(99.0, 0.5, 101.5, 1.0), Quote(98.0, 3.0, 101.0, 0.0)])
        self.assertEqual((touch.bid, touch.bid_size, touch.ask, touch.ask_size), (99.0, 1.5, 101.0, 2.0))
        self.assertEqual(touch.mid, 100.0)
        self.assertIsNone(best_touch([Quote(99.0, 1.0, 101.0, 0.0)]).mid)
        self.assertIsNone(EMPTY_TOUCH.mid)


class ClearingSolverTests(unittest.TestCase):
    def test_book_residual_is_the_net_beyond_the_depth(self):
        quotes = [Quote(99.0, 2.0, 101.0, 3.0), Quote(98.0, 1.0, 102.0, 0.0)]
        self.assertEqual(book_residual(2.0, quotes), 0.0)
        self.assertEqual(book_residual(5.0, quotes), 2.0)
        self.assertEqual(book_residual(-4.0, quotes), -1.0)

    def test_an_increasing_excess_has_one_root_and_it_is_found(self):
        solution = solve_clearing(lambda x: x - 0.3 + 0.1 * math.tanh(x), 0.0, certified=True)
        self.assertAlmostEqual(solution.log_price - 0.3 + 0.1 * math.tanh(solution.log_price), 0.0, places=11)
        self.assertLess(abs(solution.residual), 1e-11)
        self.assertLessEqual(solution.bracket[0], solution.log_price)
        self.assertLessEqual(solution.log_price, solution.bracket[1])
        self.assertTrue(solution.certified)

    def test_with_several_roots_the_price_stops_at_the_first_on_its_way(self):
        # Roots at -0.05, 0.02 and 0.06, from 0.0 the excess is positive, so the price falls to -0.05
        def excess(x):
            return (x + 0.05) * (x - 0.02) * (x - 0.06) + 0.0 * x
        self.assertGreater(excess(0.0), 0)
        self.assertAlmostEqual(solve_clearing(excess, 0.0, certified=False).log_price, -0.05, places=10)
        # From 0.04 the excess is negative, so the price rises to 0.06 and passes no other root
        self.assertAlmostEqual(solve_clearing(excess, 0.04, certified=False).log_price, 0.06, places=10)

    def test_a_vanished_branch_makes_the_price_jump(self):
        # The excess dips but stays positive near the start: the first root lies far below
        def excess(x):
            return x + 0.5 - 0.4 * math.exp(-(x / 0.05)**2)
        solution = solve_clearing(excess, 0.0, certified=False)
        self.assertLess(solution.log_price, -0.4)
        self.assertLess(abs(excess(solution.log_price)), 1e-11)

    def test_no_root_within_the_width_is_an_error(self):
        with self.assertRaisesRegex(ArithmeticError, "No clearing price"):
            solve_clearing(lambda x: 1.0, 0.0, certified=True)


if __name__ == "__main__":
    unittest.main()
