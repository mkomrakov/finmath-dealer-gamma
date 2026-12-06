"""Stylized facts of returns and the Kirman exponent"""

import math
import random
import unittest

from dealer_gamma.facts import kirman_alpha, stylized_facts


class FactTests(unittest.TestCase):
    def test_gaussian_returns_show_none_of_the_facts(self):
        rng = random.Random(2)
        facts = stylized_facts([rng.gauss(0, 0.01) for _ in range(20_000)])
        self.assertAlmostEqual(facts["kurtosis"], 3.0, delta=0.1)
        self.assertAlmostEqual(facts["kurtosis"] - 3, facts["excess_kurtosis"])
        for name in ("return_lag1_correlation", "abs_return_lag1_correlation", "abs_return_lag5_correlation",
                     "abs_return_lag20_correlation", "leverage_correlation"):
            self.assertAlmostEqual(facts[name], 0.0, delta=0.03, msg=name)

    def test_kirman_alpha_is_n_eps_over_h(self):
        self.assertAlmostEqual(kirman_alpha(100, 0.0005, 0.8), 0.0625)
        self.assertTrue(math.isinf(kirman_alpha(100, 0.0005, 0.0)))


if __name__ == "__main__":
    unittest.main()
