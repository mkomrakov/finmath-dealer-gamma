"""Stylized facts and the exact stationary law of the crowd"""

import math
import random
import unittest

from dealer_gamma.facts import discrete_ks_statistic, kirman_stationary, stylized_facts


class FactTests(unittest.TestCase):
    def test_gaussian_returns_show_none_of_the_facts(self):
        rng = random.Random(2)
        facts = stylized_facts([rng.gauss(0, 0.01) for _ in range(20_000)])
        self.assertAlmostEqual(facts["kurtosis"], 3.0, delta=0.1)
        self.assertAlmostEqual(facts["kurtosis"] - 3, facts["excess_kurtosis"])
        for name in ("return_lag1_correlation", "abs_return_lag1_correlation", "abs_return_lag5_correlation",
                     "abs_return_lag20_correlation", "leverage_correlation"):
            self.assertAlmostEqual(facts[name], 0.0, delta=0.03, msg=name)

    def test_exact_stationary_law_of_the_crowd(self):
        law = kirman_stationary(100, 0.0005, 0.8)
        self.assertAlmostEqual(math.fsum(law), 1.0)
        self.assertAlmostEqual(law[0], law[100])
        self.assertAlmostEqual(law[0], 0.365, places=3)
        # The continuum limit: the mass beyond 0.2 and 0.8 is close to Beta's 92%
        self.assertAlmostEqual(math.fsum(law[:21]) + math.fsum(law[80:]), 0.92, delta=0.01)
        # Without herding the law is Binomial(N, 1/2)
        binomial = kirman_stationary(10, 0.3, 0.0)
        self.assertAlmostEqual(binomial[3], math.comb(10, 3) / 2**10)
        self.assertEqual(discrete_ks_statistic([0, 0, 2, 2], [0.5, 0.0, 0.5]), 0.0)
        self.assertAlmostEqual(discrete_ks_statistic([0, 0, 0, 2], [0.5, 0.0, 0.5]), 0.25)


if __name__ == "__main__":
    unittest.main()
