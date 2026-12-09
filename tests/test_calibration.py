"""Check that calibration fits both parameters and validation compares the same statistics"""

import random
import unittest
from unittest import mock

from dealer_gamma import calibrate_model
from dealer_gamma.calibrate_model import fit_sample, return_statistics, validation_diagnostics
from dealer_gamma.market_model import simulate


SMALL_GRIDS = {"noise_flow_std": (2.0, 4.0), "crowd_position": (1.0, 2.0)}
_RNG = random.Random(4)
SAMPLE = [_RNG.gauss(0.0003, 0.012) for _ in range(300)]
FACTS = {"annualized_volatility", "kurtosis", "excess_kurtosis", "return_lag1_correlation",
         "abs_return_lag1_correlation", "abs_return_lag5_correlation", "abs_return_lag20_correlation",
         "leverage_correlation"}


def short_simulate(*args, **kwargs):
    kwargs["steps"] = 600
    return simulate(*args, **kwargs)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        patches = [
            mock.patch.object(calibrate_model, "SEARCH_GRIDS", SMALL_GRIDS),
            mock.patch.object(calibrate_model, "FIT_SEEDS", (1,)),
            mock.patch.object(calibrate_model, "VALIDATION_SEEDS", (2, 3, 4)),
            mock.patch.object(calibrate_model, "GAUSSIAN_SEEDS", (5, 6, 7)),
            mock.patch.object(calibrate_model, "ANALYSIS_STEPS", 400),
            mock.patch.object(calibrate_model, "simulate", short_simulate),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_fit_and_validation_cover_both_parameters_and_all_facts(self):
        fitted, target, trials, coarse = fit_sample(SAMPLE, 0.013)
        self.assertEqual(set(target), FACTS)
        self.assertEqual(len(coarse), 2)
        self.assertIn((fitted.noise_flow_std, fitted.crowd_position), trials)
        self.assertEqual(fitted.fundamental_news_std_daily, 0.0059)
        self.assertEqual(fitted.initial_gap, 0.1)
        diagnostics = validation_diagnostics(SAMPLE, fitted)
        self.assertEqual(set(diagnostics), FACTS)
        self.assertIn("gaussian_95_percent_interval", diagnostics["kurtosis"])

    def test_degenerate_returns_raise_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "constant"):
            return_statistics([0.0] * 30)
        with self.assertRaisesRegex(ValueError, "absolute returns are constant"):
            return_statistics([0.01, -0.01] * 15)


if __name__ == "__main__":
    unittest.main()
