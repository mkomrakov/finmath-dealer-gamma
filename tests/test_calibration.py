"""Check that calibration fits both parameters and validation compares the same statistics"""

import random
import unittest
from unittest import mock

from dealer_gamma import calibrate_model
from dealer_gamma.calibrate_model import fit, return_statistics, validate
from dealer_gamma.market_model import Parameters, simulate


SMALL_GRIDS = {"noise_flow_std": (2.0, 4.0), "crowd_position": (1.0, 2.0)}
_RNG = random.Random(4)
SAMPLE = [_RNG.gauss(0.0003, 0.012) for _ in range(300)]
PERIOD = {"start": "2018-01-01", "end": "2018-12-31", "returns": len(SAMPLE)}
FACTS = {"annualized_volatility", "kurtosis", "excess_kurtosis", "return_lag1_correlation",
         "abs_return_lag1_correlation", "abs_return_lag5_correlation", "abs_return_lag20_correlation",
         "leverage_correlation"}


def fake_history(path, period):
    return SAMPLE, PERIOD, 0.013, {"SPY": "0" * 64}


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
            mock.patch.object(calibrate_model, "read_history", fake_history),
            mock.patch.object(calibrate_model, "ANALYSIS_STEPS", 400),
            mock.patch.object(calibrate_model, "simulate", short_simulate),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_fit_and_validation_report_both_parameters_and_all_facts(self):
        result = fit("unused.sqlite3")
        self.assertEqual(result["fitted_parameters"], ["noise_flow_std", "crowd_position"])
        self.assertEqual(set(result["best_on_grid_edge"]), {"noise_flow_std", "crowd_position"})
        self.assertEqual(result["parameters"]["fundamental_news_std_daily"], 0.0059)
        report = validate("unused.sqlite3", Parameters(**result["parameters"]))
        self.assertEqual(set(report["diagnostics"]), FACTS)
        self.assertIn("gaussian_95_percent_interval", report["diagnostics"]["kurtosis"])

    def test_degenerate_returns_raise_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "constant"):
            return_statistics([0.0] * 30)
        with self.assertRaisesRegex(ValueError, "absolute returns are constant"):
            return_statistics([0.01, -0.01] * 15)


if __name__ == "__main__":
    unittest.main()
