"""Check that calibration estimates what each configuration uses and passes the configuration through"""

from dataclasses import replace
import random
import unittest
from unittest import mock

from dealer_gamma import calibrate_model
from dealer_gamma.agents import noise_traders
from dealer_gamma.calibrate_model import fit, fit_sample, fitted_parameter_names, return_statistics, validate
from dealer_gamma.market_model import (
    ConstantActivity, LinearImpact, MarketConfig, Parameters, baseline_config, simulate,
)


SMALL_GRIDS = {"noise_order_scale": (0.3, 0.5), "noise_activity_persistence": (0.5, 0.9)}
_RNG = random.Random(4)
SAMPLE = [_RNG.gauss(0.0003, 0.012) for _ in range(300)]
PERIOD = {"start": "2018-01-01", "end": "2018-12-31", "returns": len(SAMPLE)}


def fake_history(path, period):
    return SAMPLE, PERIOD, 0.013, {"SPY": "0" * 64}


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        patches = [
            mock.patch.object(calibrate_model, "SEARCH_GRIDS", SMALL_GRIDS),
            mock.patch.object(calibrate_model, "FIT_SEEDS", (1,)),
            mock.patch.object(calibrate_model, "VALIDATION_SEEDS", (2, 3, 4)),
            mock.patch.object(calibrate_model, "read_history", fake_history),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_fitted_parameters_follow_the_configuration(self):
        self.assertEqual(fitted_parameter_names(baseline_config()),
                         ("noise_order_scale", "noise_activity_persistence"))
        constant = replace(baseline_config(), noise_activity=ConstantActivity())
        self.assertEqual(fitted_parameter_names(constant), ("noise_order_scale",))
        silent = baseline_config().without_group("noise")
        self.assertEqual(fitted_parameter_names(silent), ())
        with self.assertRaisesRegex(ValueError, "no parameters to fit"):
            fit_sample(SAMPLE, 0.013, config=silent)

    def test_custom_configuration_reaches_fit_and_validation_simulations(self):
        config = replace(baseline_config(), price_impact=LinearImpact(0.0012))
        seen = []

        def spy(*args, **kwargs):
            seen.append(kwargs.get("config"))
            return simulate(*args, **kwargs)

        with mock.patch.object(calibrate_model, "simulate", spy):
            result = fit("unused.sqlite3", config=config)
            fitted_calls = len(seen)
            parameters = Parameters(**result["parameters"])
            report = validate("unused.sqlite3", parameters, config=config)
        self.assertGreater(fitted_calls, 0)
        self.assertEqual(len(seen) - fitted_calls, 3)
        self.assertTrue(all(passed is config for passed in seen))
        self.assertEqual(result["fitted_parameters"], ["noise_order_scale", "noise_activity_persistence"])
        self.assertEqual(result["fixed_parameters"], {})
        self.assertEqual(set(report["diagnostics"]), {"annualized_volatility", "abs_return_lag1_correlation",
                                                       "excess_kurtosis"})

    def test_constant_activity_fits_only_the_noise_scale(self):
        config = replace(baseline_config(), noise_activity=ConstantActivity())
        result = fit("unused.sqlite3", config=config)
        self.assertEqual(result["fitted_parameters"], ["noise_order_scale"])
        self.assertEqual(result["fixed_parameters"], {"noise_activity_persistence": 0.0})
        _, _, trials, coarse = fit_sample(SAMPLE, 0.013, config=config)
        self.assertTrue(all(len(candidate) == 1 for candidate in trials))
        self.assertEqual(len(coarse), 1)

    def test_degenerate_runs_raise_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "constant"):
            return_statistics([0.0] * 10)
        with self.assertRaisesRegex(ValueError, "lag-1 correlation is undefined"):
            return_statistics([0.01, -0.01] * 5)
        idle = MarketConfig(groups=(noise_traders(3, common_weight=0.0, own_weight=0.0),))
        with self.assertRaisesRegex(ValueError, r"Candidate .*Seed 1: The returns are constant"):
            fit_sample(SAMPLE, 0.013, config=idle)


if __name__ == "__main__":
    unittest.main()
