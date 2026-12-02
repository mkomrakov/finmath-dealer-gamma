"""Check that calibration estimates what each configuration uses and passes the configuration through"""

from dataclasses import replace
import random
import unittest
from unittest import mock

from dealer_gamma import calibrate_model
from dealer_gamma.agents import chartists, noise_traders
from dealer_gamma.calibrate_model import fit, fit_sample, fitted_parameter_names, return_statistics, validate
from dealer_gamma.market_model import LinearImpact, MarketConfig, Parameters, baseline_config, simulate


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
    kwargs["steps"] = 260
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
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_fitted_parameters_follow_the_configuration(self):
        self.assertEqual(fitted_parameter_names(baseline_config()), ("noise_flow_std", "crowd_position"))
        without_crowd = replace(baseline_config(), debug=True).without_group("crowd")
        self.assertEqual(fitted_parameter_names(without_crowd), ("noise_flow_std",))
        silent = MarketConfig(groups=(chartists(3),), debug=True)
        self.assertEqual(fitted_parameter_names(silent), ())
        with self.assertRaisesRegex(ValueError, "no parameters to fit"):
            fit_sample(SAMPLE, 0.013, config=silent)

    def test_custom_configuration_reaches_fit_and_validation_simulations(self):
        config = replace(baseline_config(), price_impact=LinearImpact(0.0012))
        seen = []

        def spy(*args, **kwargs):
            seen.append(kwargs.get("config"))
            kwargs["steps"] = 600
            return simulate(*args, **kwargs)

        with mock.patch.object(calibrate_model, "simulate", spy):
            result = fit("unused.sqlite3", config=config)
            fitted_calls = len(seen)
            parameters = Parameters(**result["parameters"])
            report = validate("unused.sqlite3", parameters, config=config)
        self.assertGreater(fitted_calls, 0)
        self.assertEqual(len(seen) - fitted_calls, 3)
        self.assertTrue(all(passed is config for passed in seen))
        self.assertEqual(result["fitted_parameters"], ["noise_flow_std", "crowd_position"])
        self.assertEqual(result["fixed_parameters"], {})
        self.assertEqual(set(result["best_on_grid_edge"]), {"noise_flow_std", "crowd_position"})
        self.assertEqual(result["parameters"]["fundamental_news_std_daily"], 0.0059)
        self.assertEqual(set(report["diagnostics"]), FACTS)
        self.assertIn("gaussian_95_percent_interval", report["diagnostics"]["kurtosis"])

    def test_a_configuration_without_the_crowd_fits_only_the_noise_flow(self):
        config = replace(baseline_config(), debug=True).without_group("crowd")
        with mock.patch.object(calibrate_model, "simulate", short_simulate):
            result = fit("unused.sqlite3", config=config)
        self.assertEqual(result["fitted_parameters"], ["noise_flow_std"])
        self.assertEqual(result["fixed_parameters"], {"crowd_position": 1.0})

    def test_degenerate_runs_raise_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "constant"):
            return_statistics([0.0] * 30)
        with self.assertRaisesRegex(ValueError, "absolute returns are constant"):
            return_statistics([0.01, -0.01] * 15)
        idle = MarketConfig(groups=(noise_traders(3),), price_impact=LinearImpact(0.0), debug=True)
        with mock.patch.object(calibrate_model, "simulate", short_simulate):
            with self.assertRaisesRegex(ValueError, r"Candidate .*Seed 1: The returns are constant"):
                fit_sample(SAMPLE, 0.013, config=idle)


if __name__ == "__main__":
    unittest.main()
