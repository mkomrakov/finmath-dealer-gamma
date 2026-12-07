"""Verify the trading dates accepted by the SPY importer."""

from collections import Counter
from datetime import date
from pathlib import Path
import unittest

from dealer_gamma import PROJECT_ROOT
from dealer_gamma.build_database import build_database, spy_session_dates, spy_metrics


class SPYCalendarTests(unittest.TestCase):
    def test_session_counts_and_exchange_closures(self):
        calendar = spy_session_dates()
        self.assertEqual(Counter(day.year for day in calendar),
                         {2018: 251, 2019: 252, 2020: 253, 2021: 252, 2022: 251, 2023: 250, 2024: 252})
        self.assertNotIn(date(2018, 12, 5), calendar)
        self.assertIn(date(2024, 12, 24), calendar)
        self.assertNotIn(date(2024, 12, 25), calendar)

    def test_a_holiday_cannot_replace_a_trading_date(self):
        calendar = spy_session_dates()
        calendar.remove(date(2024, 12, 24))
        calendar.add(date(2024, 12, 25))
        prices = [(day, 100.0) for day in sorted(calendar)]
        with self.assertRaisesRegex(ValueError, r"Missing: 2024-12-24\. Unexpected: 2024-12-25\."):
            spy_metrics(prices)


class SnapshotGuardTests(unittest.TestCase):
    def test_daily_prices_never_go_to_the_tracked_snapshot(self):
        with self.assertRaisesRegex(ValueError, "data/local/"):
            build_database(Path("unused.csv"), "unused", PROJECT_ROOT / "data" / "calibration.sqlite3",
                           summary_only=False)
