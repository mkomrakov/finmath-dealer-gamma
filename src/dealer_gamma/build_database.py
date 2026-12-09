"""Build the SQLite database for the dealer gamma project"""

from collections import deque
from collections.abc import Sequence
from contextlib import closing
import csv
from datetime import date, timedelta
from hashlib import sha256
import io
import math
from pathlib import Path
import sqlite3
from statistics import correlation, stdev
from tempfile import TemporaryDirectory
from typing import Literal, overload

from . import PROJECT_ROOT
from .db import build as queries


ROOT = PROJECT_ROOT
SPY_URL = "https://finance.yahoo.com/quote/SPY/history/"
FRED_URL = "https://fred.stlouisfed.org/series/DGS3MO"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO&cosd=2018-01-01&coed=2024-12-31"
PERIODS = (
    ("calibration", "2018-01-01", "2022-12-31"),
    ("validation", "2023-01-01", "2024-12-31"),
)
# NYSE Arca full weekday closures during the study period, including December 5, 2018.
SPY_FULL_CLOSURES = frozenset(map(date.fromisoformat, """
2018-01-01 2018-01-15 2018-02-19 2018-03-30 2018-05-28 2018-07-04 2018-09-03 2018-11-22 2018-12-05 2018-12-25
2019-01-01 2019-01-21 2019-02-18 2019-04-19 2019-05-27 2019-07-04 2019-09-02 2019-11-28 2019-12-25
2020-01-01 2020-01-20 2020-02-17 2020-04-10 2020-05-25 2020-07-03 2020-09-07 2020-11-26 2020-12-25
2021-01-01 2021-01-18 2021-02-15 2021-04-02 2021-05-31 2021-07-05 2021-09-06 2021-11-25 2021-12-24
2022-01-17 2022-02-21 2022-04-15 2022-05-30 2022-06-20 2022-07-04 2022-09-05 2022-11-24 2022-12-26
2023-01-02 2023-01-16 2023-02-20 2023-04-07 2023-05-29 2023-06-19 2023-07-04 2023-09-04 2023-11-23 2023-12-25
2024-01-01 2024-01-15 2024-02-19 2024-03-29 2024-05-27 2024-06-19 2024-07-04 2024-09-02 2024-11-28 2024-12-25
""".split()))
TRADING_DAYS_PER_YEAR = 252
VOLATILITY_WINDOW = 20


@overload
def read_series(path: Path, date_column: str, value_column: str, *,
                allow_missing: Literal[False] = False) -> tuple[Sequence[tuple[date, float]], str]: ...


@overload
def read_series(path: Path, date_column: str, value_column: str, *,
                allow_missing: bool) -> tuple[Sequence[tuple[date, float | None]], str]: ...


def read_series(path: Path, date_column: str, value_column: str, *,
                allow_missing: bool = False) -> tuple[Sequence[tuple[date, float | None]], str]:
    """Return the dated values in the study period, sorted by date, and the file's SHA-256

    Only with ``allow_missing`` can a value be ``None``.
    """
    raw_csv = path.read_bytes()
    rows = csv.DictReader(io.StringIO(raw_csv.decode("utf-8-sig"), newline=""))
    if not {date_column, value_column}.issubset(rows.fieldnames or ()):
        raise ValueError(f"{path}: expected columns {date_column} and {value_column}.")

    observations: dict[date, float | None] = {}
    for row in rows:
        try:
            day = date.fromisoformat(row[date_column])
            if row[date_column] != day.isoformat():
                raise ValueError("Use YYYY-MM-DD dates.")
            if not PERIODS[0][1] <= day.isoformat() <= PERIODS[-1][2]:
                continue
            if day in observations:
                raise ValueError(f"Duplicate date {day}.")
            if day.weekday() >= 5:
                raise ValueError(f"Weekend observation on {day}.")

            value = row[value_column].strip()
            if allow_missing and value in {"", "."}:
                observations[day] = None
                continue
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("Use finite numbers.")
            if not allow_missing and number <= 0:
                raise ValueError("Use positive adjusted closing prices.")
            observations[day] = number
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"{path}, line {rows.line_num}: {exc}") from exc

    if not observations:
        raise ValueError(f"{path}: no observations in the study period.")
    return sorted(observations.items()), sha256(raw_csv).hexdigest()


def spy_session_dates():
    """Return all SPY trading dates in the study period, including early closes"""
    start = date.fromisoformat(PERIODS[0][1])
    end = date.fromisoformat(PERIODS[-1][2])
    dates = (start + timedelta(days=offset) for offset in range((end - start).days + 1))
    return {day for day in dates if day.weekday() < 5 and day not in SPY_FULL_CLOSURES}


def validate_spy_sessions(observations):
    observed = {day for day, _ in observations}
    expected = spy_session_dates()
    if observed != expected:
        missing = ", ".join(map(str, sorted(expected - observed))) or "none"
        unexpected = ", ".join(map(str, sorted(observed - expected))) or "none"
        raise ValueError(f"SPY trading dates do not match the NYSE Arca calendar. Missing: {missing}. Unexpected: {unexpected}.")


def spy_metrics(observations):
    validate_spy_sessions(observations)
    annualization_factor = math.sqrt(TRADING_DAYS_PER_YEAR)
    daily = []
    window = deque(maxlen=VOLATILITY_WINDOW)
    previous = None
    for day, price in observations:
        log_return = None
        volatility = None
        if previous is not None:
            log_return = math.log(price) - math.log(previous)
            window.append(log_return)
            if len(window) == VOLATILITY_WINDOW:
                volatility = stdev(window) * annualization_factor
        daily.append((day.isoformat(), price, log_return, volatility))
        previous = price

    summaries = []
    for period, start, end in PERIODS:
        days = [row for row in daily if start <= row[0] <= end]
        returns = [row[2] for row in days if row[2] is not None]
        absolute_returns = [abs(value) for value in returns]
        summaries.append((
            period,
            len(days),
            len(returns),
            stdev(returns) * annualization_factor,
            correlation(absolute_returns[:-1], absolute_returns[1:]),
        ))
    return daily, summaries


def build_database(spy_csv, spy_input_url, output, *, summary_only):
    """Build the database at ``output``; ``summary_only`` stores period statistics without daily SPY prices

    The tracked snapshot ``data/calibration.sqlite3`` may hold only the summary, daily prices stay in ``data/local/``
    """
    output = Path(output)
    if not summary_only and output.resolve() == ROOT / "data" / "calibration.sqlite3":
        raise ValueError("Write the daily SPY database to data/local/, the tracked snapshot holds only the summary.")
    prices, spy_hash = read_series(spy_csv, "Date", "Adj Close")
    yields, fred_hash = read_series(
        ROOT / "data" / "treasury_3m.csv", "observation_date", "DGS3MO", allow_missing=True
    )
    daily, summaries = spy_metrics(prices)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        temp_database = Path(temp_dir) / "calibration.sqlite3"
        with closing(sqlite3.connect(temp_database)) as db:
            db.execute("PRAGMA foreign_keys = ON")
            db.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
            with db:
                for period, start, end in PERIODS:
                    queries.insert_study_period(db, period=period, start_date=start, end_date=end)
                queries.insert_data_source(
                    db, series="SPY", provider_url=SPY_URL, input_url=spy_input_url, input_sha256=spy_hash
                )
                queries.insert_data_source(
                    db, series="DGS3MO", provider_url=FRED_URL, input_url=FRED_CSV, input_sha256=fred_hash
                )
                for day, value in yields:
                    queries.insert_treasury3m(db, observation_date=day.isoformat(), annual_yield_pct=value)
                for period, prices, returns, volatility, correlation_lag1 in summaries:
                    queries.insert_spy_period_summary(
                        db,
                        period=period,
                        price_observations=prices,
                        return_observations=returns,
                        volatility_annualized=volatility,
                        abs_return_lag1_correlation=correlation_lag1,
                    )
                if not summary_only:
                    for trade_date, price, log_return, volatility in daily:
                        queries.insert_spy_daily(
                            db,
                            trade_date=trade_date,
                            adjusted_close_usd=price,
                            log_return=log_return,
                            volatility_20d_annualized=volatility,
                        )
            if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("Database integrity check failed.")
            if db.execute("PRAGMA foreign_key_check").fetchone():
                raise ValueError("Database foreign key check failed.")
        temp_database.replace(output)
