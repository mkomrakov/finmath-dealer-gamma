# When Hedging Becomes the Problem: Dealer Gamma and Market Stability

This project studies how dealer gamma affects volatility through delta hedging. The simulated market has a Kirman crowd, fundamentalists, chartists, noise traders, option dealers and market makers. We fit the model to SPY returns. [Model description](MODEL.md)

## Layout

| Path | Contents |
| --- | --- |
| `src/dealer_gamma/` | Data import, agent rules, option pricing, order execution, simulation, fitting and statistical tests. |
| `research.ipynb` | Runs the study in order and saves its reports. |
| `calibrated_parameters.json` | The reference fit. The notebook refits and checks that it gets this file again. |
| `data/` | DGS3MO yields and the summary snapshot `calibration.sqlite3`. Daily SPY prices and every generated file go to `data/local/`, which git ignores. |
| `MODEL.md` | The model, the fixed hypotheses and the results. |
| `tests/` | Unit tests of the blocks. |

## Run the study

Install [uv](https://docs.astral.sh/uv/) and run the commands from the repository root. uv installs Python 3.14 if needed.

```sh
uv sync --locked --group notebook
uv run --locked --group notebook jupyter lab research.ipynb
```

Run all cells. The notebook downloads the archived SPY CSV to `data/local/spy.csv` and checks its SHA-256. It builds `data/local/calibration.sqlite3` and fits the model. Then it runs the baseline simulation, the validation, the checks and the hypothesis tests, and saves each result to `data/local/model/`:

| File | Step |
| --- | --- |
| `fit.json` | Method-of-moments fit on 2018-2022. It must equal `calibrated_parameters.json`. |
| `baseline.csv` | One run with seed 4200 and half of the dealers long. |
| `pilot.json` | Paired starting-gap runs and results for three inventory unload fractions. |
| `validation.json` | Out-of-sample comparison with 2023-2024. |
| `checks.json` | The two reference experiments, the market checks and the ablation that switches one component off at a time. |
| `hypotheses.json` | H1-H3 and the sensitivity grid. |

The simulator uses NumPy and SciPy. The checks and hypothesis tests run simulations in parallel. The `notebook` group adds JupyterLab and Matplotlib.

If a deliberate model change moves the fit, the notebook stops and names the keys that differ. Copy `data/local/model/fit.json` over `calibrated_parameters.json` and run it again.

Run the unit tests with:

```sh
uv run --locked python -m unittest discover -s tests
```

## The calibration database

The SQLite snapshot at `data/calibration.sqlite3` contains DGS3MO yields and SPY summary statistics. Query it with the SQLite command line.

```sh
sqlite3 -readonly -header -column data/calibration.sqlite3 \
  'SELECT * FROM period_summary ORDER BY start_date;'
```

| Period | Dates | SPY sessions | Annualized SPY volatility | Lag-1 correlation of absolute returns | Mean annual Treasury yield |
| --- | --- | ---: | ---: | ---: | ---: |
| Calibration | 2018-2022 | 1,259 | 21.64% | 0.384 | 1.31% |
| Validation | 2023-2024 | 502 | 12.81% | 0.015 | 5.23% |

Keep daily SPY prices and returns in your local database. See the [Yahoo Terms of Service](https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html). `build_database` refuses to write daily prices to the tracked snapshot.

The importer needs a `Date` column with ISO dates and an `Adj Close` column with prices adjusted for cash dividends and splits. It checks every 2018–2024 trading date against the NYSE Arca calendar, including early closes. It reads Treasury yields from `data/treasury_3m.csv` and replaces the output file only after the database passes its integrity checks. To rebuild the snapshot after the notebook has downloaded the SPY CSV:

```python
from pathlib import Path
from dealer_gamma.build_database import build_database

spy_input_url = "https://raw.githubusercontent.com/Setooooo/etf-insight/25eafd054ddb16d5471761312a0c852a672d6431/data/raw/SPY.csv"
build_database(Path("data/local/spy.csv"), spy_input_url, Path("data/calibration.sqlite3"), summary_only=True)
```

## Use the simulator

A run lasts 1,400 sessions, including 200 for burn-in. `simulate(parameters, seed=..., long_fraction=..., units_per_dealer=..., with_dealers=...)` yields one record per session. With a long fraction of `0.5`, 20 of the 40 dealers are long. `crowd=False`, `fundamentalists=False` or `chartists=False` switches a taker group off, and `herding=0.0` keeps the crowd's orders without copying.

```python
from dealer_gamma.market_model import load_parameters, simulate, write_csv

history = simulate(load_parameters(), seed=4200, long_fraction=0.0, units_per_dealer=2.0)
write_csv(history, "data/local/model/short.csv")
```

Dealers hedge at `session_price`. Each market maker then unloads half its inventory into external liquidity. The resulting `price` is the close and supplies the returns for the study. Pass `maker_unload` to test another fraction. The fitted run starts with a log gap of 0.1 between the fundamental value and the stock price.

The CSV reports the net taker order and how much the book and clearing account fill before unloading. It gives `vwap` for the book fills, 20-session volatility, crowd sentiment, the fundamental value, dealer gamma and clearing diagnostics. The positions in `<group>_shares` and `clearing_shares` sum to zero. Empty cells mark undefined values, such as VWAP when the book fills no shares. Select `in_analysis = 1` to skip burn-in.

## Change the database queries

The modules query SQLite through typed functions in `src/dealer_gamma/db/`. [sqlc](https://sqlc.dev) checks the queries in `queries/` against `schema.sql` and generates the Python functions with the [sqlc-gen-better-python](https://github.com/rayakame/sqlc-gen-better-python) plugin. Each query binds its arguments as parameters.

After you edit the schema or a query, regenerate and commit the package. Make changes to `src/dealer_gamma/db/` through the generator. Run `sqlc diff` to check the package against the SQL.

```sh
sqlc generate
```

## Data definitions

| Table or view | Contents |
| --- | --- |
| `data_source` | Provider URLs, input URLs and SHA-256 checksums of the input files. |
| `study_period` | Inclusive calendar dates for calibration and validation. |
| `treasury_3m` | Daily annual yield in percent. Missing source values appear as SQL `NULL`. |
| `spy_daily` | SPY adjusted close in USD, daily log return and annualized 20-session volatility. The local build fills this table. |
| `spy_period_summary` | SPY session count, return count, annualized volatility and lag-1 correlation of absolute returns for each period. |
| `market_daily` | One row per SPY session, with the Treasury yield as a decimal rate when available for the same date. |
| `period_summary` | SPY statistics for each period and its mean DGS3MO yield. The mean uses all available yields and is a decimal rate. |

The daily SPY log return is the logarithm of the ratio of the current adjusted close to the previous one. The first date in the database has no return. Group returns by their closing dates. The first validation return uses the last calibration close.

To annualize volatility, multiply the sample standard deviation of log returns by the square root of 252. The rolling estimate uses the latest 20 returns, including the current day's return. The period estimate uses every return in that period. The lag-1 statistic is the Pearson correlation of consecutive absolute returns within each period.

The starting risk-free rate for option pricing is the mean of all available DGS3MO yields in the calibration period. The daily view reports missing yields as `NULL`.

## Sources

- Yahoo Finance supplies daily adjusted closes for SPY. The database records the archive and its checksum. [SPY historical data](https://finance.yahoo.com/quote/SPY/history/)
- NYSE Group publishes the trading calendar for NYSE Arca. [2018–2020 holidays](https://ir.theice.com/press/news-details/2017/NYSE-Group-Announces-2018-2019-and-2020-Holiday-and-Early-Closings-Calendar/default.aspx), [2021 holidays](https://ir.theice.com/press/news-details/2018/NYSE-Group-Announces-2019-2020-and-2021-Holiday-and-Early-Closings-Calendar/default.aspx), [2022–2024 holidays](https://s2.q4cdn.com/154085107/files/doc_news/NYSE-Group-Announces-2022-2023-and-2024-Holiday-and-Early-Closings-Calendar-2021.pdf), [December 5, 2018 closure](https://ir.theice.com/press/news-details/2018/New-York-Stock-Exchange-to-Honor-President-George-H-W-Bush/default.aspx)
- DGS3MO is the market yield on U.S. Treasury securities at 3-month constant maturity. The Board of Governors of the Federal Reserve System publishes the series. It is in the public domain. Retrieved from FRED on 2026-11-27. [FRED series](https://fred.stlouisfed.org/series/DGS3MO)
