# When Hedging Becomes the Problem: Dealer Gamma and Market Stability

This project studies how option dealers' delta hedges affect volatility as dealer gamma changes. The market has six agent types: a Kirman crowd, fundamentalists, chartists, noise traders, Leland option dealers and market makers. The repository includes market data for calibration. [Model description](MODEL.md)

## Run with Task

Install [Task](https://taskfile.dev/docs/installation) and [uv](https://docs.astral.sh/uv/). Run the commands from the repository root.

```sh
task --list
task run
task run -- --seed 101 --long-fraction 0.75 --output data/local/model/long.csv
task test
```

`task run` saves the baseline simulation as a CSV in `data/local/model/`.

Download the SPY CSV as shown in [Build the daily database](#build-the-daily-database) before running `task db:build`. `task run:fit` writes `calibrated_parameters.json` at the repository root, the one parameter file that the simulator, validation, checks, hypothesis tests and notebook read by default. The other tasks save JSON files to `data/local/model/`.

```sh
task db:build
task run:fit
task run:validate
task check
task hypotheses
task run:notebook
```

`task check` runs the two reference experiments and the market checks and writes `data/local/model/checks.json`. `task hypotheses` tests the hypotheses H1–H3, repeats H1 across five book sizes and writes `data/local/model/hypotheses.json`. Both use SciPy from the `analysis` dependency group. The simulator and calibration use only the standard library.

Use `DATABASE=path/to/file.sqlite3` to choose another database for the build, fit, or validation. To use another SPY CSV, set `SPY_CSV` to its path and `SPY_INPUT_URL` to its source URL. `task run:notebook` opens the notebook in JupyterLab.

## Open the calibration database

The SQLite snapshot at `data/calibration.sqlite3` contains DGS3MO yields and SPY summary statistics. Query it with the SQLite command line.

```sh
sqlite3 -readonly -header -column data/calibration.sqlite3 \
  'SELECT * FROM period_summary ORDER BY start_date;'
```

| Period | Dates | SPY sessions | Annualized SPY volatility | Lag-1 correlation of absolute returns | Mean annual Treasury yield |
| --- | --- | ---: | ---: | ---: | ---: |
| Calibration | 2018-2022 | 1,259 | 21.64% | 0.384 | 1.31% |
| Validation | 2023-2024 | 502 | 12.81% | 0.015 | 5.23% |

Keep daily SPY prices and returns in your local database. See the [Yahoo Terms of Service](https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html).

## Build the daily database

The model is the `dealer_gamma` package in `src/`. Its command-line modules use only the Python 3.14 standard library. Run `uv sync` to create the environment and install the package in editable mode. uv installs Python 3.14 if needed. [uv documentation](https://docs.astral.sh/uv/)

Use a `Date` column with ISO dates and an `Adj Close` column with prices adjusted for cash dividends and splits. The builder checks every 2018–2024 trading date against the NYSE Arca calendar, including early closes. The example downloads the Yahoo Finance CSV used for the snapshot.

```sh
mkdir -p data/local
spy_input_url='https://raw.githubusercontent.com/Setooooo/etf-insight/25eafd054ddb16d5471761312a0c852a672d6431/data/raw/SPY.csv'
curl --fail --location "$spy_input_url" --output data/local/spy.csv
uv run python -m dealer_gamma.build_database --spy-csv data/local/spy.csv --spy-input-url "$spy_input_url"
sqlite3 -readonly -header -column data/local/calibration.sqlite3 \
  'SELECT * FROM market_daily ORDER BY trade_date DESC LIMIT 5;'
```

The script reads Treasury yields from `data/treasury_3m.csv`. It replaces the output file after the database passes its integrity checks. Add `--summary-only --output data/calibration.sqlite3` to rebuild the repository snapshot. Git ignores `data/local/`.

## Run the fitted model

A run lasts 1,400 sessions, including 200 for burn-in. This example uses the saved parameters. With a long fraction of `0.5`, 20 of the 40 dealers are long. Add `--units-per-dealer 2` for a larger book or `--no-dealers` for the market without dealers.

```sh
uv run python -m dealer_gamma.market_model --seed 4200 --long-fraction 0.5 \
  --output data/local/model/baseline.csv
```

Each CSV row records the session price, its log return and the 20-session volatility, the optimist share of the crowd and the fundamental value. It gives the net taker order, the volume filled by the makers' book and by the clearing account, and the clearing account's position `clearing_shares`. The remaining fields give dealer gamma, whether the clearing root was certified unique, the clearing residual, and `<group>_shares` for each agent group. The positions of the groups and the clearing account sum to zero. Empty cells mark undefined values, such as the clearing certificate of a market without dealers. Select `in_analysis = 1` to skip burn-in.

In Python or the notebook, `simulate(parameters, seed=..., long_fraction=..., units_per_dealer=..., with_dealers=...)` yields one record per session.

```python
from dealer_gamma.market_model import load_parameters, simulate, write_csv

history = simulate(load_parameters(), seed=4200, long_fraction=0.0, units_per_dealer=2.0)
write_csv(history, "data/local/model/short.csv")
```

## Fit and validate the model locally

Build the daily SQLite database first. Fit on data from 2018 through 2022 and validate on data from 2023 through 2024.

```sh
uv run python -m dealer_gamma.calibrate_model fit
uv run python -m dealer_gamma.calibrate_model validate
```

The fit writes `calibrated_parameters.json` at the repository root. Validation reads it and saves `data/local/model/validation.json`. Pass `--output` or `--parameters` to use another file.

## Read the research notebook

`research.ipynb` checks and prepares the data, explores returns, explains the model, and shows the fit, validation, checks and hypothesis tests. It uses the same simulation code as the command line. If the archived SPY CSV is missing, the notebook downloads it to `data/local/`. It opens `data/local/calibration.sqlite3` read-only and loads the reports that the tasks write, so build the database and run the tasks first. The `notebook` dependency group includes Jupyter and Matplotlib. The `analysis` group adds SciPy.

```sh
task db:build
task run:fit
task run:validate
task check
task hypotheses
uv sync --group notebook --group analysis
uv run --group notebook --group analysis jupyter lab research.ipynb
```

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
