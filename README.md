# When Hedging Becomes the Problem: Dealer Gamma and Market Stability

This Financial Mathematics project at HSE University uses an agent-based model to study how dealers' delta hedging affects market volatility as dealer gamma changes. The repository includes market data for calibration.

## Run with Task

Install [Task](https://taskfile.dev/docs/installation) and [uv](https://docs.astral.sh/uv/). Run these commands from the repository root.

```sh
task --list
task run
task run -- --seed 101 --long-fraction 0.75 --output data/local/model/long.csv
task run:shock
task test
```

`task run` writes the baseline CSV. `task run:shock` uses short gamma and adds a sale of 25 shares at session 601. Both write to `data/local/model/` by default.

Download the SPY CSV as shown in [Build the daily database](#build-the-daily-database) before you run `task db:build`. The fit and validation tasks write JSON files to `data/local/model/`.

```sh
task db:build
task run:fit
task run:validate -- --parameters data/local/model/calibrated_parameters.json
task run:notebook
```

Use `DATABASE=path/to/file.sqlite3` to select a different database for the build, fit, or validation. To build from a different SPY CSV, set `SPY_CSV` to its path and `SPY_INPUT_URL` to its source URL. `task run:notebook` opens the study in JupyterLab.

## Open the calibration database

The SQLite snapshot at `data/calibration.sqlite3` contains DGS3MO yields and summary statistics for SPY. Query it with the SQLite command line.

```sh
sqlite3 -readonly -header -column data/calibration.sqlite3 \
  'SELECT * FROM period_summary ORDER BY start_date;'
```

| Period | Dates | SPY sessions | Annualized SPY volatility | Lag-1 correlation of absolute returns | Mean annual Treasury yield |
| --- | --- | ---: | ---: | ---: | ---: |
| Calibration | 2018–2022 | 1,259 | 21.64% | 0.384 | 1.31% |
| Validation | 2023–2024 | 502 | 12.81% | 0.015 | 5.23% |

Keep daily SPY prices and returns in your local database. See the [Yahoo Terms of Service](https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html).

## Build the daily database

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.14, and needs only the standard library. Run `uv sync` once to create the environment. uv installs Python 3.14 if it is missing.

A daily SPY CSV needs a `Date` column with ISO dates and an `Adj Close` column with closing prices adjusted for cash dividends and splits. This example downloads the archived Yahoo Finance CSV used to build the snapshot.

```sh
mkdir -p data/local
spy_input_url='https://raw.githubusercontent.com/Setooooo/etf-insight/25eafd054ddb16d5471761312a0c852a672d6431/data/raw/SPY.csv'
curl --fail --location "$spy_input_url" --output data/local/spy.csv
uv run build_database.py --spy-csv data/local/spy.csv --spy-input-url "$spy_input_url"
sqlite3 -readonly -header -column data/local/calibration.sqlite3 \
  'SELECT * FROM market_daily ORDER BY trade_date DESC LIMIT 5;'
```

The script reads Treasury yields from `data/treasury_3m.csv`. It replaces the output file after the database passes its integrity checks. To rebuild the repository snapshot, add `--summary-only --output data/calibration.sqlite3` to the build command. Git ignores `data/local/`.

## Run the fitted model

Each run lasts 1,400 sessions, including 200 for burn-in. This example uses the saved parameters and sets the long fraction to `0.5`, so ten dealers hold long positions and ten hold short positions. See [the model description](MODEL.md).

```sh
uv run market_model.py --seed 4200 --long-fraction 0.5 \
  --output data/local/model/baseline.csv
```

The CSV records prices, volatility, option marks, and order quantities for each session. It also records the cash and shares held by each group. Select `in_analysis = 1` to skip the burn-in period. For a sale of 25 shares at session 601, add `--shock-step 601 --sell-quantity 25`.

## Fit and validate the model locally

Build the daily SQLite database first. Fit the model on data from 2018 through 2022, then validate the fitted parameters against data from 2023 through 2024.

```sh
uv run calibrate_model.py fit --output data/local/model/calibrated_parameters.json
uv run calibrate_model.py validate --parameters data/local/model/calibrated_parameters.json
```

Validation writes `data/local/model/validation.json`. To run the simulator with a new fit, pass the parameter file to `market_model.py --parameters`.

## Read the research notebook

`research.ipynb` walks through the whole study in one place: data collection, preprocessing, exploratory analysis, the model, calibration, validation, and the dealer gamma experiment. It repeats the code of the three scripts and checks that its fit matches `calibrated_parameters.json`. The notebook downloads the archived SPY CSV to `data/local/` if it is missing and builds `data/local/calibration.sqlite3`. Jupyter and matplotlib are in the `notebook` dependency group.

```sh
uv sync --group notebook
uv run --group notebook jupyter lab research.ipynb
```

## Change the database queries

The scripts reach SQLite through typed functions in `db/`. [sqlc](https://sqlc.dev) generates them from `schema.sql` and the queries in `queries/` with the [sqlc-gen-better-python](https://github.com/rayakame/sqlc-gen-better-python) plugin. Each query binds its arguments as parameters. sqlc checks every query against the schema when it generates the code.

After you edit the schema or a query, regenerate the package and commit the result. Do not edit `db/` by hand. To check that `db/` matches the SQL, run `sqlc diff`.

```sh
sqlc generate
```

## Data definitions

| Table or view | Contents |
| --- | --- |
| `data_source` | Provider URLs, input URLs and SHA-256 checksums of the input files. |
| `study_period` | Inclusive calendar dates for calibration and validation. |
| `treasury_3m` | Daily annual yield in percent. Source entries without a value are SQL `NULL`. |
| `spy_daily` | SPY adjusted close in USD, daily log return and annualized 20-session volatility. The local build fills this table. |
| `spy_period_summary` | SPY session count, return count, annualized volatility and lag-1 correlation of absolute returns for each period. |
| `market_daily` | One row per SPY session, with the Treasury yield as a decimal rate when available for the same date. |
| `period_summary` | SPY statistics for each period and the mean of all available DGS3MO yields in that period. The mean is a decimal rate. |

To calculate a daily SPY log return, divide the current adjusted close by the previous adjusted close and take the logarithm. The first date in the database has no return. The closing date determines the period, so the first validation return uses the last close of the calibration period.

Annualized volatility is the sample standard deviation of log returns times the square root of 252. The rolling estimate uses the latest 20 returns, including the current day's return. The period estimate uses every return in that period. The lag-1 statistic is the Pearson correlation of consecutive absolute returns within each period.

The starting risk-free rate for option pricing is the mean of all available DGS3MO yields in the calibration period. The daily view reports missing yields as `NULL`.

## Sources

- Daily adjusted closing prices for SPY come from Yahoo Finance. The database records which archived CSV it used and the file's checksum. [SPY historical data](https://finance.yahoo.com/quote/SPY/history/)
- The Board of Governors of the Federal Reserve System publishes DGS3MO, the market yield on U.S. Treasury securities at 3-month constant maturity. The series is in the public domain. Retrieved from FRED on 2026-11-27. [FRED series](https://fred.stlouisfed.org/series/DGS3MO)
