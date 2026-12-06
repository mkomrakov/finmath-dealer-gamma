# When Hedging Becomes the Problem: Dealer Gamma and Market Stability

This project studies how option dealers' delta hedges affect volatility as dealer gamma changes. The market has such agents: a Kirman crowd, fundamentalists, chartists, noise traders, Leland option dealers, market makers and high-frequency traders. The repository includes market data for calibration. [Model description](MODEL.md)

## Run with Task

Install [Task](https://taskfile.dev/docs/installation) and [uv](https://docs.astral.sh/uv/). Run the commands from the repository root.

```sh
task --list
task run
task run -- --seed 101 --long-fraction 0.75 --output data/local/model/long.csv
task run:shock
task test
```

`task run` saves the baseline simulation as a CSV. `task run:shock` runs a short-gamma book and adds a sale of 25 shares in session 601. Both save their output to `data/local/model/` by default.

Download the SPY CSV as shown in [Build the daily database](#build-the-daily-database) before running `task db:build`. `task run:fit` writes `calibrated_parameters.json` at the repository root, the one parameter file that the simulator, validation, checks, hypothesis tests and notebook read by default. The other tasks save JSON files to `data/local/model/`.

```sh
task db:build
task run:fit
task run:validate
task check
task hypotheses
task hypotheses -- --compare-timing
task run:notebook
```

`task check` runs the behaviour checks and the two reference experiments. `task hypotheses` tests the preregistered hypotheses H1–H3 and repeats H1 across five book sizes. `task hypotheses -- --compare-timing` compares same-session and lagged hedging and writes `data/local/model/hedge_timing.json`, which the notebook reads. Both use SciPy from the `analysis` dependency group. The simulator and calibration use only the standard library.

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

A run lasts 1,400 sessions, including 200 for burn-in. This example uses the saved parameters. With a long fraction of `0.5`, 20 of the 40 dealers are long. The call quantities offset. Dealers on the two sides can still send different orders because they use different Leland volatilities.

```sh
uv run python -m dealer_gamma.market_model --seed 4200 --long-fraction 0.5 \
  --output data/local/model/baseline.csv
```

Each CSV row records the reference price, the closing touch (`best_bid`, `best_ask`, `mid`), the public price, the last trade price and the takers' VWAP. It reports taker volume crossed, filled from the book and cleared. `maker_crossed_volume` records shares matched between makers at the close. The remaining fields give volatility, the bid and ask of a new 30-session ATM call, dealer gamma, the local feedback gain, fees, and whether the clearing root was certified unique.

The CSV also gives `<group>_order`, `<group>_shares` and `<group>_cash` for each agent group, external orders and the clearing account. Empty cells mark undefined values, such as the mid of a one-sided book. Select `in_analysis = 1` to skip burn-in. Add `--shock-step 601 --sell-quantity 25` to sell 25 shares in session 601.

## Configure the market

The command line runs the baseline market. In Python or the notebook, a `MarketConfig` sets the agent groups and the market rules. `baseline_config(long_fraction)` returns the fitted model with 340 agents. Builders make groups from group totals: `fundamentalists(total_strength=...)`, `chartists(total_strength=...)`, `noise_traders()`, `kirman_crowd(switching=..., herding=...)`, `dealers(long_fraction=..., total_units=..., stagger=...)`, `market_makers(depth=..., inventory=...)` and `high_frequency_traders(...)`.

```python
from dataclasses import replace
from dealer_gamma.market_model import SqrtImpact, baseline_config, load_parameters, simulate, write_csv

config = baseline_config(long_fraction=0.0, total_units=80.0).with_shock(601, 25.0)
config = replace(config, hedge_timing="previous_close", price_impact=SqrtImpact(0.002))
history = list(simulate(load_parameters(), seed=4200, config=config))
write_csv(history, "data/local/model/custom.csv")
```

| Part | Built-in choices (baseline first) |
| --- | --- |
| Market `hedge_timing` | `"same_session"` (hedge fixed point solved in the session), `"previous_close"` (hedge one session late) |
| Fundamentalist `risk` | `historical_es`, `normal_es`, `no_risk_limit` |
| Dealer or market `quote_volatility` | `leland_volatility`, `black_scholes_volatility` |
| Market `price_impact` | `LinearImpact(0.001)`, `SqrtImpact(coefficient)` |

`MarketConfig` also sets the trade cost, option term, volatility window and floor, the expected-shortfall window, tail and floor, and external orders. It rejects a Leland quote whose buyer volatility is undefined at the volatility floor. A reported configuration needs at least 100 agents, three types and at least 10% of the agents in every type; pass `debug=True` for a smaller test market.

A new agent type is a dataclass that extends `Agent` and implements `order(view)`, or `quote(view)` for a maker. Add it with `config.with_group(AgentGroup("name", agents))`. The names `clearing` and `external` are reserved.

Rules for agents:

- An agent sees only its view, a frozen dataclass of values built from the previous close. It never receives other agents, the order book or the market. The `view` class variable selects the view: `View`, `PublicView`, `FundamentalView`, `CrowdView`, `DealerView`, `MakerView` or `HFTView`.
- Draw random numbers only from `self.rng`. The market seeds it from the run's seed and the agent's unique `key`, which the group assigns as `<group>-<index>`.
- Keep state that lasts across sessions in fields of the agent. Each run starts from a fresh copy of the configured agents.
- `order` and `settle` return amounts and leave the accounts alone. The market books every fill for both sides.
- An agent that reads `view.parameter(name)` declares the names in `uses_parameters`. The fit estimates only the declared parameters. If none is declared, `fit_sample` raises an error. A run with constant returns also raises an error, because its statistics are undefined.

## Fit and validate the model locally

Build the daily SQLite database first. Fit on data from 2018 through 2022 and validate on data from 2023 through 2024.

```sh
uv run python -m dealer_gamma.calibrate_model fit
uv run python -m dealer_gamma.calibrate_model validate
```

The fit writes `calibrated_parameters.json` at the repository root. Validation reads it and saves `data/local/model/validation.json`. Pass `--output` or `--parameters` to use another file.

## Read the research notebook

`research.ipynb` loads and prepares the data, explores returns, fits and validates the model, and runs the dealer gamma experiment. It uses the same simulation and fitting code as the command line and checks the fit against `calibrated_parameters.json`. If the archived SPY CSV is missing, the notebook downloads it to `data/local/`. It builds `data/local/calibration.sqlite3`. The `notebook` dependency group includes Jupyter and Matplotlib. The `analysis` group adds SciPy for the hypothesis tests.

Section 8.1 of the notebook reads the hedge timing report `data/local/model/hedge_timing.json`. Create it with `task hypotheses -- --compare-timing` before you open the notebook.

```sh
task hypotheses -- --compare-timing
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
