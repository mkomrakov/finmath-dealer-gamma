# When Hedging Becomes the Problem: Dealer Gamma and Market Stability

This HSE University Financial Mathematics project studies how option dealers' delta hedges affect volatility as dealer gamma changes. The model has Leland option dealers, arbitrageurs who trade under position limits, and noise traders. The repository includes market data for calibration. [Model description](MODEL.md)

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

Download the SPY CSV as shown in [Build the daily database](#build-the-daily-database) before running `task db:build`. The fit and validation tasks save JSON files to `data/local/model/`.

```sh
task db:build
task run:fit
task run:validate -- --parameters data/local/model/calibrated_parameters.json
task run:notebook
```

Use `DATABASE=path/to/file.sqlite3` to choose another database for the build, fit, or validation. To use another SPY CSV, set `SPY_CSV` to its path and `SPY_INPUT_URL` to its source URL. `task run:notebook` opens the notebook in JupyterLab.

## Open the calibration database

The SQLite snapshot at `data/calibration.sqlite3` contains DGS3MO yields and SPY summary statistics. Query it with the SQLite command line.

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

The model is the `dealer_gamma` package in `src/`. Its command-line modules use only the Python 3.14 standard library. Run `uv sync` to create the environment and install the package in editable mode. uv installs Python 3.14 if needed. [uv documentation](https://docs.astral.sh/uv/)

Use a `Date` column with ISO dates and an `Adj Close` column with prices adjusted for cash dividends and splits. The example downloads the Yahoo Finance CSV used for the snapshot.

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

A run lasts 1,400 sessions, including 200 for burn-in. This example uses the saved parameters. With a long fraction of `0.5`, ten dealers are long and ten are short. The call quantities offset. Dealers on the two sides can still send different orders because they use different Leland volatilities.

```sh
uv run python -m dealer_gamma.market_model --seed 4200 --long-fraction 0.5 \
  --output data/local/model/baseline.csv
```

Each CSV row gives prices, volatility, the option bid and ask, and stock trading fees. Then come `<group>_order`, `<group>_shares`, and `<group>_cash` for each agent group in configuration order (`arbitrage`, `noise`, `dealer`, and `shock` in the baseline) and for the `clearing` account. Select `in_analysis = 1` to skip burn-in. Add `--shock-step 601 --sell-quantity 25` to sell 25 shares in session 601.

## Configure the market

The command line runs the baseline market. In Python or the notebook, a `MarketConfig` sets the agent groups and the market rules. `baseline_config(long_fraction)` returns the fitted model. Builders make groups with the baseline defaults, and keyword arguments set agent fields, including the strategy functions that define behavior.

```python
from dealer_gamma.agents import AgentGroup, PartialHedge, StudentTShock, arbitrageurs, dealers, noise_traders, tanh_response
from dealer_gamma.market_model import SqrtImpact, baseline_config, load_parameters, simulate, write_csv

config = baseline_config(long_fraction=0.0).with_group(dealers(40, long_fraction=0.0, hedge=PartialHedge(0.5)))
config = config.with_group(arbitrageurs(20, response=tanh_response)).with_shock(601, 25.0)
history = list(simulate(load_parameters("calibrated_parameters.json"), seed=4200, config=config))
write_csv(history, "data/local/model/custom.csv")
```

| Part | Built-in choices (baseline first) |
| --- | --- |
| Arbitrageur `response` | `linear_response`, `step_response`, `tanh_response` |
| Arbitrageur `risk` | `historical_es`, `normal_es`, `no_risk_limit` |
| Noise trader `own_shock`, market `common_shock` | `gaussian_shock`, `StudentTShock(df)` |
| Dealer `hedge` | `full_hedge`, `PartialHedge(ratio)`, `BandHedge(width)` |
| Dealer or market `quote_volatility` | `leland_volatility`, `black_scholes_volatility` |
| Market `price_impact` | `LinearImpact(0.001)`, `SqrtImpact(coefficient)` |
| Market `noise_activity` | `AR1Activity(std=0.7)`, `ConstantActivity()` |

`MarketConfig` also sets the trade cost, option term, volatility window and floor, and the expected-shortfall window, tail, and floor. It rejects a Leland quote whose buyer volatility is undefined at the volatility floor. With the 5% floor, the one-way cost must stay below about 0.197%.

A new agent type is a dataclass that extends `Agent` and implements `order(session)`. Add it with `config.with_group(AgentGroup("name", agents))`. The group name `clearing` is reserved. `research.ipynb` section 7.2 has an example.

Rules for strategies and agents:

- A strategy function uses only its arguments and draws random numbers only from the generator it receives. `simulate` copies agents for each run but shares functions and their closures, so state kept in a closure would leak between runs.
- Keep state that lasts across sessions in fields of the agent. Each run starts from a fresh copy of the configured agents.
- `order` and `settle` return amounts and leave the accounts alone. The market books the agent's side and the clearing account's side.
- On a renewal session, `session.settlement` is the payoff of the expired call and `session.call(sigma)` prices the new one. `session.log_returns` holds the returns of completed sessions: session `t` sees `t − 1` of them.
- An agent that reads `session.noise_scale` or `session.parameters` declares the parameters it uses in `uses_parameters`. The fit estimates only the declared parameters. If none is declared, `fit_sample` raises an error. A run with constant returns also raises an error, because its statistics are undefined.

## Fit and validate the model locally

Build the daily SQLite database first. Fit on data from 2018 through 2022 and validate on data from 2023 through 2024.

```sh
uv run python -m dealer_gamma.calibrate_model fit --output data/local/model/calibrated_parameters.json
uv run python -m dealer_gamma.calibrate_model validate --parameters data/local/model/calibrated_parameters.json
```

Validation saves `data/local/model/validation.json`. To simulate with a new fit, pass the fitted parameter file to `dealer_gamma.market_model --parameters`.

## Read the research notebook

`research.ipynb` loads and prepares the data, explores returns, fits and validates the model, and runs the dealer gamma experiment. It uses the same simulation and fitting code as the command line and checks the fit against `calibrated_parameters.json`. If the archived SPY CSV is missing, the notebook downloads it to `data/local/`. It builds `data/local/calibration.sqlite3`. The `notebook` dependency group includes Jupyter and matplotlib.

```sh
uv sync --group notebook
uv run --group notebook jupyter lab research.ipynb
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
- DGS3MO is the market yield on U.S. Treasury securities at 3-month constant maturity. The Board of Governors of the Federal Reserve System publishes the series. It is in the public domain. Retrieved from FRED on 2026-11-27. [FRED series](https://fred.stlouisfed.org/series/DGS3MO)
