-- name: InsertStudyPeriod :exec
INSERT INTO study_period (period, start_date, end_date)
VALUES (?, ?, ?);

-- name: InsertDataSource :exec
INSERT INTO data_source (series, provider_url, input_url, input_sha256)
VALUES (?, ?, ?, ?);

-- name: InsertTreasury3m :exec
INSERT INTO treasury_3m (observation_date, annual_yield_pct)
VALUES (?, ?);

-- name: InsertSpyPeriodSummary :exec
INSERT INTO spy_period_summary (
    period, price_observations, return_observations,
    volatility_annualized, abs_return_lag1_correlation
)
VALUES (?, ?, ?, ?, ?);

-- name: InsertSpyDaily :exec
INSERT INTO spy_daily (trade_date, adjusted_close_usd, log_return, volatility_20d_annualized)
VALUES (?, ?, ?, ?);
