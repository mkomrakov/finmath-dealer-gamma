PRAGMA user_version = 1;

CREATE TABLE data_source (
    series TEXT NOT NULL PRIMARY KEY,
    provider_url TEXT NOT NULL,
    input_url TEXT NOT NULL,
    input_sha256 TEXT NOT NULL CHECK (length(input_sha256) = 64)
);

CREATE TABLE study_period (
    period TEXT NOT NULL PRIMARY KEY,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL CHECK (end_date >= start_date)
);

CREATE TABLE treasury_3m (
    observation_date TEXT NOT NULL PRIMARY KEY,
    annual_yield_pct REAL
);

CREATE TABLE spy_daily (
    trade_date TEXT NOT NULL PRIMARY KEY,
    adjusted_close_usd REAL NOT NULL CHECK (adjusted_close_usd > 0),
    log_return REAL,
    volatility_20d_annualized REAL CHECK (volatility_20d_annualized >= 0)
);

CREATE TABLE spy_period_summary (
    period TEXT NOT NULL PRIMARY KEY REFERENCES study_period (period),
    price_observations INTEGER NOT NULL CHECK (price_observations > 0),
    return_observations INTEGER NOT NULL CHECK (return_observations > 2),
    volatility_annualized REAL NOT NULL CHECK (volatility_annualized >= 0),
    abs_return_lag1_correlation REAL NOT NULL
        CHECK (abs_return_lag1_correlation BETWEEN -1 AND 1)
);

CREATE VIEW period_summary AS
SELECT
    p.period,
    p.start_date,
    p.end_date,
    s.price_observations,
    s.return_observations,
    s.volatility_annualized,
    s.abs_return_lag1_correlation,
    count(t.annual_yield_pct) AS yield_observations,
    avg(t.annual_yield_pct) / 100.0 AS mean_treasury_3m_annual_rate
FROM study_period AS p
JOIN spy_period_summary AS s USING (period)
LEFT JOIN treasury_3m AS t ON t.observation_date BETWEEN p.start_date AND p.end_date
GROUP BY p.period;

CREATE VIEW market_daily AS
SELECT
    s.trade_date,
    p.period,
    s.adjusted_close_usd,
    s.log_return,
    s.volatility_20d_annualized,
    t.annual_yield_pct / 100.0 AS treasury_3m_annual_rate
FROM spy_daily AS s
JOIN study_period AS p ON s.trade_date BETWEEN p.start_date AND p.end_date
LEFT JOIN treasury_3m AS t ON t.observation_date = s.trade_date;
