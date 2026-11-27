-- name: GetPeriodSummary :one
SELECT start_date, end_date, return_observations, mean_treasury_3m_annual_rate
FROM period_summary
WHERE period = ?;

-- name: ListPeriodReturns :many
SELECT log_return
FROM market_daily
WHERE period = ? AND log_return IS NOT NULL
ORDER BY trade_date;

-- name: ListSourceHashes :many
SELECT series, input_sha256
FROM data_source;
