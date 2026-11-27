# Market model

The model has 40 fundamentalists, 40 trend followers, and 20 option dealers. Each agent has a cash balance and a stock position. The dealer also holds European calls on the stock. The clearing account fills residual orders and takes the opposite option positions. All stocks and options in the simulation use synthetic prices and positions. The research question follows [Buis et al. (2024)](https://doi.org/10.1016/j.jedc.2024.104880).

## Session sequence

1. Add the mean daily SPY log return and independent Gaussian news to the log fundamental value. Start the fundamental value and stock price at 100.
2. If the calls have expired, settle them in cash at the prior close. Open new 30-session calls with a strike equal to the prior close. Transfer the premium between the dealers and the clearing account.
3. Each fundamentalist buys if the new fundamental value exceeds the prior close and sells if it is lower. Use a hyperbolic tangent of the log price gap divided by an agent-specific scale. Multiply this value by the order limit.
4. Each trend follower uses the exponential moving average of prior log returns. Use a hyperbolic tangent of this momentum divided by an agent-specific scale, then cube it and multiply by the fitted trend order limit.
5. Each dealer calculates the call delta at the prior close. Set the target stock position to minus the signed option quantity times delta. Send the difference between the target and current stock positions to the auction. Price and hedge the calls with [Black and Scholes (1973)](https://doi.org/10.1086/260062).
6. Sum the signed orders from the agents and the external sale, if one is scheduled. Set the new log price to the old log price plus the price impact coefficient times that sum. Execute all orders at the new price. The clearing account takes the opposite stock quantity.
7. Update the stock and cash balances, the option term, the option mark, the two momentum averages, and volatility. Compute annualized volatility from the sample standard deviation of the last 20 simulated returns. Use the SPY calibration volatility before the window is full.

The portfolio targets use the price available before execution. Delta can change when the auction moves the price. The CSV gives net dealer gamma at the time of the hedge signal. The recorded option mark uses the closing price and remaining term. At expiry the mark is the intrinsic value.

## Parameters

| Quantity | Setting | Basis |
| --- | --- | --- |
| Daily news standard deviation | Estimated by grid search | SPY calibration sample |
| Trend order limit | Estimated by grid search | SPY calibration sample |
| Daily fundamental drift | Mean SPY log return | SPY calibration sample |
| Initial annualized volatility | Sample annualized SPY volatility | SPY calibration sample |
| Annual discount rate | Mean DGS3MO yield, used as a continuous rate | 2018–2022 Treasury data |
| Fundamentalist order limit and response scales | 1.6 shares and 40 equally spaced scales from 0.055 to 0.125 | Scenario assumptions |
| Trend follower response scales | 20 equally spaced scales from 0.004 to 0.012 in each of two groups | Scenario assumptions |
| Momentum weights on the latest return | 0.40 in the fast group and 0.15 in the slow group | Scenario assumptions |
| Log price impact per share | 0.001 | Scenario assumption |
| Gross option position | Two one-share calls per dealer | Scenario assumption |
| Call term and quote volatility floor | 30 sessions and 5% annualized | Scenario assumptions |

Change the fraction of long dealers to set the net option position. At fractions `0`, `0.25`, `0.5`, `0.75`, and `1`, there are 0, 5, 10, 15, and 20 long dealers respectively. At `0.5`, equal signed positions cancel in aggregate because the dealers have identical contracts. One simulation day is one trading session. There are 252 sessions per year.

The clearing account supplies liquidity at a single price. The model abstracts from bid-ask spreads, order priority, partial fills, and variable depth. Cash earns zero interest, the stock pays zero dividends, and the accounts can borrow cash and short stock. The discount rate enters the option formula. Dealer position sizes and the clearing impact coefficient are scenario inputs.

## Calibration and validation

Fit in the neutral gamma scenario. Use the 2018–2022 SPY daily log returns. Choose the daily standard deviation of fundamental news and the trend order limit by minimizing the sum of two squared errors. The first error is the relative error in annualized volatility. The second is the difference in lag-1 Pearson correlation of absolute returns. Use the mean of each statistic over six runs with seeds 1100–1105. Use the same seeds for every candidate.

Search the full grid in `calibrate_model.py`. Then evaluate the midpoints between the best coarse value and its neighbors on each axis. Keep the best candidate across both stages. Each run has 200 burn-in sessions and 1,200 analysis sessions. The parameter file records the fitted values, observed statistics, fit statistics, and input checksums.

Validate at the fitted values with 30 fresh seeds, 2100–2129. Compare the 502 SPY daily returns from 2023–2024 to the first 502 post-burn-in returns of each run. For each statistic, report the historical value, the simulation median, and the empirical 2.5th and 97.5th percentiles across runs. A statistic matches if its historical value is within that interval. For the fat-tail check, require positive historical and median simulated excess kurtosis as well. Compute excess kurtosis as the fourth central moment divided by the square of the second central moment, minus three. This check uses one measure of return tails. See [Cont (2001)](https://doi.org/10.1080/713665670).

## Results

The search evaluated 72 candidates. The fitted daily news standard deviation is 1.30%, and the trend order limit is 0.875 shares per agent. The annual discount rate is 1.31068%. See [the parameter file](calibrated_parameters.json).

| Calibration statistic, 2018–2022 | SPY | Simulation mean |
| --- | ---: | ---: |
| Annualized volatility | 21.64% | 21.59% |
| Lag-1 correlation of absolute returns | 0.384 | 0.383 |
| Excess kurtosis | 11.187 | −0.098 |

| Validation statistic, 2023–2024 | SPY | Simulation median | Central 95% of simulations |
| --- | ---: | ---: | ---: |
| Annualized volatility | 12.81% | 21.81% | 20.38% to 24.31% |
| Lag-1 correlation of absolute returns | 0.015 | 0.389 | 0.336 to 0.461 |
| Excess kurtosis | 0.753 | −0.140 | −0.504 to 0.269 |

The model reproduces the positive lag-1 correlation of absolute returns in the calibration sample. In the validation period it overestimates volatility and the persistence of absolute returns. The simulated returns also have lower excess kurtosis in both periods. All three validation statistics fall outside the corresponding simulation intervals. The fitted configuration represents the 2018–2022 calibration period.
