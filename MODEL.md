# Market model

The model tests how the dealer book affects market volatility. It has 40 constrained arbitrageurs, 40 noise traders, and 20 option dealers. Dealers trade European calls and hedge in the stock. The clearing account fills the remaining stock orders and takes the other side of the options. The research question follows Buis et al. (2024). [Gamma Positioning and Market Quality](https://doi.org/10.1016/j.jedc.2024.104880)

## Preregistered hypotheses

The hypotheses, tests and seeds below are fixed before the confirmatory runs. The metric of a run is the annualized realized volatility of the public price, over the 1,200 sessions after a 200-session burn-in. Every configuration has 40 replications. The Holm correction at α = 0.05 covers the three primary p-values. `task hypotheses` runs everything in this section and writes `data/local/model/hypotheses.json`.

| | Hypothesis (Lecture 11, §11.9, Table 9) | Primary test | Effect size | Seeds |
| --- | --- | --- | --- | --- |
| H1 | Volatility is higher when all dealers are short gamma than when all are long. | One-sided paired t-test | Mean paired difference, 95% t interval, Cohen's d_z | 7000–7039, paired |
| H2 | Volatility falls as the share of long dealers rises (0, 0.25, 0.5, 0.75, 1). | Exact one-sided binomial test that more than half of the per-seed Spearman correlations are negative | Share of negative correlations with Clopper–Pearson 95% interval; median Spearman ρ | 7000–7039, the same paths at every share |
| H3 | Excess kurtosis is higher when all dealers are short gamma than when all are long. | One-sided Mann–Whitney U | Hodges–Lehmann shift with a bootstrap 95% interval (5,000 draws) | 7100–7139 short, 7200–7239 long |

Diagnostics outside the correction: Shapiro–Wilk on the H1 differences and a one-sided Wilcoxon signed-rank test as a robustness check. Sensitivity: the H1 effect at 0.5, 1, 2, 3 and 4 option units per dealer, on the same 40 seed pairs.

A result against the stated direction is reported as a result. The hypotheses do not change after the runs.

## Agents and session sequence

1. Start the stock price and reference value at 100. Each session, add the mean SPY return from the calibration sample and independent Gaussian news to the log reference value. Use the daily SPY volatility as a proxy for the news standard deviation.
2. Arbitrageurs compare the new reference value with the prior close. They target a long position when the stock is cheap and a short position when it is expensive. The target is zero inside a band of twice the stock transaction cost. Outside the band, use a share of capacity proportional to how far the absolute log price gap exceeds the band, up to 100%. The leverage and expected-shortfall caps limit capacity. A stock borrow cap also applies to short positions. Send an order for the difference between the target and current holding.
3. Each noise order combines a shared Gaussian demand shock with an independent Gaussian shock, using weights of 0.8 and 0.6. A common activity multiplier scales both. Its logarithm is a centered Gaussian AR(1) process with standard deviation 0.7 and fitted persistence, shifted by minus 0.7 squared. The offset makes the stationary mean squared multiplier equal to one. The current shocks set the order signs. These noise orders can pull the price away from the reference value.
4. Settle expired calls in cash at the prior close and open new calls with a strike at that price. Long dealers pay the Leland bid. Short dealers receive the Leland ask. Each dealer targets a stock position of minus the signed call quantity times its side's delta. Use the prior close and the previous session's rolling stock volatility to quote the calls.
5. Add the three groups' orders and any external order. Add 0.001 times the total number of shares ordered to the prior log price. Fill all orders at the new price. Each active stock trade pays 0.10% of its absolute notional to the clearing account, which takes the opposite net stock quantity.
6. Update cash, shares, the option term, the closing option bid and ask, and the risk windows. Annualize stock volatility by multiplying the sample standard deviation of the last 20 log returns by the square root of 252. Use the historical calibration volatility until the window fills.

This document describes the baseline configuration, `baseline_config()` in `src/dealer_gamma/market_model.py`. `MarketConfig` changes the agent counts, their rules, and the market rules. [Configure the market](README.md#configure-the-market)

The model has one tradable stock. The reference value stands in for the other side of a convergence position. The cash column shows each account's change in cash since inception. At the signal price, add an arbitrageur's $250 endowment, cash, and marked stock position to get available equity. Floor the result at zero. Stock targets use this equity with a gross leverage cap of 1 and a short limit of 1.5 shares. Each trader has a response scale between 0.015 and 0.045 in log-price units.

Each arbitrageur limits estimated one-session expected shortfall to 2% of available equity. For each side, average the worst 2.5% of the last 100 simple stock returns, using a fractional weight at the cutoff. Negative returns are losses for a long position. Positive returns are losses for a short position. Until 100 returns are available, use normal expected shortfall at the prevailing volatility. Floor the loss rate at 0.5%. Apply the limits at the signal price.

With one-way cost $\kappa$, daily step $\Delta t=1/252$, and stock volatility $\sigma$, the Leland number is $\sqrt{2/\pi}\,2\kappa/(\sigma\sqrt{\Delta t})$. Apply $\sigma\sqrt{1-\mathrm{Le}}$ to buyer quotes and $\sigma\sqrt{1+\mathrm{Le}}$ to writer quotes in Black-Scholes. The volatility floor of 5% and the 0.10% one-way cost keep both quote volatilities positive. Each dealer holds two one-share calls with a 30-session term. At expiry, the bid and ask both equal the intrinsic value.

## Scenarios and scope

Long fractions of 0, 0.25, 0.5, 0.75, and 1 give 0, 5, 10, 15, and 20 long dealers. At 0.5 the signed call quantities sum to zero. Long and short dealers use different volatilities to compute delta and gamma, so the dealers can still have net gamma and trade stock. The CSV gives aggregate gamma at the signal price, closing option quotes, and fees. A scheduled sale places one extra stock order in the selected session.

Each step is one trading session. The clearing account fills all stock orders at one price. The model abstracts from order priority and changes in market depth. Cash earns zero interest and the stock pays zero dividends. The option formula uses the mean DGS3MO rate in the calibration period as a continuous rate.

## Calibration and validation

Fit the noise order scale and activity persistence on daily SPY returns from 2018–2022 with a balanced call book. For each candidate, average annualized volatility and the lag-1 Pearson correlation of absolute returns over seeds 1100–1105. Minimize the sum of the squared relative volatility error and the squared correlation error. Search the coarse grid in `src/dealer_gamma/calibrate_model.py`, then test midpoints next to the best coarse candidate. Another configuration is fitted the same way over the parameters it uses: without noise traders nothing is fitted, and with constant noise activity only the noise order scale is fitted. Each run has 200 burn-in sessions and 1,200 analysis sessions.

Validate with 30 fresh seeds, 2100–2129. Use the first 502 returns after burn-in to match the 2023–2024 SPY sample length. A statistic matches if its historical value is inside the central 95% of the simulated statistics. For the fat-tail check, both the historical excess kurtosis and the simulated median must be positive. Excess kurtosis is the fourth central moment divided by the square of the second central moment, minus three. [Cont (2001)](https://doi.org/10.1080/713665670)

## Results

The search tested 72 candidates. The best noise order scale was 0.40 shares and the activity persistence was 0.95. The fitted parameter file records the estimates, fit statistics, and input checksums. [Fitted parameters](calibrated_parameters.json)

| Calibration statistic, 2018–2022 | SPY | Simulation mean |
| --- | ---: | ---: |
| Annualized volatility | 21.64% | 21.37% |
| Lag-1 correlation of absolute returns | 0.384 | 0.380 |
| Excess kurtosis | 11.187 | 14.666 |

| Validation statistic, 2023–2024 | SPY | Simulation median | Central 95% of simulations |
| --- | ---: | ---: | ---: |
| Annualized volatility | 12.81% | 20.05% | 14.20% to 30.49% |
| Lag-1 correlation of absolute returns | 0.015 | 0.319 | 0.193 to 0.580 |
| Excess kurtosis | 0.753 | 4.128 | 1.532 to 41.370 |

Simulated volatility and lag-1 correlation of absolute returns come close to the calibration figures. Variation in noise activity gives positive excess kurtosis. All three historical validation statistics fall below their simulation intervals. The fitted model represents a more volatile market than the 2023–2024 sample.
