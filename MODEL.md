# Market model

The model asks how the side of the option dealers' gamma affects stock volatility. It has seven agent types, and the fundamentalists trade under leverage and expected-shortfall limits. The research question follows Buis et al. (2024). [Gamma Positioning and Market Quality](https://doi.org/10.1016/j.jedc.2024.104880)

## Preregistered hypotheses

The hypotheses, tests and seeds below are fixed before the confirmatory runs. Changes made to the model after the original confirmatory run are listed in [Deviations from the preregistration](#deviations-from-the-preregistration). The metric is the annualized realized volatility of the public price over the 1,200 sessions after a 200-session burn-in. Every configuration has 40 replications. The Holm correction at $\alpha = 0.05$ covers the three primary p-values. `task hypotheses` runs the tests and writes `data/local/model/hypotheses.json`.

| | Hypothesis | Primary test | Effect size | Seeds |
| --- | --- | --- | --- | --- |
| H1 | Volatility is higher when all dealers are short gamma than when all are long. | One-sided paired t-test | Mean paired difference, 95% t interval, Cohen's $d_z$ | 7000-7039, paired |
| H2 | Volatility falls as the share of long dealers rises (0, 0.25, 0.5, 0.75, 1). | Exact one-sided binomial test that more than half of the per-seed Spearman correlations are negative | Share of negative correlations with Clopper-Pearson 95% interval; median Spearman $\rho$ | 7000-7039, the same paths at every share |
| H3 | Excess kurtosis is higher when all dealers are short gamma than when all are long. | One-sided Mann-Whitney U | Hodges-Lehmann shift with a bootstrap 95% interval (5,000 draws) | 7100-7139 short, 7200-7239 long |

Diagnostics outside the correction: Shapiro-Wilk on the H1 differences and a one-sided Wilcoxon signed-rank test as a robustness check. Sensitivity: the H1 effect at 0.5, 1, 2, 3 and 4 option units per dealer, on the same 40 seed pairs.

A result against the stated direction is reported as a result. The hypotheses do not change after the runs.

## Deviations from the preregistration

The original confirmatory run used the model at commit `1e0fd63`. Code review then led to these changes before the rerun:

1. Crossing maker quotes trade at the close (`exchange.uncross_book`). After these trades, the public price is the mid of the remaining touch when both sides have quotes, and the clearing reference price $P_t$ otherwise.
2. Each dealer keeps one expiry schedule at every long fraction, and the long positions are spread across that fixed schedule (`agents.dealers`). Before, the long dealers came first and expiries were staggered within each side.
3. The fit was repeated on the changed model: $\sigma_{\text{flow}}$ 7 → 6 shares, $T_c$ 2.5 → 2.25 shares, loss $4.4 \cdot 10^{-4}$ → $3.29 \cdot 10^{-3}$.
4. The SPY import checks every date against the NYSE Arca calendar instead of the number of sessions per year. The input data and their checksums are unchanged.

The hypotheses, primary tests, effect sizes, metric, burn-in, analysis window, Holm correction and seed ranges (7000-7039, 7100-7139, 7200-7239) did not change. Neither did the decisions: H1 and H2 reject H0, H3 does not. [Hypotheses](#hypotheses-task-hypotheses) reports both runs.

## Agents

The baseline, `baseline_config()` in `src/dealer_gamma/market_model.py`, has 340 agents. Every type holds at least 10% of them.

| Type | Count | Rule | What it sees |
| --- | ---: | --- | --- |
| Kirman crowd | 100 | Holds $+T_c$ shares when optimistic and $-T_c$ when pessimistic. Switches at rate $\varepsilon + h x_{\text{other}}$, where $x_{\text{other}}$ is the share on the other side, simulated exactly (Gillespie) between sessions. | Its own state, the previous close's optimist share, $T_c$ |
| Fundamentalist | 40 | Order $a_i(\hat V_i - p)$, clipped so the position stays within the limits: $E \times \min(\text{leverage}, \text{ES budget} / \text{ES}) / p$ on each side, with equity $E$, and a short limit. | $p$, past returns, volatility, its private estimate $\hat V_i = V^* + \eta_i$, $\eta_i \sim N(0, 1)$ in dollars, and both sides' ES |
| Chartist | 40 | Order $b \mathrm{sign}(p_{t-1} - p_{t-1-\tau})$, $\tau = 5$. | $p$ and past returns |
| Noise trader | 40 | Order $z \sigma_{\text{flow}} / \sqrt{40}$, $z \sim N(0, 1)$. | $\sigma_{\text{flow}}$ |
| Option dealer | 40 | Holds $n$ calls on his own contract and the stock position $-n \Delta$. Calls are priced and hedged with Leland's volatility $\sigma^2 (1 \pm Le)$. | $p$, volatility, his contract |
| Market maker | 40 | Quotes $m - s/2 - \lambda I$ and $m + s/2 - \lambda I$ around the reference price $m$. Withdraws a side at the inventory limit. | The reference price and his own inventory |
| HFT | 40 | Quotes like a market maker with a narrower spread and a tighter limit. Cancels both sides when the last session's net flow exceeded the market makers' depth at the touch. | The reference price, the market makers' touch and the net flow of the session that just closed |

No view holds another agent, the order book, other agents' orders or the fundamental value $V^*$. Views are frozen and history reaches them as a copied tuple. Each agent draws from its own random stream, seeded by its unique key. News and crowd switching have their own streams. Removing noise traders leaves both paths the same for a given seed.

A scheduled sale (`with_shock`) is an external order, not an agent.

## Session

All decisions of a session use the snapshot of the previous close, so they are simultaneous.

1. News moves the log fundamental value by the drift plus $N(0, 0.0059^2)$.
2. Expiring dealer contracts settle at $p$ and roll into new 30-session at-the-money calls. Each dealer's first expiry follows its index in the group. Changing the share of long positions keeps the expiry dates fixed.
3. Takers send orders. Each dealer sends his hedge curve $D_j(S) = -n_j \Delta_j(S) - \text{shares}_j$, fixed from the snapshot.
4. The exchange solves for the clearing price at which the curves, the other orders and the impact rule agree:
   $\log S = \log P_{t-1} + \lambda R(Q(S))$, where $Q$ is the net order and $R(Q) = Q - \mathrm{clip}(Q, -\text{bid depth}, \text{ask depth})$ is what the standing book cannot absorb. The map is continuous: the book is the one set at the previous close, $R$ is piecewise linear, delta is continuous with at least one session to expiry, and the impact rule is continuous. The search starts at $P_{t-1}$ and moves the way the net order pushes the price, keeping the first sign change; bisection then runs to $10^{-12}$ in logs. The executed price must match the solution to $10^{-9}$, or the run stops.
   When $\lambda \sum_{\text{short}} \lvert n_j \rvert \varphi(0) / (\sigma_j \sqrt{\tau_j}) < 1$ the excess is strictly increasing and the root unique. Otherwise several roots are possible: the price stops at the first one on its way, and when that branch vanishes it jumps, as expected beyond $g_{\text{crit}}$. Each record marks whether the session was certified unique.
5. Execution at that price, trade by trade: opposite orders cross at $p$ for $\min(B, A)$ shares, pro rata. The net remainder walks the standing quotes, best price first; equal prices fill pro rata by size. The clearing account takes what is left at $P_t = P_{t-1} e^{\lambda R}$, with $\lambda = 0.001$ per share in logs. Takers pay 0.10% of notional; makers pay no fee.
6. The crowd switches by Gillespie until the next session. Makers quote around $P_t$ from their new inventories, then the HFTs quote. When the best bid exceeds the best ask, the exchange matches the two levels at their midpoint. Quotes at the same price fill in proportion to size. The exchange retains the unfilled sizes for the next session. The public price $p_t$ is the mid of the remaining touch, or $P_t$ when a side is empty.

The CSV records the reference price, best bid and ask, mid, public price, last trade price and taker VWAP. `maker_crossed_volume` records the volume matched between makers at the close. The ATM bid and ask columns quote a new 30-session call struck at $p_t$. `dealer_feedback_gain` is $-\lambda p \sum_j n_j \Gamma_j$, the local gain of the hedge-to-impact loop under full impact. $g_{\text{crit}}$ belongs to the reference equation only.

`hedge_timing="previous_close"` keeps the earlier mechanism for comparison: dealers hedge at $p_{t-1}$, one session late.

## Parameters

| Parameter | Value | Source |
| --- | --- | --- |
| Noise flow $\sigma_{\text{flow}}$, crowd position $T_c$ | see `calibrated_parameters.json` | Fitted |
| Drift, rate, initial volatility | SPY and DGS3MO, 2018-2022 | Data |
| News std of $V^*$ | 0.0059 per day | Reference A, $\sigma_\eta$ |
| Kirman $N$, $\varepsilon$, $h$ | 100, 0.0005, 0.8 ($\alpha = N \varepsilon / h = 0.0625$) | Reference A |
| Impact $\lambda$ | 0.001 per share, in logs | Assumed |
| Fundamentalist $\sum a$, $a_i$ | 5 shares per dollar ($G = p \lambda \sum a \approx 0.5$), $a_i$ uniform on [0.0625, 0.1875] | Assumed |
| Fundamentalist capital, leverage, short limit, ES budget | 2,500 dollars, 1, 15 shares, 2% of equity at 97.5% | Assumed |
| Chartist $\sum b$, $\tau$ | 1 share, 5 sessions | Assumed |
| Dealers | $40 \times 1$ call, 30-session staggered expiries | Assumed |
| Market makers | depth 4 shares (0.1 each), inventory 24 (0.6 each), $s/2 = 0.03$ dollars, $\sum \lambda = 0.05$ dollars per share | Assumed |
| HFT | depth 2 shares (0.05 each), inventory 8 (0.2 each), $s/2 = 0.01$ dollars, cancel at $1 \times$ MM touch depth | Assumed |
| Trade cost $\kappa$ | 0.10% | Assumed |

## Deviations from the reference models

- The crowd switches in continuous time between sessions. A daily Bernoulli switch with probability $1 - e^{-\text{rate}}$ spent 0.4% of time at the extremes against the 92% of $\mathrm{Beta}(\alpha, \alpha)$; Gillespie gives 92.4%.
- The crowd starts from its stationary law, $x_0 \sim \mathrm{Beta}(\alpha, \alpha)$. With $\varepsilon = 0.0005$, $e^{-2 \varepsilon \cdot 200} \approx 0.82$ of an initial deviation would survive the burn-in. `task check` tests the optimist count at session 200 against the chain's exact stationary law with a Kolmogorov-Smirnov test.
- Impact is linear in logs, not in prices.
- The news standard deviation is the one of reference A. With SPY's daily volatility (0.0136) and fundamentalists closing 20% of the gap per session, returns had a strongly positive lag-1 correlation.
- The option rate is the mean DGS3MO rate, used as a continuous rate.

## Reference experiments

`reference_models.py` runs two reference experiments under their own assumptions:

- Reference A: the Kirman market by Gillespie, the time spent near an extreme and the response of kurtosis and clustering to herding.
- Reference B: the dealer's hedging fixed point solved by bisection on paired runs with and without the dealer.

`task check` reports both, with the published reference numbers alongside.

## Pilot: hedging one session late

The pilot used an earlier model with hedging at $p_{t-1}$. The results below record that pilot. The hypothesis tests use separate seeds.

| Estimate | Parameters | Units per dealer | Seeds | Aggregation | Value |
| --- | --- | ---: | --- | --- | --- |
| H1, short $-$ long volatility | pilot ($\sigma_{\text{flow}}$ 3, $T_c$ 3) | 1 | 3000-3039 | mean paired difference, t 95% CI | -0.0178 [-0.0311, -0.0044], one-sided $p = 0.995$ |
| H2, negative Spearman $\rho$ | pilot | 1 | 3000-3039 | count of 40, exact binomial | 3 of 40, one-sided $p \approx 1$ |
| H3, excess kurtosis short vs long | pilot | 1 | 4000-4039 vs 5000-5039 | Hodges-Lehmann, bootstrap 95% CI | 3.57 [-1.35, 20.4], one-sided $p = 0.077$ |
| Volatility, all short / all long / no dealers | pilot | 4 | 3000-3011 | mean of per-run volatility | 0.338 / 0.478 / 0.226 |
| Lag-1 return correlation, short / long / none | pilot | 4 | 3000-3011 | mean of per-run $\rho_1$ | +0.44 / -0.82 / -0.10 |

The pilot gives no support for H1 and H2 in their stated direction. The lagged market reverses the sign. A lagged hedge is an order proportional to last session's return: long gamma makes it contrarian, which overshoots and drives $\rho_1$ to $-0.82$; short gamma makes it momentum. The mean levels at 4 units differ by -0.14. The paired estimate at 1 unit is -0.018; the two use different book sizes and seed sets.

## Effect of the hedge lag

`task hypotheses -- --compare-timing` runs both mechanisms on seeds 3000-3039 with the current fitted parameters, the same book sizes and the same contract schedules. For each seed it computes the short-minus-long volatility spread under each mechanism. The table gives the mean spreads and their paired difference with a 95% t interval.

| Units per dealer | Spread, same session | Spread, previous close | Difference | Uncertified short sessions |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | +0.054 | -0.010 | +0.064 [0.043, 0.084] | 0.0% |
| 1 | +0.107 | -0.017 | +0.124 [0.104, 0.144] | 0.9% |
| 2 | +0.207 | -0.045 | +0.252 [0.232, 0.271] | 10.3% |
| 3 | +0.305 | -0.075 | +0.380 [0.342, 0.419] | 20.5% |
| 4 | +0.424 | -0.127 | +0.551 [0.507, 0.596] | 24.7% |

The short book has higher volatility at every book size with same-session hedging. With a one-session lag, it has lower volatility at every size.

## Calibration and validation

The fit uses daily SPY returns from 2018-2022 with the baseline (half the dealers long) and same-session hedging. For each grid candidate, it averages annualized volatility and the lag-1 correlation of absolute returns over seeds 1100-1105. It minimizes the squared relative volatility error plus the squared correlation error. The grids are $\sigma_{\text{flow}} \in \lbrace 1, 2, 3, 4, 6, 8, 11, 15 \rbrace$ and $T_c \in \lbrace 0.5, 1, 1.5, 2, 2.5, 3, 4, 5 \rbrace$; the search then tests midpoints next to the best coarse candidate. `calibrated_parameters.json` records the estimates, the grids, whether the best value lies on a grid edge, the seeds and the input checksums.

Validation runs 40 separate seeds, 2100-2139, and keeps the first 502 returns after burn-in to match the 2023-2024 sample. A statistic matches when its historical value lies inside the central 95% of the simulated values. The Gaussian benchmark uses 40 samples of the same length, mean and variance. Kurtosis above 3 is descriptive only.

## Results

### Fit, 2018-2022

The search tested 72 candidates. The best values are $\sigma_{\text{flow}} = 6$ shares and $T_c = 2.25$ shares. Both are inside the grid. The loss is $3.29 \cdot 10^{-3}$. [Fitted parameters](calibrated_parameters.json)

| Statistic | SPY | Simulation mean, seeds 1100-1105 |
| --- | ---: | ---: |
| Annualized volatility (fitted) | 21.64% | 22.57% |
| $\rho_{1}(\lvert r \rvert)$ (fitted) | 0.384 | 0.346 |
| $\rho_{5}(\lvert r \rvert)$ | 0.345 | 0.156 |
| $\rho_{20}(\lvert r \rvert)$ | 0.191 | 0.111 |
| $\rho_1(r)$ | -0.158 | +0.073 |
| Kurtosis | 14.19 | 48.25 |
| Leverage $\mathrm{Corr}(r_t, \lvert r_{t+1} \rvert)$ | -0.122 | -0.035 |

### Validation, 2023-2024

Each run uses 502 returns. The Gaussian benchmark uses seeds 9100-9139.

| Statistic | SPY | Model median | Model 95% | Gaussian 95% |
| --- | ---: | ---: | ---: | ---: |
| Annualized volatility | 12.81% | 16.63% | 10.89% to 31.00% | 11.87% to 13.30% |
| $\rho_{1}(\lvert r \rvert)$ | 0.015 | 0.308 | 0.049 to 0.548 | -0.101 to 0.098 |
| $\rho_{5}(\lvert r \rvert)$ | 0.093 | 0.215 | -0.037 to 0.392 | -0.084 to 0.070 |
| $\rho_{20}(\lvert r \rvert)$ | 0.052 | 0.091 | -0.093 to 0.352 | -0.088 to 0.084 |
| $\rho_1(r)$ | 0.040 | -0.085 | -0.326 to 0.228 | -0.096 to 0.064 |
| Kurtosis | 3.75 | 8.69 | 4.56 to 56.44 | 2.61 to 3.37 |
| Leverage | -0.116 | 0.011 | -0.135 to 0.217 | -0.102 to 0.092 |

Five of seven statistics fall inside the model's range. The model overstates lag-1 clustering and kurtosis in 2023-2024.

### Reference and market checks, `task check`

The market checks use seeds 6000-6039. The checks matched their expected outcomes.

| Check | Result |
| --- | --- |
| Time near an extreme vs $\mathrm{Beta}(\alpha, \alpha)$ | within 6 points at every $h$ |
| Kurtosis and clustering rise with $h$, $\rho_1(r) \approx 0$ | holds; $h = 0$ gives kurtosis 3.13 |
| No leverage effect in the symmetric crowd | 0.022 [-0.019, 0.062], 12 seeds |
| Dealer volatility ratio on paired paths | 1.26, 1.64, 2.21, 3.22 / 0.66, 0.48, 0.32 against 1.27, 1.59, 2.13, 3.60 / 0.66, 0.48, 0.31 |
| Stylized facts of the baseline | kurtosis 31.6, $\rho_1(r)$ -0.037, $\rho_{1}(\lvert r \rvert)$ 0.361, $\rho_{5}(\lvert r \rvert)$ 0.212 |
| Crowd at the end of burn-in vs the chain's exact stationary law | KS 0.135 < 0.215 |
| Dealers against no dealers, median volatility ratio | all short 1.33, all long 0.78 |
| Hedge lag, short $-$ long spread | same session +0.121, previous close -0.023, difference +0.145 [+0.115, +0.174] |
| Clearing fixed point in the session | largest residual $1.4 \cdot 10^{-12}$. The solver certified uniqueness in 98.9% of all-short sessions |
| One common expiry against staggered, all short | 1.05 [1.02, 1.08] times the volatility |
| Leverage effect in the full market (estimate) | -0.036 [-0.063, -0.008] |
| 99% historical VaR, 250-session window (Kupiec) | Model 1.59% breaches ($p \approx 1.3 \cdot 10^{-26}$). SPY 1.88% ($p = 0.012$). Kupiec rejects both |
| Sessions with an empty side of the book | 6.5% |

The burn-in check first compared the crowd with $\mathrm{Beta}(\alpha, \alpha)$ and failed (KS 0.5). Beta is the continuum limit; the chain of 100 traders has atoms at 0 and 100 (36.5% each). The check now uses the chain's exact stationary law from detailed balance.

### Hypotheses, `task hypotheses`

#### Original confirmatory run

Recorded at commit `1e0fd63`. A rerun at that commit with its `calibrated_parameters.json` reproduces every figure below except the H1 effect at two calls per dealer: the rerun gives +0.19446, which rounds to +0.194, not the recorded +0.195. The figures stay as recorded. The current code gives the rerun in the next subsection.

Confirmatory seeds as preregistered; one calibration, one call per dealer.

| | Estimate | Test | $p$ | Holm $p$ | Decision |
| --- | --- | --- | ---: | ---: | --- |
| H1 | Short $-$ long volatility +0.107 [+0.092, +0.122]; $d_z = 2.31$; means 0.319 and 0.212 | paired t, one-sided | $1.1 \cdot 10^{-17}$ | $3.3 \cdot 10^{-17}$ | reject H0 |
| H2 | 38 of 40 seeds negative, share 0.95 [0.83, 0.99]; median $\rho = -1$ | exact binomial, one-sided | $7.5 \cdot 10^{-10}$ | $1.5 \cdot 10^{-9}$ | reject H0 |
| H3 | Hodges-Lehmann -0.01 [-2.86, 11.69]; median excess kurtosis 10.3 and 9.3 | Mann-Whitney U, one-sided | 0.50 | 0.50 | keep H0 |

H1 differences are not normal (Shapiro-Wilk $p = 2.3 \cdot 10^{-4}$); the Wilcoxon test agrees with the t-test ($p = 4.5 \cdot 10^{-12}$). Mean volatility falls with the long share: 0.319, 0.290, 0.263, 0.240, 0.212.

| Calls per dealer | 0.5 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H1 effect, short $-$ long | +0.055 | +0.107 | +0.195 | +0.287 | +0.409 |
| 95% CI | [+0.044, +0.065] | [+0.092, +0.122] | [+0.174, +0.215] | [+0.261, +0.313] | [+0.381, +0.436] |

The sign and significance survive at every book size, and the effect grows roughly linearly with it.

#### Rerun on the updated simulator

These are reruns on the updated simulator with the preregistered tests and seeds. Each dealer holds one call. All dealer fractions use the same expiry schedule.

| | Estimate | Test | $p$ | Holm $p$ | Decision |
| --- | --- | --- | ---: | ---: | --- |
| H1 | Short $-$ long volatility +0.1055 [0.0913, 0.1197], $d_z = 2.38$, means 0.292 and 0.187 | paired t, one-sided | $3.89 \cdot 10^{-18}$ | $1.17 \cdot 10^{-17}$ | reject H0 |
| H2 | 38 of 40 seeds negative, share 0.95 [0.83, 0.99], median $\rho = -1$ | exact binomial, one-sided | $7.47 \cdot 10^{-10}$ | $1.49 \cdot 10^{-9}$ | reject H0 |
| H3 | Hodges-Lehmann -0.21 [-2.98, 6.85], median excess kurtosis 10.12 and 9.30 | Mann-Whitney U, one-sided | 0.529 | 0.529 | fail to reject H0 |

The Shapiro-Wilk test rejects normality for the H1 differences ($p = 4.03 \cdot 10^{-5}$). The Wilcoxon test agrees with the t-test ($p = 4.55 \cdot 10^{-12}$). Mean volatility falls as the long share rises from 0 to 1 in steps of 0.25, with means of 0.292, 0.263, 0.232, 0.194 and 0.187.

| Calls per dealer | 0.5 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H1 effect, short $-$ long | +0.0718 | +0.1055 | +0.1987 | +0.2978 | +0.4216 |
| 95% CI | [0.0522, 0.0913] | [0.0913, 0.1197] | [0.1820, 0.2154] | [0.2714, 0.3241] | [0.4024, 0.4409] |

The spread is positive at all five book sizes and grows with the number of calls per dealer.

### Model limitations

- The fit overstates tail weight. Kurtosis is 48.25 in the model and 14.19 in SPY. Volatility clustering decays faster in the model.
- The fit gives a positive lag-1 return correlation of +0.073. The 40-seed market check gives -0.037. SPY gives -0.158 for the calibration period.
- The H3 confidence interval spans positive and negative shifts in excess kurtosis.
- Its leverage effect is weaker than SPY's.
