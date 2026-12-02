# Market model

The model asks how the side of the option dealers' gamma affects stock volatility. It has seven agent types, and the fundamentalists trade under leverage and expected-shortfall limits. The research question follows Buis et al. (2024). [Gamma Positioning and Market Quality](https://doi.org/10.1016/j.jedc.2024.104880)

## Preregistered hypotheses

The hypotheses, tests and seeds below are fixed before the confirmatory runs. The metric of a run is the annualized realized volatility of the public price, over the 1,200 sessions after a 200-session burn-in. Every configuration has 40 replications. The Holm correction at $\alpha = 0.05$ covers the three primary p-values. `task hypotheses` runs everything in this section and writes `data/local/model/hypotheses.json`.

| | Hypothesis | Primary test | Effect size | Seeds |
| --- | --- | --- | --- | --- |
| H1 | Volatility is higher when all dealers are short gamma than when all are long. | One-sided paired t-test | Mean paired difference, 95% t interval, Cohen's $d_z$ | 7000-7039, paired |
| H2 | Volatility falls as the share of long dealers rises (0, 0.25, 0.5, 0.75, 1). | Exact one-sided binomial test that more than half of the per-seed Spearman correlations are negative | Share of negative correlations with Clopper-Pearson 95% interval; median Spearman $\rho$ | 7000-7039, the same paths at every share |
| H3 | Excess kurtosis is higher when all dealers are short gamma than when all are long. | One-sided Mann-Whitney U | Hodges-Lehmann shift with a bootstrap 95% interval (5,000 draws) | 7100-7139 short, 7200-7239 long |

Diagnostics outside the correction: Shapiro-Wilk on the H1 differences and a one-sided Wilcoxon signed-rank test as a robustness check. Sensitivity: the H1 effect at 0.5, 1, 2, 3 and 4 option units per dealer, on the same 40 seed pairs.

A result against the stated direction is reported as a result. The hypotheses do not change after the runs.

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

No view holds another agent, the order book, other agents' orders or the fundamental value $V^*$. Views are frozen and history reaches them as a copied tuple. Each agent draws from its own random stream, seeded by its unique key. Tests check the view fields, that a saved view stays unchanged, that permuting agents leaves a run unchanged, and that one agent's extra draws leave the others' streams alone.

A scheduled sale (`with_shock`) is an external order, not an agent.

## Session

All decisions of a session use the snapshot of the previous close, so they are simultaneous.

1. News moves the log fundamental value by the drift plus $N(0, 0.0059^2)$.
2. Expiring dealer contracts settle at $p$ and roll into new 30-session at-the-money calls. Expiries are staggered across dealers.
3. Takers send orders. Each dealer sends his hedge curve $D_j(S) = -n_j \Delta_j(S) - \text{shares}_j$, fixed from the snapshot.
4. The exchange solves for the clearing price at which the curves, the other orders and the impact rule agree:
   $\log S = \log P_{t-1} + \lambda R(Q(S))$, where $Q$ is the net order and $R(Q) = Q - \mathrm{clip}(Q, -\text{bid depth}, \text{ask depth})$ is what the standing book cannot absorb. The map is continuous: the book is the one set at the previous close, $R$ is piecewise linear, delta is continuous with at least one session to expiry, and the impact rule is continuous. The search starts at $P_{t-1}$ and moves the way the net order pushes the price, keeping the first sign change; bisection then runs to $10^{-12}$ in logs. The executed price must match the solution to $10^{-9}$, or the run stops.
   When $\lambda \sum_{\text{short}} \lvert n_j \rvert \varphi(0) / (\sigma_j \sqrt{\tau_j}) < 1$ the excess is strictly increasing and the root unique. Otherwise several roots are possible: the price stops at the first one on its way, and when that branch vanishes it jumps, as expected beyond $g_{\text{crit}}$. Each record marks whether the session was certified unique.
5. Execution at that price, trade by trade: opposite orders cross at $p$ for $\min(B, A)$ shares, pro rata. The net remainder walks the standing quotes, best price first; equal prices fill pro rata by size. The clearing account takes what is left at $P_t = P_{t-1} e^{\lambda R}$, with $\lambda = 0.001$ per share in logs. Takers pay 0.10% of notional; makers pay no fee.
6. The crowd switches by Gillespie until the next session. Makers quote around $P_t$ from their new inventories, then the HFTs quote. The public price $p_t$ is the mid of the touch, or $P_t$ when a side is empty.

The CSV keeps the reference price, best bid and ask, mid, public price, last trade price and taker VWAP apart. The ATM bid and ask columns quote a new 30-session call struck at $p_t$. `dealer_feedback_gain` is $-\lambda p \sum_j n_j \Gamma_j$, the local gain of the hedge-to-impact loop under full impact. $g_{\text{crit}}$ belongs to the reference equation only.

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

Before the clearing price was solved with the hedge curves, dealers hedged at $p_{t-1}$. Every figure below comes from that lagged market and from the seeds listed. None of these seeds is reused in the confirmatory tests.

| Estimate | Parameters | Units per dealer | Seeds | Aggregation | Value |
| --- | --- | ---: | --- | --- | --- |
| H1, short $-$ long volatility | pilot ($\sigma_{\text{flow}}$ 3, $T_c$ 3) | 1 | 3000-3039 | mean paired difference, t 95% CI | -0.0178 [-0.0311, -0.0044], one-sided $p = 0.995$ |
| H2, negative Spearman $\rho$ | pilot | 1 | 3000-3039 | count of 40, exact binomial | 3 of 40, one-sided $p \approx 1$ |
| H3, excess kurtosis short vs long | pilot | 1 | 4000-4039 vs 5000-5039 | Hodges-Lehmann, bootstrap 95% CI | 3.57 [-1.35, 20.4], one-sided $p = 0.077$ |
| Volatility, all short / all long / no dealers | pilot | 4 | 3000-3011 | mean of per-run volatility | 0.338 / 0.478 / 0.226 |
| Lag-1 return correlation, short / long / none | pilot | 4 | 3000-3011 | mean of per-run $\rho_1$ | +0.44 / -0.82 / -0.10 |

The pilot gives no support for H1 and H2 in their stated direction. The lagged market reverses the sign. A lagged hedge is an order proportional to last session's return: long gamma makes it contrarian, which overshoots and drives $\rho_1$ to $-0.82$; short gamma makes it momentum. The mean levels at 4 units differ by -0.14. The paired estimate at 1 unit is -0.018; the two use different book sizes and seed sets.

## Effect of the hedge lag

`uv run --group analysis python -m dealer_gamma.hypotheses --compare-timing` runs both mechanisms on seeds 3000-3039, with the lagged market's calibration ($\sigma_{\text{flow}}$ 5, $T_c$ 2.5), the same book sizes and the same contract schedules. For each seed it takes the short-minus-long volatility spread under each mechanism. The table gives the mean over seeds, and the difference of the spreads with a paired t 95% interval.

| Units per dealer | Spread, same session | Spread, previous close | Difference | Uncertified short sessions |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | +0.049 | -0.010 | +0.058 [+0.040, +0.076] | 0.0% |
| 1 | +0.100 | -0.018 | +0.118 [+0.097, +0.139] | 2.4% |
| 2 | +0.192 | -0.047 | +0.239 [+0.217, +0.260] | 15.8% |
| 3 | +0.312 | -0.082 | +0.393 [+0.355, +0.431] | 22.4% |
| 4 | +0.424 | -0.140 | +0.564 [+0.519, +0.610] | 26.6% |

Hedging at the session's own price restores the reference sign. A one-session lag reverses it at every book size.

## Calibration and validation

The fit uses daily SPY returns from 2018-2022 with the baseline (half the dealers long) and same-session hedging. For each grid candidate, it averages annualized volatility and the lag-1 correlation of absolute returns over seeds 1100-1105. It minimizes the squared relative volatility error plus the squared correlation error. The grids are $\sigma_{\text{flow}} \in \lbrace 1, 2, 3, 4, 6, 8, 11, 15 \rbrace$ and $T_c \in \lbrace 0.5, 1, 1.5, 2, 2.5, 3, 4, 5 \rbrace$; the search then tests midpoints next to the best coarse candidate. `calibrated_parameters.json` records the estimates, the grids, whether the best value lies on a grid edge, the seeds and the input checksums.

Validation runs 40 fresh seeds, 2100-2139, and keeps the first 502 returns after burn-in to match the 2023-2024 sample. A statistic matches when its historical value lies inside the central 95% of the simulated values. A Gaussian sample of the same length, mean and variance, 40 times, gives the benchmark interval. Kurtosis above 3 is descriptive only.

## Results

### Fit, 2018-2022

The search tested 72 candidates. The best values are $\sigma_{\text{flow}} = 7$ shares and $T_c = 2.5$ shares, both inside the grid; the loss is $4.4 \cdot 10^{-4}$. [Fitted parameters](calibrated_parameters.json)

| Statistic | SPY | Simulation mean, seeds 1100-1105 |
| --- | ---: | ---: |
| Annualized volatility (fitted) | 21.64% | 21.97% |
| $\rho_{1}(\lvert r \rvert)$ (fitted) | 0.384 | 0.369 |
| $\rho_{5}(\lvert r \rvert)$ | 0.345 | 0.148 |
| $\rho_{20}(\lvert r \rvert)$ | 0.191 | 0.106 |
| $\rho_1(r)$ | -0.158 | +0.094 |
| Kurtosis | 14.19 | 56.49 |
| Leverage $\mathrm{Corr}(r_t, \lvert r_{t+1} \rvert)$ | -0.122 | -0.094 |

### Validation, 2023-2024

Forty fresh seeds (2100-2139), 502 returns each; a Gaussian sample of the same length, mean and variance gives the benchmark (seeds 9100-9139).

| Statistic | SPY | Model median | Model 95% | Gaussian 95% |
| --- | ---: | ---: | ---: | ---: |
| Annualized volatility | 12.81% | 20.06% | 12.5% to 46.1% | 11.9% to 13.3% |
| $\rho_{1}(\lvert r \rvert)$ | 0.015 | 0.325 | 0.079 to 0.610 | -0.101 to 0.098 |
| $\rho_{5}(\lvert r \rvert)$ | 0.093 | 0.212 | -0.031 to 0.400 | -0.084 to 0.070 |
| $\rho_{20}(\lvert r \rvert)$ | 0.052 | 0.071 | -0.062 to 0.334 | -0.088 to 0.084 |
| $\rho_1(r)$ | 0.040 | -0.108 | -0.302 to 0.581 | -0.096 to 0.064 |
| Kurtosis | 3.75 | 8.74 | 4.70 to 87.0 | 2.61 to 3.37 |
| Leverage | -0.116 | -0.010 | -0.236 to 0.180 | -0.102 to 0.092 |

Five of seven statistics fall inside the model's range. $\rho_1(\lvert r \rvert)$ and kurtosis fall below it: the 2023-2024 market is calmer than the fitted one. Kurtosis above 3 is descriptive only; both SPY and the model have it.

### Reference and market checks, `task check`

Seeds 6000-6039 unless stated. Every check passed.

| Check | Result |
| --- | --- |
| Time near an extreme vs $\mathrm{Beta}(\alpha, \alpha)$ | within 6 points at every $h$ |
| Kurtosis and clustering rise with $h$, $\rho_1(r) \approx 0$ | holds; $h = 0$ gives kurtosis 3.13 |
| No leverage effect in the symmetric crowd | 0.022 [-0.019, 0.062], 12 seeds |
| Dealer volatility ratio on paired paths | 1.26, 1.64, 2.21, 3.22 / 0.66, 0.48, 0.32 against 1.27, 1.59, 2.13, 3.60 / 0.66, 0.48, 0.31 |
| Stylized facts of the baseline | kurtosis 29.8, $\rho_1(r)$ -0.03, $\rho_{1}(\lvert r \rvert)$ 0.37, $\rho_{5}(\lvert r \rvert)$ 0.20 |
| Crowd at the end of burn-in vs the chain's exact stationary law | KS 0.135 < 0.215 |
| Dealers against no dealers, median volatility ratio | all short 1.30, all long 0.80 |
| Hedge lag, short $-$ long spread | same session +0.122, previous close -0.026, difference +0.148 [+0.113, +0.183] |
| Clearing fixed point in the session | largest residual $1.3 \cdot 10^{-12}$; 0.7% of all-short sessions not certified unique |
| One common expiry against staggered, all short | 1.04 [1.02, 1.06] times the volatility |
| Leverage effect in the full market (estimate) | -0.042 [-0.066, -0.018] |
| 99% historical VaR, 250-session window (Kupiec) | model 1.55% breaches, $p \approx 3 \cdot 10^{-23}$; SPY 1.88%, $p = 0.012$; both fail, as heavy tails predict |
| Sessions with an empty side of the book | 8.1% |

The burn-in check first compared the crowd with $\mathrm{Beta}(\alpha, \alpha)$ and failed (KS 0.5). Beta is the continuum limit; the chain of 100 traders has atoms at 0 and 100 (36.5% each). The check now uses the chain's exact stationary law from detailed balance.

### Hypotheses, `task hypotheses`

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

### What the model does not do

- It overstates tails (kurtosis 56 against 14 in the fit) and clustering decays faster than in SPY.
- It does not produce SPY's negative lag-1 return correlation in the fit, though it does in the 40-seed check (-0.03).
- Heavy tails do not depend on the dealers' side (H3); they come from the crowd.
- Its leverage effect is weaker than SPY's.
