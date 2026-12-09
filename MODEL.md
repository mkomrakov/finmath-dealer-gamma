# Market model

The model asks how the side of the option dealers' gamma affects stock volatility. The market has six groups. Option dealers delta-hedge with Leland's volatility. The research question follows Buis et al. (2024). [Gamma Positioning and Market Quality](https://doi.org/10.1016/j.jedc.2024.104880)

## Hypotheses

We fixed the hypotheses, tests and seeds below before the original runs. The updated model uses the same protocol and seeds. The metric is the annualized realized volatility of the price over the 1,200 sessions after a 200-session burn-in. Every configuration has 40 replications. The Holm correction at $\alpha = 0.05$ covers the three primary p-values. Section 9 of `research.ipynb` runs the tests and writes `data/local/model/hypotheses.json`.

| | Hypothesis | Primary test | Estimate | Seeds |
| --- | --- | --- | --- | --- |
| H1 | Volatility is higher when all dealers are short gamma than when all are long. | One-sided paired t-test | Mean paired difference, two-sided 95% t interval, Cohen's $d_z$ | 7000-7039, paired |
| H2 | Volatility falls as the share of long dealers rises over 0, 0.25, 0.5, 0.75 and 1. | One-sided Wilcoxon signed-rank test (alternative "less") on the per-seed Spearman $\rho$ between the long share and volatility; H0: $\rho$ is symmetric around 0 | Median $\rho$, descriptive | 7000-7039, the same paths at every share |
| H3 | Excess kurtosis is higher when all dealers are short gamma than when all are long. | One-sided Mann-Whitney U on two independent seed sets | Difference of median excess kurtosis with a 95% percentile bootstrap interval, 5,000 draws, each group resampled separately | 7100-7139 short, 7200-7239 long |

Rules for H2, fixed in advance:

- Spearman's $\rho$ ranks tied volatilities by their average rank.
- A seed whose five volatilities are all equal has no defined $\rho$ and counts as $\rho = 0$.
- Seeds with $\rho = 0$ are dropped from the Wilcoxon test (`zero_method="wilcox"`). The report gives the number of informative seeds.
- Ties among $\lvert \rho \rvert$ enter the variance of the normal approximation, which is set explicitly (`method="asymptotic"`, no continuity correction).
- If no seed is informative, the p-value is 1, so the Holm correction always receives three finite p-values.

Diagnostics outside the correction: Shapiro-Wilk on the H1 differences and a one-sided Wilcoxon signed-rank test on the same pairs. Sensitivity: the H1 effect at 0.5, 1, 2, 3 and 4 calls per dealer, on the same 40 seed pairs.

All scenarios with one seed share the news, the noise orders and the crowd's switching, because the run seed and a fixed stream index determine those paths. The dealers' books differ across those scenarios.

A result against the stated direction is reported as a result.

## Agents

The baseline represents 300 agents in six groups. Arrays hold dealer contracts and maker inventories. The Kirman crowd needs only the number of optimists, $n$.

| Type | Count | Rule |
| --- | ---: | --- |
| Kirman crowd | 100 | Targets $T_c(2n-N)$ shares and trades the difference from its current position. Gillespie's algorithm updates $n$ between sessions. |
| Fundamentalist | 40 | Sends $a_i(V^*-p)$ from the current fundamental value and the previous close. |
| Chartist | 40 | Sends $(b/40)\,\mathrm{sign}(\log p_{t-1}-\log p_{t-1-\tau_i})$. Ten traders use each of 2, 5, 10 and 20 sessions. A trader with too little history sends zero. |
| Noise trader | 40 | Sends one group order from $N(0,\sigma_\mathrm{flow}^2)$, the distribution of the sum of 40 independent orders with standard deviation $\sigma_\mathrm{flow}/\sqrt{40}$. |
| Option dealer | 40 | Holds $n_j$ calls and targets $-n_j\Delta_j(S)$ shares at Leland's volatility. |
| Market maker | 40 | Posts four levels on each side and unloads a fraction $u$ of its inventory before the close. |

The initial crowd count is a rounded draw from $N X$, where $X \sim \mathrm{Beta}(\alpha,\alpha)$. News, noise orders and crowd switching use separate random streams.

## Session

1. News moves the log fundamental value by its drift plus $N(0,0.0059^2)$. The initial value is $V^*_0=p_0 e^g$, with $g=0.1$.
2. Dealers roll expired calls into new 30-session at-the-money calls at $p_{t-1}$. Each dealer's index sets its first expiry. The dates stay fixed across the long fractions.
3. Takers send orders. Dealer $j$ sends a hedge curve $D_j(S)=-n_j\Delta_j(S)-\mathrm{shares}_j$. Delta uses Leland's volatility for the one-way cost $\kappa=0.1\%$.
4. The exchange finds the log session price $x=\log S$ where $x-m(Q(e^x))=0$. Here $Q$ is the fixed taker flow plus the dealer hedge orders. The function $m$ interpolates log prices on the cumulative depths of the book, starting at $(0,\log p_{t-1})$. It combines quotes at the same price and skips empty levels and nonpositive prices. Beyond the last quote, signed residual flow moves the log price at rate $\lambda$. An empty side starts that impact at $\log p_{t-1}$.
5. The net order takes the best quotes first, in maker order at equal prices. Each fill uses its quote price. The clearing account absorbs the signed residual $R$ and changes its position by $-R$. The exchange recomputes $S$ from the executed depth and $R$. The computed price must match the root to $10^{-9}$ in logs. The book's `vwap` is the volume-weighted price of its fills.
6. Each maker with inventory $I_i$ sends an order $-u I_i$ to the clearing account. The total unwind $U=-u\sum_i I_i$ moves the close to $p_t=S e^{\lambda U}$ and changes the clearing account's position by $-U$. The remaining inventory sets the maker's skew in the next session. Returns use $p_t$. The crowd switches before the next session.

The solver searches outward from the previous close in the direction of the initial price pressure. It takes the first sign change on a log-price grid with step $10^{-3}$, then bisects to $10^{-12}$. Two roots within one grid step can be missed. The search bound is the largest quote move in logs plus $\lambda (|Q_{\rm fixed}|+\sum_j (|n_j|+|\mathrm{shares}_j|))$ and one grid step. The uniqueness certificate uses the largest slope $L$ of $m$, including the first segment and $\lambda$. The excess is strictly increasing if $L\sum_{\rm short}|n_j|\varphi(0)/(\sigma_j\sqrt{\tau_j})<1$.

### Maker quotes

Each maker puts levels at $\mathrm{center}\pm(s/2+i\,\mathrm{tick})$ for $i=0,1,2,3$. The center is $p_{t-1}-\mathrm{clip}(\theta I,-0.9s/2,0.9s/2)$. Each side offers 0.1 shares in the proportions $500:800:1200:3000$. The limit cuts total displayed bids to at most $0.6-I$ and asks to at most $0.6+I$. Available size goes to the best levels first.

The limit is a safeguard at the unload fractions tested here. Before unloading, the absolute inventory in session $t$ is at most $(1-u)|I_{t-1}|+0.1$, with $I_{t-1}$ measured before the previous unload. Starting from zero gives a bound of $0.1/u$, or 0.2 shares at $u=0.5$ and 0.4 at $u=0.25$. The model tracks stock positions and the book VWAP.

## Parameters

| Parameter | Value | Source |
| --- | --- | --- |
| Noise flow $\sigma_{\text{flow}}$, crowd position $T_c$ | see `calibrated_parameters.json` | Fitted |
| Drift, rate, initial volatility | SPY and DGS3MO, 2018-2022 | Data |
| News std of $V^*$ | 0.0059 per day | Reference A, $\sigma_\eta$ |
| Kirman $N$, $\varepsilon$, $h$ | 100, 0.0005, 0.8 ($\alpha = N \varepsilon / h = 0.0625$) | Reference A |
| Impact $\lambda$ | 0.001 per share, in logs | Assumed |
| Fundamentalist $\sum a$, $a_i$ | 2.5 shares per dollar, $a_i$ evenly spaced on [0.03125, 0.09375] | Assumed, changed from 5 after the first check run |
| Chartist $\sum b$, $\tau$ | 1 share, 2, 5, 10 and 20 sessions | Assumed |
| Dealers | $40 \times 1$ call, 30-session staggered expiries | Assumed |
| Market makers | depth 4 shares (0.1 each), inventory 24 (0.6 each), $s/2 = 0.03$ dollars, $\theta = 2$ dollars per share each, shift capped at $0.9\,s/2$, tick 0.01 dollars | Assumed |
| Starting log gap $g$ and maker unload $u$ | 0.1 and 0.5 | Assumed |
| Trade cost $\kappa$ for Leland | 0.10% one way, $Le = 0.51$ at the 5% volatility floor | Assumed |

## Deviations from the reference models

- The crowd switches in continuous time between sessions (Gillespie). The initial count is a rounded draw from the stationary Beta approximation.
- Impact is linear in logs, not in prices.
- The news standard deviation is the one of reference A, not SPY's daily volatility (0.0136).
- The option rate is the mean DGS3MO rate, used as a continuous rate.

## Change after the first check run

The first full run used $\sum a = 5$, so the fundamentalists closed about half of a price gap per session. The market check then gave $\rho_1(r) = -0.252$ [-0.277, -0.228] over 40 seeds, against $-0.158$ for SPY, and failed the check $\lvert \rho_1(r) \rvert < 0.2$: next session's return was predictable from today's. Twelve seeds at $\sum a$ = 5, 2.5, 1 and 0.5 gave $\rho_1(r)$ = -0.244, -0.106, -0.032 and -0.007, with little change in the other facts. We set $\sum a = 2.5$, refitted, and reran validation, the checks and the hypothesis tests. The tests, seeds and decision rules did not change. The hypothesis tests of the first run had already finished: H1 and H2 rejected H0 (Holm $p$ = 1.9e-40 and 2.5e-10), H3 did not (median excess kurtosis 7.9 short and 13.9 long, Holm $p$ = 1.00). That second run gave Holm $p=2.44\cdot10^{-41}$ for H1, $2.54\cdot10^{-10}$ for H2 and 1 for H3. Its H1 spread was 0.0930 [0.0901, 0.0958]. [Earlier model and full results](https://github.com/mkomrakov/finmath-dealer-gamma/blob/df3521eaa88cc515aa58da4ec7671a339a523cbc/MODEL.md#results)


## Changes after the hypothesis runs

The updated market uses four price levels per maker, inventory unloading, four chartist horizons and a starting log gap. The grouped random streams draw different paths from the earlier per-agent streams. The new paths are still shared within each paired experiment. The model was refitted and H1-H3 were rerun with the original tests and seeds. The results below describe this rerun.

The two moments can give at most two independent local constraints. The fit uses both to estimate the noise scale and crowd position. We fix the starting gap at 0.1 and the unload fraction at 0.5. Adding the gap as a third fitted parameter would make the grid influence which value the search selects. [Hansen (1982)](https://larspeterhansen.org/lph_research/large-sample-properties-of-generalized-method-of-moments-estimators/)

### Pilot runs

The pilot uses seeds 4300-4311 and the earlier fitted parameters $\sigma_{\rm flow}=7$ and $T_c=3.5$. The table reports means and 95% intervals across 12 runs.

| Unload fraction | Annualized volatility | Lag-1 return correlation |
| ---: | ---: | ---: |
| 0.25 | 24.54% [21.25%, 27.84%] | -0.083 [-0.138, -0.028] |
| 0.50 | 25.49% [22.20%, 28.78%] | -0.078 [-0.132, -0.024] |
| 1.00 | 27.53% [24.24%, 30.82%] | -0.137 [-0.184, -0.089] |

At $u=0.5$ the mean daily kurtosis is 14.70 [12.83, 16.58] and the lag-5 autocorrelation of absolute returns is 0.342 [0.293, 0.391]. The mean drop in kurtosis from daily to 20-session returns is 10.71 [8.46, 12.96].

For each seed we run $g=0.1$ and $g=0$ on the same news, noise and crowd paths. The starting gap contributes $g-(\log p_t^{g}-\log p_t^0)$ to the difference between the two runs' gaps. Its absolute value first falls to $g/2$ or less in session 3 on all 12 seeds. A gap that shrinks by a factor of 0.8 each session reaches that threshold in session 4.

| Statistic after burn-in | Initial gap minus control, mean [95% interval] |
| --- | ---: |
| Annualized volatility | +0.25 pp [0.20, 0.30] |
| Kurtosis | +0.043 [-0.056, 0.142] |
| Lag-1 return correlation | -0.018 [-0.020, -0.015] |
| Lag-1 absolute return correlation | +0.002 [-0.002, 0.005] |
| Lag-5 absolute return correlation | -0.002 [-0.004, 0.000] |

## Reference experiments

`reference_models.py` runs two reference experiments under their own assumptions:

- Reference A: the Kirman market by Gillespie, the time spent near an extreme against $\mathrm{Beta}(\alpha, \alpha)$, with the limit 0 at $h = 0$, where $\alpha$ is infinite, and the response of kurtosis and clustering to herding.
- Reference B: the dealer's hedging fixed point $p = p_{\text{clear}} + g(\Delta(e^p, \tau) - \Delta_0)$ solved by bisection on paired runs with and without the dealer. The dealer holds a one-year call over 250 days. The fixed point is solved on days 1-249, where $\tau > 0$ and delta is continuous.

Section 8 of `research.ipynb` reports both, with the published reference numbers alongside.

## Calibration and validation

The fit uses daily SPY returns from 2018-2022 with the baseline (half the dealers long). For each grid candidate, it averages annualized volatility and the lag-1 correlation of absolute returns over seeds 1100-1105. It minimizes the squared relative volatility error plus the squared correlation error. The grids are $\sigma_{\text{flow}} \in \lbrace 1, 2, 3, 4, 6, 8, 11, 15 \rbrace$ and $T_c \in \lbrace 0.5, 1, 1.5, 2, 2.5, 3, 4, 5 \rbrace$; the search then tests midpoints next to the best coarse candidate. `calibrated_parameters.json` records the estimates, the grids, whether the best value lies on a grid edge, the seeds and the input checksums.

Validation runs 40 separate seeds, 2100-2139, and keeps the first 502 returns after burn-in to match the 2023-2024 sample. A statistic matches when its historical value lies inside the central 95% of the simulated values. The Gaussian benchmark uses 40 samples of the same length, mean and variance. Kurtosis above 3 is descriptive only.

## Results

### Fit, 2018-2022

The search tested 72 candidates. The best values are $\sigma_{\rm flow}=6$ shares and $T_c=3$ shares, both inside the grid. The loss is $1.05\cdot10^{-4}$. [Fitted parameters](calibrated_parameters.json)

| Statistic | SPY | Simulation mean, seeds 1100-1105 |
| --- | ---: | ---: |
| Annualized volatility (fitted) | 21.64% | 21.45% |
| $\rho_1(\lvert r \rvert)$ (fitted) | 0.384 | 0.389 |
| $\rho_5(\lvert r \rvert)$ | 0.345 | 0.330 |
| $\rho_{20}(\lvert r \rvert)$ | 0.191 | 0.208 |
| $\rho_1(r)$ | -0.158 | -0.084 |
| Kurtosis | 14.19 | 12.11 |
| Leverage $\mathrm{Corr}(r_t,\lvert r_{t+1}\rvert)$ | -0.122 | +0.028 |

### Validation, 2023-2024

Each run uses 502 returns. The Gaussian benchmark uses seeds 9100-9139.

| Statistic | SPY | Model median | Model 95% | Gaussian 95% |
| --- | ---: | ---: | ---: | ---: |
| Annualized volatility | 12.81% | 21.29% | 10.83% to 39.13% | 11.87% to 13.30% |
| $\rho_1(\lvert r\rvert)$ | 0.015 | 0.351 | 0.034 to 0.500 | -0.101 to 0.098 |
| $\rho_5(\lvert r\rvert)$ | 0.093 | 0.261 | 0.032 to 0.488 | -0.084 to 0.070 |
| $\rho_{20}(\lvert r\rvert)$ | 0.052 | 0.135 | -0.063 to 0.375 | -0.088 to 0.084 |
| $\rho_1(r)$ | 0.040 | -0.055 | -0.210 to 0.156 | -0.096 to 0.064 |
| Kurtosis | 3.75 | 9.57 | 4.24 to 27.11 | 2.61 to 3.37 |
| Leverage | -0.116 | +0.007 | -0.105 to 0.140 | -0.102 to 0.092 |

Four of seven distinct statistics fall inside the model's ranges. SPY's lag-1 absolute-return correlation, kurtosis and leverage correlation fall below their ranges.

### Reference and market checks

The market checks use seeds 6000-6039. All five required checks passed.

| Check | Result |
| --- | --- |
| Time near an extreme vs $\mathrm{Beta}(\alpha,\alpha)$ | Largest gap of 4.0 percentage points |
| Kurtosis and clustering rise with $h$, $\rho_1(r)\approx0$ | Kurtosis rises from 3.13 at $h=0$ to 20.0 at $h=1.6$ |
| Leverage in the symmetric reference crowd | +0.022 [-0.019, 0.062], 12 seeds |
| Dealer volatility ratios in the reference experiment | 1.26, 1.64, 2.22, 3.22 for short books and 0.66, 0.48, 0.32 for long books |
| Heavy tails, return autocorrelation and volatility clustering | Kurtosis 12.52, $\rho_1(r)=-0.072$ [-0.095, -0.050] and $\rho_5(\lvert r\rvert)=0.330$ [0.298, 0.362] |
| Aggregational Gaussianity | Mean kurtosis 12.57 daily and 4.15 at 20 sessions. Mean paired reduction in distance from 3 is 8.20 [6.98, 9.42] |
| Dealers against no dealers, median volatility ratio | All short 1.22, all long 0.83 |
| Clearing fixed point after execution | Largest log residual $2.06\cdot10^{-11}$. The solver certifies uniqueness in 78.2% of all-short sessions |
| Positions of all groups and the clearing account | Largest absolute total $3.15\cdot10^{-12}$ shares |
| Leverage in the full model | -0.017 [-0.033, -0.001]. The diagnostic passed, against its expected failure |

For aggregational Gaussianity we compare unbiased Pearson kurtosis for daily returns and returns summed over 60 nonoverlapping 20-session blocks per simulation. The mean paired difference $|K_1-3|-|K_{20}-3|$ must have a positive lower 95% confidence limit. The mean raw drop $K_1-K_{20}$ is 8.41 [7.19, 9.64]. For SPY we use the same complete blocks at both horizons. Its kurtosis goes from 14.32 to 10.15 in 2018-2022 and from 3.79 to 3.55 in 2023-2024. [Cont (2001)](https://doi.org/10.1080/713665670)

### Hypotheses

The rerun uses the original tests and seeds, with one call per dealer for H1-H3.

| | Estimate | Test | $p$ | Holm $p$ | Decision |
| --- | --- | --- | ---: | ---: | --- |
| H1 | Short $-$ long volatility +0.0886 [0.0862, 0.0910], $d_z=11.90$, means 0.280 and 0.191 | Paired t, one-sided | $3.89\cdot10^{-44}$ | $1.17\cdot10^{-43}$ | Reject H0 |
| H2 | 40 of 40 seeds negative, 40 informative, median $\rho=-1.00$ | Wilcoxon on Spearman $\rho$, one-sided | $1.27\cdot10^{-10}$ | $2.54\cdot10^{-10}$ | Reject H0 |
| H3 | Median excess kurtosis 6.20 and 10.18, difference -3.99 [-6.01, -2.03] | Mann-Whitney U, one-sided | 0.999995 | 0.999995 | Fail to reject H0 |

The Shapiro-Wilk test on the H1 differences gives $p=0.121$. The one-sided Wilcoxon test gives $p=9.09\cdot10^{-13}$. Mean volatility falls from 0.280 to 0.252, 0.228, 0.208 and 0.191 as the long share rises from 0 to 1 in steps of 0.25.

| Calls per dealer | 0.5 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H1 effect, short $-$ long | +0.0439 | +0.0886 | +0.1849 | +0.3067 | +0.4712 |
| 95% interval | [0.0427, 0.0452] | [0.0862, 0.0910] | [0.1807, 0.1891] | [0.3006, 0.3127] | [0.4603, 0.4820] |

### Summary

On the paired seeds, volatility falls as the share of long dealers rises. The spread between all-short and all-long books grows with the number of calls per dealer. The H3 test gives no support for higher kurtosis in short books. The market runs produce the four required stylized facts and a small negative leverage estimate. The model overstates clustering and kurtosis in the 2023-2024 holdout.
