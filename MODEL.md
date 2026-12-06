# Market model

The model asks how the side of the option dealers' gamma affects stock volatility. It puts six agent types in one market: a Kirman crowd, fundamentalists, chartists, noise traders, market makers and option dealers who delta-hedge with Leland's volatility. The research question follows Buis et al. (2024). [Gamma Positioning and Market Quality](https://doi.org/10.1016/j.jedc.2024.104880)

## Hypotheses

The hypotheses, tests and seeds below are fixed before the runs that test them. The metric is the annualized realized volatility of the price over the 1,200 sessions after a 200-session burn-in. Every configuration has 40 replications. The Holm correction at $\alpha = 0.05$ covers the three primary p-values. `task hypotheses` runs the tests and writes `data/local/model/hypotheses.json`.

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

All scenarios with one seed share the news, the noise orders and the crowd's switching, because those streams are seeded by the seed and the agent keys only. Only the dealers' book differs.

A result against the stated direction is reported as a result.

## Agents

The baseline has 300 agents. Every type holds at least 10% of them.

| Type | Count | Rule | What it uses |
| --- | ---: | --- | --- |
| Kirman crowd | 100 | Holds $+T_c$ shares when optimistic and $-T_c$ when pessimistic. Switches at rate $\varepsilon + h x_{\text{other}}$, where $x_{\text{other}}$ is the share on the other side, simulated exactly (Gillespie) between sessions. | Its own state and $T_c$ |
| Fundamentalist | 40 | Order $a_i(V^* - p)$. | $p$ and $V^*$ |
| Chartist | 40 | Order $b\,\mathrm{sign}(p_{t-1} - p_{t-1-\tau})$, $\tau = 5$. | Past returns |
| Noise trader | 40 | Order $z\,\sigma_{\text{flow}} / \sqrt{40}$, $z \sim N(0, 1)$. | $\sigma_{\text{flow}}$ |
| Option dealer | 40 | Holds $n$ calls on his own contract and hedges with $-n \Delta$ shares at Leland's volatility $\sigma \sqrt{1 \pm Le}$. | $p$, volatility, the rate, his contract |
| Market maker | 40 | Quotes $S - s/2 - \theta I$ and $S + s/2 - \theta I$ around the last price $S$, with the shift $\theta I$ capped at 90% of $s/2$, so bid $< S <$ ask. | The last price and his own inventory $I$ |

Every agent decides from the view of the previous close, so the decisions of a session are simultaneous. Each agent draws from its own random stream, seeded by the run seed and its key. News and crowd switching have their own streams.

## Session

1. News moves the log fundamental value by the drift plus $N(0, 0.0059^2)$.
2. A dealer whose call has expired opens a new 30-session at-the-money call at the previous close $p_{t-1}$. Each dealer's first expiry follows its index, so expiries are staggered, and the long positions are spread over that fixed schedule. Every contract has at least one session to expiry when the dealer hedges.
3. Takers send orders. Each dealer sends his hedge curve $D_j(S) = -n_j \Delta_j(S) - \text{shares}_j$, with $\Delta_j$ computed at Leland's volatility $\sigma_j$ for the one-way cost $\kappa = 0.1\%$.
4. The exchange solves for the price at which the curves, the other orders and the impact rule agree:
   $\log S = \log p_{t-1} + \lambda R(Q(S))$.
   - $Q$ is the net order.
   - $R(Q) = Q - \mathrm{clip}(Q, -\text{bid depth}, \text{ask depth})$ is what the book of the previous close cannot fill.
   - Because $\lvert \Delta \rvert \le 1$, the root lies within $\lambda$ times the largest possible $\lvert Q \rvert$ of $\log p_{t-1}$.
   - The search steps by $10^{-3}$ in logs from $\log p_{t-1}$ in the direction the net order pushes the price and checks the end of that interval last. Bisection on the first interval with a sign change then runs to $10^{-12}$. This is the first interval found on the grid: two roots closer than one step can be passed over.
   - When $\lambda \sum_{\text{short}} \lvert n_j \rvert \varphi(0) / (\sigma_j \sqrt{\tau_j}) < 1$, the excess is strictly increasing and the root is unique, so the record marks the session certified. This is the condition $g\,\max S\Gamma < 1$.
5. Execution:
   - Every taker gets his whole order.
   - The net order $Q$ walks the makers' book: best level first, equal levels in the order the quotes were posted.
   - The clearing account takes the residual $R$, so its position changes by $-R$.
   - The executed price must equal the root to $10^{-9}$ in logs, or the run stops.
6. The crowd switches by Gillespie until the next session, and the makers quote around $S$. The price of the session is $p_t = S$.

**One price.** All trades of a session settle at $S$, the makers' fills too. A maker's bid and ask are therefore levels of priority and size, not prices: they decide which maker fills first and how much of $Q$ the book absorbs before the price moves. A buy can fill entirely in the book at $S = p_{t-1}$ although the ask is above $p_{t-1}$. A limit order would trade at its own price; here one price per session keeps the accounting to positions, and the positions of all agents and the clearing account sum to zero. The model keeps no cash accounts.

The market maker's skew $\theta$ is in dollars per share of inventory, the impact $\lambda$ in log return per share: they are different coefficients.

A maker shows at most `size` on a side and only what keeps $\lvert I \rvert$ within his inventory limit: with 0.02 shares left to the limit his bid shows 0.02, and at the limit the side that would add to the inventory is withdrawn. When every maker on a side has withdrawn, the whole net order goes to clearing, as in a liquidity crisis.

## Parameters

| Parameter | Value | Source |
| --- | --- | --- |
| Noise flow $\sigma_{\text{flow}}$, crowd position $T_c$ | see `calibrated_parameters.json` | Fitted |
| Drift, rate, initial volatility | SPY and DGS3MO, 2018-2022 | Data |
| News std of $V^*$ | 0.0059 per day | Reference A, $\sigma_\eta$ |
| Kirman $N$, $\varepsilon$, $h$ | 100, 0.0005, 0.8 ($\alpha = N \varepsilon / h = 0.0625$) | Reference A |
| Impact $\lambda$ | 0.001 per share, in logs | Assumed |
| Fundamentalist $\sum a$, $a_i$ | 2.5 shares per dollar ($p \lambda \sum a \approx 0.25$ of a price gap closed per session), $a_i$ evenly spaced on [0.03125, 0.09375] | Assumed, changed from 5 after the first check run |
| Chartist $\sum b$, $\tau$ | 1 share, 5 sessions | Assumed |
| Dealers | $40 \times 1$ call, 30-session staggered expiries | Assumed |
| Market makers | depth 4 shares (0.1 each), inventory 24 (0.6 each), $s/2 = 0.03$ dollars, $\theta = 2$ dollars per share each, shift capped at $0.9\,s/2$ | Assumed |
| Trade cost $\kappa$ for Leland | 0.10% one way, $Le = 0.51$ at the 5% volatility floor | Assumed |

## Deviations from the reference models

- The crowd switches in continuous time between sessions (Gillespie). It starts from its stationary law, $x_0 \sim \mathrm{Beta}(\alpha, \alpha)$, so the 200-session burn-in does not have to wait for $e^{-2 \varepsilon t}$ to decay.
- Impact is linear in logs, not in prices.
- The news standard deviation is the one of reference A, not SPY's daily volatility (0.0136).
- The option rate is the mean DGS3MO rate, used as a continuous rate.

## Change after the first check run

The first full run used $\sum a = 5$, so the fundamentalists closed about half of a price gap per session. The market check then gave $\rho_1(r) = -0.252$ [-0.277, -0.228] over 40 seeds, against $-0.158$ for SPY, and failed the check $\lvert \rho_1(r) \rvert < 0.2$: next session's return was predictable from today's. Twelve seeds at $\sum a$ = 5, 2.5, 1 and 0.5 gave $\rho_1(r)$ = -0.244, -0.106, -0.032 and -0.007, with little change in the other facts. We set $\sum a = 2.5$, refitted, and reran validation, the checks and the hypothesis tests. The tests, seeds and decision rules did not change. The hypothesis tests of the first run had already finished: H1 and H2 rejected H0 (Holm $p$ = 1.9e-40 and 2.5e-10), H3 did not (median excess kurtosis 7.9 short and 13.9 long, Holm $p$ = 1.00). All results below come from the second run.

## Reference experiments

`reference_models.py` runs two reference experiments under their own assumptions:

- Reference A: the Kirman market by Gillespie, the time spent near an extreme against $\mathrm{Beta}(\alpha, \alpha)$, with the limit 0 at $h = 0$, where $\alpha$ is infinite, and the response of kurtosis and clustering to herding.
- Reference B: the dealer's hedging fixed point $p = p_{\text{clear}} + g(\Delta(e^p, \tau) - \Delta_0)$ solved by bisection on paired runs with and without the dealer. The dealer holds a one-year call over 250 days. The fixed point is solved on days 1-249, where $\tau > 0$ and delta is continuous.

`task check` reports both, with the published reference numbers alongside.

## Calibration and validation

The fit uses daily SPY returns from 2018-2022 with the baseline (half the dealers long). For each grid candidate, it averages annualized volatility and the lag-1 correlation of absolute returns over seeds 1100-1105. It minimizes the squared relative volatility error plus the squared correlation error. The grids are $\sigma_{\text{flow}} \in \lbrace 1, 2, 3, 4, 6, 8, 11, 15 \rbrace$ and $T_c \in \lbrace 0.5, 1, 1.5, 2, 2.5, 3, 4, 5 \rbrace$; the search then tests midpoints next to the best coarse candidate. `calibrated_parameters.json` records the estimates, the grids, whether the best value lies on a grid edge, the seeds and the input checksums.

Validation runs 40 separate seeds, 2100-2139, and keeps the first 502 returns after burn-in to match the 2023-2024 sample. A statistic matches when its historical value lies inside the central 95% of the simulated values. The Gaussian benchmark uses 40 samples of the same length, mean and variance. Kurtosis above 3 is descriptive only.

## Results

### Fit, 2018-2022

The search tested 72 candidates. The best values are $\sigma_{\text{flow}} = 7$ shares and $T_c = 3.5$ shares. Both are inside the grid. The loss is 0.00313. [Fitted parameters](calibrated_parameters.json)

| Statistic | SPY | Simulation mean, seeds 1100-1105 |
| --- | ---: | ---: |
| Annualized volatility (fitted) | 21.64% | 20.44% |
| $\rho_{1}(\lvert r \rvert)$ (fitted) | 0.384 | 0.376 |
| $\rho_{5}(\lvert r \rvert)$ | 0.345 | 0.320 |
| $\rho_{20}(\lvert r \rvert)$ | 0.191 | 0.213 |
| $\rho_1(r)$ | -0.158 | -0.088 |
| Kurtosis | 14.19 | 17.63 |
| Leverage $\mathrm{Corr}(r_t, \lvert r_{t+1} \rvert)$ | -0.122 | -0.001 |

### Validation, 2023-2024

Each run uses 502 returns. The Gaussian benchmark uses seeds 9100-9139.

| Statistic | SPY | Model median | Model 95% | Gaussian 95% |
| --- | ---: | ---: | ---: | ---: |
| Annualized volatility | 12.81% | 20.82% | 10.20% to 42.23% | 11.87% to 13.30% |
| $\rho_{1}(\lvert r \rvert)$ | 0.015 | 0.368 | 0.113 to 0.492 | -0.101 to 0.098 |
| $\rho_{5}(\lvert r \rvert)$ | 0.093 | 0.296 | -0.028 to 0.429 | -0.084 to 0.070 |
| $\rho_{20}(\lvert r \rvert)$ | 0.052 | 0.137 | -0.101 to 0.434 | -0.088 to 0.084 |
| $\rho_1(r)$ | 0.040 | -0.072 | -0.296 to 0.137 | -0.096 to 0.064 |
| Kurtosis | 3.75 | 13.52 | 6.68 to 28.94 | 2.61 to 3.37 |
| Leverage | -0.116 | 0.023 | -0.204 to 0.181 | -0.102 to 0.092 |

5 of 7 statistics fall inside the model's range. Outside: $\rho_{1}(\lvert r \rvert)$, Kurtosis.

### Reference and market checks, `task check`

The market checks use seeds 6000-6039. Unexpected outcomes: none.

| Check | Result |
| --- | --- |
| Time near an extreme vs $\mathrm{Beta}(\alpha, \alpha)$ | largest gap 4.0 points over $h \in \lbrace 0, 0.1, 0.2, 0.4, 0.8, 1.6 \rbrace$ |
| Kurtosis and clustering rise with $h$, $\rho_1(r) \approx 0$ | holds; $h = 0$ gives kurtosis 3.13, $h = 1.6$ gives 20.0 (reference 22.9) |
| No leverage effect in the symmetric crowd | 0.022 [-0.019, 0.062], 12 seeds |
| Dealer volatility ratio on paired paths, days 1-249 of 250, tau = 1 - t/250 > 0 | 1.26, 1.64, 2.22, 3.22 / 0.66, 0.48, 0.32 against 1.27, 1.59, 2.13, 3.60 / 0.66, 0.48, 0.31; largest residual 7.9e-12 |
| Stylized facts of the baseline | kurtosis 17.2, $\rho_1(r)$ -0.113, $\rho_{1}(\lvert r \rvert)$ 0.399, $\rho_{5}(\lvert r \rvert)$ 0.340, leverage -0.000 [-0.013, +0.013] |
| Dealers against no dealers, median volatility ratio | all short 1.21, all long 0.84 |
| Clearing fixed point after execution | largest residual 1.4e-12; 99.5% of all-short sessions certified unique |
| Positions of all agents and the clearing account | largest absolute total 3.4e-12 |

### Hypotheses, `task hypotheses`

One calibration, one call per dealer.

| | Estimate | Test | $p$ | Holm $p$ | Decision |
| --- | --- | --- | ---: | ---: | --- |
| H1 | Short $-$ long volatility +0.0930 [0.0901, 0.0958], $d_z = 10.36$, means 0.320 and 0.227 | paired t, one-sided | $8.12 \cdot 10^{-42}$ | $2.44 \cdot 10^{-41}$ | reject H0 |
| H2 | 40 of 40 seeds negative, 40 informative, median $\rho = -1.00$ | Wilcoxon on Spearman $\rho$, one-sided | $1.27 \cdot 10^{-10}$ | $2.54 \cdot 10^{-10}$ | reject H0 |
| H3 | Median excess kurtosis 9.51 and 14.84, difference -5.32 [-8.64, -2.68] | Mann-Whitney U, one-sided | 1 | 1 | fail to reject H0 |

The Shapiro-Wilk test on the H1 differences gives $p = $ 0.38. The one-sided Wilcoxon test on the same pairs gives $p = $ $9.09 \cdot 10^{-13}$. Mean volatility at long shares 0, 0.25, 0.5, 0.75 and 1: 0.320, 0.291, 0.266, 0.245, 0.227.

| Calls per dealer | 0.5 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H1 effect, short $-$ long | +0.0462 | +0.0930 | +0.1930 | +0.3096 | +0.4587 |
| 95% CI | [0.0447, 0.0477] | [0.0901, 0.0958] | [0.1881, 0.1980] | [0.3031, 0.3162] | [0.4499, 0.4675] |

### Summary

A dealer book that is short gamma raises volatility, and a long book lowers it. The effect grows with the long share (H2) and with the book size (sensitivity grid), as in reference B. Kurtosis goes the other way: the long book has the fatter tails, so H3 is not supported. The runs do not show why; one candidate is that a long book damps ordinary days more than rare large moves. The model reproduces volatility clustering and heavy tails, but not the leverage effect, which the symmetric crowd cannot produce. Out of sample it overstates clustering and kurtosis for the calm 2023-2024 market.
