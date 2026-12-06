"""Two reference experiments: a Kirman crowd market and a dealer hedging inside it

A. Kirman: the optimist share follows the Kirman chain exactly (Gillespie), read once a day, and the log price is
   p[t] = log F + kappa(2x[t] - 1) with log F a random walk of daily standard deviation sigma_eta
B. A dealer inside the market: the price solves the fixed point p = p_clear + g(Delta(e^p, tau) - Delta_0)
   at every date, with p_clear the Kirman price of A, and each pair of runs shares one crowd path and one
   noise path, with and without the dealer (g = 0)

Constants: N = 100, eps = 0.0005, h = 0.8, kappa = 0.353, sigma_eta = 0.0059, a 300-day burn-in started from an
even split, sigma = 21% and a one-year call over 250 days for the dealer, solved while tau > 0 (days 1-249)
"""

from dataclasses import dataclass
import math
import random
from statistics import fmean, median, stdev

from .facts import stylized_facts
from .pricing import normal_cdf


TRADERS = 100
SWITCHING = 0.0005
HERDING = 0.8
SENTIMENT_IMPACT = 0.353
VALUE_NOISE = 0.0059
REFERENCE_BURN_IN = 300
DEALER_VOLATILITY = 0.21
DEALER_DAYS = 250
SPOT = 100.0


def kirman_sentiment(days, rng, *, traders=TRADERS, switching=SWITCHING, herding=HERDING,
                     burn_in=REFERENCE_BURN_IN, start=None):
    """Return the optimist share at the end of each of ``days`` days after ``burn_in`` days (Gillespie)"""
    n = traders // 2 if start is None else start
    clock = 0.0
    shares = []
    for day in range(days + burn_in):
        while True:
            up = (traders - n) * (switching + herding * n / traders)
            down = n * (switching + herding * (traders - n) / traders)
            clock += rng.expovariate(up + down)
            if clock > day + 1.0:
                clock = day + 1.0
                break
            n += 1 if rng.random() * (up + down) < up else -1
        if day >= burn_in:
            shares.append(n / traders)
    return shares


@dataclass(frozen=True, slots=True)
class KirmanPath:
    sentiment: list[float]
    log_prices: list[float]

    @property
    def returns(self):
        return [b - a for a, b in zip(self.log_prices, self.log_prices[1:])]


def kirman_path(days, seed, *, herding=HERDING, impact=SENTIMENT_IMPACT, value_noise=VALUE_NOISE):
    """Return ``days`` + 1 daily sentiments and log prices p = kappa(2x - 1) + sum sigma_eta eta + log S0"""
    rng = random.Random(f"{seed}/kirman")
    noise = random.Random(f"{seed}/value")
    sentiment = kirman_sentiment(days + 1, rng, herding=herding)
    value = 0.0
    prices = []
    for share in sentiment:
        prices.append(math.log(SPOT) + impact * (2 * share - 1) + value)
        value += value_noise * noise.gauss(0, 1)
    shift = prices[0] - math.log(SPOT)
    return KirmanPath(sentiment, [price - shift for price in prices])


def extreme_share(sentiment, cut=0.2):
    return sum(share < cut or share > 1 - cut for share in sentiment) / len(sentiment)


def herding_response(herdings, *, seeds, days=1500):
    """Average stylized facts over ``seeds`` for each herding rate h"""
    rows = {}
    for herding in herdings:
        runs = [kirman_path(days, seed, herding=herding) for seed in seeds]
        facts = [stylized_facts(path.returns) for path in runs]
        rows[herding] = {
            "kurtosis": fmean(f["kurtosis"] for f in facts),
            "abs_return_lag5_correlation": fmean(f["abs_return_lag5_correlation"] for f in facts),
            "return_lag1_correlation": fmean(f["return_lag1_correlation"] for f in facts),
            "leverage_correlation": fmean(f["leverage_correlation"] for f in facts),
            "extreme_share": fmean(extreme_share(path.sentiment) for path in runs),
        }
    return rows


def _delta(spot, years, strike=SPOT, volatility=DEALER_VOLATILITY):
    if years <= 1e-9:
        return float(spot > strike)
    return normal_cdf((math.log(spot / strike) + volatility**2 * years / 2) / (volatility * math.sqrt(years)))


def solve_with_dealer(clearing_log_price, book, years, base_delta, *, width=3.0, tolerance=1e-12):
    """Solve q = p_clear + g(Delta(e^q, tau) - Delta_0) by bisection on [p_clear - width, p_clear + width]

    A root always exists there for |g| < width because Delta is bounded, it is unique when g*max S Gamma < 1
    Return the root and the absolute excess there
    """
    def excess(q):
        return q - clearing_log_price - book * (_delta(math.exp(q), years) - base_delta)

    low, high = clearing_log_price - width, clearing_log_price + width
    if excess(low) > 0 or excess(high) < 0:
        raise ArithmeticError("The bracket does not contain a clearing price.")
    while high - low > tolerance:
        middle = (low + high) / 2
        if excess(middle) < 0:
            low = middle
        else:
            high = middle
    root = (low + high) / 2
    return root, abs(excess(root))


@dataclass(frozen=True, slots=True)
class DealerPath:
    log_prices: list[float]
    max_residual: float


def dealer_path(path, book, *, days=DEALER_DAYS):
    """Log prices with a dealer of book size ``book`` (positive when short) on a Kirman ``path``

    The dealer holds a one-year call over ``days`` days, the fixed point is solved on days 1 to days - 1, where
    tau = 1 - t/days > 0 and delta is continuous
    """
    base_delta = _delta(SPOT, 1.0)
    prices = [path.log_prices[0]]
    largest = 0.0
    for t in range(1, days):
        root, residual = solve_with_dealer(path.log_prices[t], book, 1.0 - t / days, base_delta)
        prices.append(root)
        largest = max(largest, residual)
    return DealerPath(prices, largest)


def volatility_ratio(books, *, seeds, days=DEALER_DAYS):
    """Median over paired runs of the return volatility with the dealer over without, and the largest excess"""
    ratios = {book: [] for book in books}
    largest = 0.0
    for seed in seeds:
        path = kirman_path(days, seed)
        without = stdev(_returns(dealer_path(path, 0.0, days=days).log_prices))
        for book in books:
            run = dealer_path(path, book, days=days)
            largest = max(largest, run.max_residual)
            ratios[book].append(stdev(_returns(run.log_prices)) / without)
    return {book: median(values) for book, values in ratios.items()}, largest


def _returns(log_prices):
    return [b - a for a, b in zip(log_prices, log_prices[1:])]
