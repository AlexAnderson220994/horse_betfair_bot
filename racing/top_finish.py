"""🎯 Top-finish picks for bet365's "Top 2 / Top 3 / Top 4" markets, from Betfair win prices.

How it works (fitted 28 Nov on the bot's races 20-28 Nov and one bet365 price list):
- Real chances: every runner's Betfair win price -> win probability, then 6,000 simulated finishing orders
  (Plackett-Luce with strength = p_win ** TRUE_BETA, plus fallers/pull-ups by race type). Checked against the
  results: predicted 29% -> landed 32%, 38% -> 39%, 42% -> 43%.
- bet365's prices: the same simulation with B365_BETA, no fallers, times its margin for each column
  (fits the 28 Nov 14:20 Newbury list to about ±0.02 in probability).
- For the model's #1 and #2, every Top 2/3/4 combination is tried; the pick is the one most likely to land
  where the estimated bet365 double still pays MIN_DOUBLE or more. It's only sent when that chance is MIN_CHANCE+.
"""
from __future__ import annotations

import itertools
import zlib

import numpy as np

TRUE_BETA = 0.7
B365_BETA = 0.6
B365_MARGIN = {2: 1.221, 3: 1.121, 4: 1.085}
DNF = {"hurdle": 0.125, "chase": 0.201, "flat": 0.021}        # whole field, by race type (20-28 Nov)
DNF_TOP = {"hurdle": 0.058, "chase": 0.125, "flat": 0.021}    # the model's top 3
POSITIONS = (2, 3, 4)                                           # what bet365 offers
MIN_DOUBLE = 2.0                                                # evens or better
MIN_CHANCE = 0.40                                               # 20-28 Nov: 75 races, 44% landed
SIMS = 6000


def kind(race_type: str) -> str:
    t = (race_type or "").lower()
    return "chase" if "chase" in t else "hurdle" if "hurdle" in t else "flat"


def _positions(q: np.ndarray, beta: float, dnf: np.ndarray | None, rng) -> np.ndarray:
    g = beta * np.log(q)[None, :] + rng.gumbel(size=(SIMS, len(q)))
    if dnf is not None:
        g[rng.random(g.shape) < dnf[None, :]] = -1e9
    order = np.argsort(-g, axis=1)
    pos = np.empty_like(order)
    pos[np.arange(SIMS)[:, None], order] = np.arange(1, len(q) + 1)[None, :]
    pos[g < -1e8] = 99
    return pos


def best_pair(prices: dict, s1, s2, race_type: str, top3: tuple = ()) -> dict | None:
    """prices: {selection: Betfair back price} for every runner still in the race. s1, s2: the model's #1 and #2.
    -> {a, b, chance, odds1, odds2, double} for the best Top-N pair at MIN_DOUBLE+, or None."""
    prices = {str(s): p for s, p in prices.items() if p and p > 1}
    sels = list(prices)
    s1, s2 = str(s1), str(s2)
    if s1 not in sels or s2 not in sels or len(sels) < 5:
        return None
    q = np.array([1 / prices[s] for s in sels], dtype=float)
    q /= q.sum()
    k = kind(race_type)
    tops = {str(x) for x in (s1, s2, *top3)}
    dnf = np.array([DNF_TOP[k] if s in tops else DNF[k] for s in sels])
    rng = np.random.default_rng(zlib.crc32(f"{s1}-{s2}-{len(sels)}".encode()))
    real = _positions(q, TRUE_BETA, dnf, rng)
    book = _positions(q, B365_BETA, None, rng)
    i1, i2 = sels.index(s1), sels.index(s2)
    odds = {(i, n): 1 / min(0.99, B365_MARGIN[n] * (book[:, i] <= n).mean()) for i in (i1, i2) for n in POSITIONS}
    best = None
    for a, b in itertools.product(POSITIONS, repeat=2):
        if max(a, b) >= len(sels):
            continue
        dbl = odds[(i1, a)] * odds[(i2, b)]
        if dbl < MIN_DOUBLE:
            continue
        p = float(((real[:, i1] <= a) & (real[:, i2] <= b)).mean())
        if best is None or p > best["chance"]:
            best = dict(a=a, b=b, chance=round(p, 3), odds1=round(odds[(i1, a)], 2), odds2=round(odds[(i2, b)], 2),
                        double=round(dbl, 2))
    return best


def pick(prices: dict, s1, s2, race_type: str, top3: tuple = ()) -> dict | None:
    """best_pair, only when it's MIN_CHANCE or better."""
    bp = best_pair(prices, s1, s2, race_type, top3)
    return bp if bp and bp["chance"] >= MIN_CHANCE else None
