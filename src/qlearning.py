"""Q-learning duopoly with the baseline parameters of Calvano et al. (2020).

There are m=15 prices on [p_N - xi*(p_M-p_N), p_M + xi*(p_M-p_N)] with xi=0.1. The
state is the last pair of prices. Exploration is eps_t = exp(-beta*t), alpha=0.15,
beta=4e-6 and delta=0.95. Q starts at the discounted payoff against a uniformly
random rival. A session has converged when both greedy policies are unchanged for
100,000 periods.

The inner loop uses Python lists because scalar numpy indexing is much slower.
"""
import math
import random

import numpy as np

from src.env import Market


def price_grid(market, m=15, xi=0.1):
    pN, pM = market.nash_price()[0], market.monopoly_price()[0]
    return np.linspace(pN - xi * (pM - pN), pM + xi * (pM - pN), m)


def _argmax(row):
    best, bi = row[0], 0
    for k in range(1, len(row)):
        if row[k] > best:
            best, bi = row[k], k
    return bi


def run_session(seed, market=Market(), m=15, xi=0.1, alpha=0.15, beta=4e-6,
                delta=0.95, conv=100_000, max_t=50_000_000, eval_periods=1000):
    rng = random.Random(seed)
    grid = price_grid(market, m, xi).tolist()
    pi = [[market.profits([grid[a0], grid[a1]]).tolist() for a1 in range(m)] for a0 in range(m)]
    S = m * m
    Q, greedy = [], []
    for i in range(2):
        init = [sum(pi[a][b][0] if i == 0 else pi[b][a][1] for b in range(m)) / ((1 - delta) * m)
                for a in range(m)]
        Q.append([list(init) for _ in range(S)])
        greedy.append([_argmax(init)] * S)

    s = rng.randrange(S)
    t, stable = 0, 0
    while t < max_t and stable < conv:
        eps = math.exp(-beta * t)
        a = [rng.randrange(m) if rng.random() < eps else greedy[i][s] for i in range(2)]
        s2 = a[0] * m + a[1]
        changed = False
        for i in range(2):
            row = Q[i][s]
            target = pi[a[0]][a[1]][i] + delta * max(Q[i][s2])
            row[a[i]] += alpha * (target - row[a[i]])
            g = _argmax(row)
            if g != greedy[i][s]:
                greedy[i][s] = g
                changed = True
        stable = 0 if changed else stable + 1
        s = s2
        t += 1

    path_p, path_pi = [], []
    for _ in range(eval_periods):
        a0, a1 = greedy[0][s], greedy[1][s]
        path_p.append([grid[a0], grid[a1]])
        path_pi.append(pi[a0][a1])
        s = a0 * m + a1
    return {"seed": seed, "converged": stable >= conv, "t": t,
            "prices": path_p, "profits": path_pi}
