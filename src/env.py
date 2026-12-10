"""Logit Bertrand duopoly (Calvano, Calzolari, Denicolo & Pastorello, AER 2020).

q_i = exp((a_i - p_i)/mu) / (sum_j exp((a_j - p_j)/mu) + exp(a_0/mu))
pi_i = (p_i - c) * q_i

Nash and joint-monopoly prices are computed numerically from first-order
conditions; tests check them against brute-force grid search.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Market:
    c: float = 1.0
    a: tuple = (2.0, 2.0)
    a0: float = 0.0
    mu: float = 0.25

    def demand(self, p):
        p = np.asarray(p, dtype=float)
        e = np.exp((np.asarray(self.a) - p) / self.mu)
        return e / (e.sum(axis=-1, keepdims=True) + np.exp(self.a0 / self.mu))

    def profits(self, p):
        p = np.asarray(p, dtype=float)
        return (p - self.c) * self.demand(p)

    def best_response(self, p_rival, i=0):
        """Static best response of firm i to the rival's price.

        Own profit is single-peaked; the FOC p_i - c = mu / (1 - q_i) has a
        unique root, found by bisection (the residual is increasing in p_i).
        """
        def residual(pi):
            p = [pi, p_rival] if i == 0 else [p_rival, pi]
            return pi - self.c - self.mu / (1.0 - self.demand(p)[i])
        return _bisect(residual, self.c, self.c + 50 * self.mu)

    def nash_price(self, tol=1e-12, max_iter=10_000):
        """One-shot Nash equilibrium by best-response iteration."""
        p = np.full(2, self.c + self.mu)
        for _ in range(max_iter):
            new = np.array([self.best_response(p[1], 0), self.best_response(p[0], 1)])
            if np.max(np.abs(new - p)) < tol:
                return new
            p = new
        raise RuntimeError("Nash iteration did not converge")

    def monopoly_price(self):
        """Joint-profit-maximizing prices.

        For multi-product logit the FOCs give a common markup m with
        m = mu / (1 - Q(c + m)), Q = total inside share; solved by bisection.
        """
        def residual(m):
            return m - self.mu / (1.0 - self.demand(np.full(2, self.c + m)).sum())
        m = _bisect(residual, 0.0, 50 * self.mu)
        return np.full(2, self.c + m)


def _bisect(f, lo, hi, tol=1e-13):
    flo = f(lo)
    if flo * f(hi) > 0:
        raise ValueError("root not bracketed")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def collusion_index(prices, p_nash, p_mono, last_frac=0.2):
    """Delta = (p_bar - p_N) / (p_M - p_N), p_bar = mean price of both firms
    over the last `last_frac` of periods. `prices` has shape (T, n_firms)."""
    prices = np.asarray(prices, dtype=float)
    T = prices.shape[0]
    start = T - max(1, int(round(last_frac * T)))
    p_bar = prices[start:].mean()
    return (p_bar - p_nash) / (p_mono - p_nash)


def profit_gain(profits, pi_nash, pi_mono, last_frac=0.2):
    """Calvano et al.'s profit-based index, same windowing as collusion_index."""
    return collusion_index(profits, pi_nash, pi_mono, last_frac)
