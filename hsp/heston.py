"""Heston model: parameters, characteristic function and moments of the terminal log-return.

X_T = log(S_T / S_0) under

    dS = mu S dt + sqrt(v) S dW_S,    dv = kappa (theta - v) dt + xi sqrt(v) dW_v,    d<W_S, W_v> = rho dt.

A drift mu only translates the density of X_T by mu * T.
"""
from __future__ import annotations

from dataclasses import dataclass, astuple

import numpy as np


@dataclass(frozen=True)
class HestonParams:
    v0: float       # initial variance
    kappa: float    # mean-reversion rate
    theta: float    # long-run variance
    xi: float       # volatility of variance
    rho: float      # correlation of the two Brownian motions

    def __post_init__(self):
        if not (self.v0 > 0 and self.kappa > 0 and self.theta > 0 and self.xi > 0):
            raise ValueError(f"v0, kappa, theta and xi must be positive: {self}")
        if not -1 < self.rho < 1:
            raise ValueError(f"rho must lie strictly between -1 and 1: {self}")

    def as_tuple(self):
        return astuple(self)

    @property
    def feller_ratio(self) -> float:
        """2 kappa theta / xi^2; the variance stays positive when this is at least 1."""
        return 2 * self.kappa * self.theta / self.xi ** 2


def characteristic_function(u, p: HestonParams, maturity: float, drift: float = 0.0):
    """E[exp(i u X_T)], in the numerically stable ('little trap') form. u may be complex."""
    u = np.asarray(u, dtype=complex)
    iu = 1j * u
    b = p.kappa - p.rho * p.xi * iu
    d = np.sqrt(b * b + p.xi ** 2 * (iu + u * u))
    g = (b - d) / (b + d)
    e = np.exp(-d * maturity)
    return np.exp(iu * drift * maturity
                  + (p.kappa * p.theta / p.xi ** 2) * ((b - d) * maturity - 2 * np.log((1 - g * e) / (1 - g)))
                  + (p.v0 / p.xi ** 2) * (b - d) * (1 - e) / (1 - g * e))


def mean_integrated_variance(p: HestonParams, maturity: float) -> float:
    """E[ integral_0^T v_t dt ]."""
    return p.theta * maturity + (p.v0 - p.theta) * (1 - np.exp(-p.kappa * maturity)) / p.kappa


def moments(p: HestonParams, maturity: float, drift: float = 0.0):
    """(mean, standard deviation) of X_T.

    The mean is exact. The variance is the second cumulant, taken from the characteristic
    function by a Richardson-extrapolated central difference (relative error about 1e-8).
    """
    mean = drift * maturity - 0.5 * mean_integrated_variance(p, maturity)
    scale = np.sqrt(mean_integrated_variance(p, maturity))

    def second(h):
        lp = np.log(characteristic_function(np.array([h, -h]), p, maturity, 0.0))
        return -float(np.real(lp[0] + lp[1])) / h ** 2

    h = 0.05 / scale
    var = (4 * second(h / 2) - second(h)) / 3
    return mean, float(np.sqrt(var))
