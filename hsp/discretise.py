"""From a Heston parameterisation to the amplitudes of an n-qubit register.

    density(p, T)            Fourier-inverted terminal density with accuracy checks
    Density.window(tail)     equal-tailed cutoff window
    Density.fisher_width()   length scale of sqrt(density); sets the number of qubits
    Density.encode(n, L, R)  bin probabilities, amplitudes and the exact encoding loss
    discretize_pdf(...)      fixed symmetric cutoff, as in the earlier heston-nn repository

Conventions: bin j of 2**n covers [left + j h, left + (j+1) h); the target state is
sum_j sqrt(p_j) |j>, with qubit 0 the most significant bit of j.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from .heston import HestonParams, characteristic_function, moments


def _invert(p, maturity, drift, centre, halfwidth, n):
    dx = 2 * halfwidth / n
    x = centre - halfwidth + dx * np.arange(n)
    du = 2 * np.pi / (n * dx)
    u = (np.arange(n) - n // 2) * du
    phi = characteristic_function(u, p, maturity, drift)
    edge = float(abs(phi[0]))                       # |phi| at the largest frequency used
    f = (du / (2 * np.pi)) * np.real(np.fft.fft(phi * np.exp(-1j * u * x[0]))
                                     * np.where(np.arange(n) % 2 == 0, 1.0, -1.0))
    return x, f, edge


@dataclass
class Register:
    """An n-qubit discretisation of a density on [left, right]."""
    n_qubits: int
    left: float
    right: float
    bin_width: float
    prob: np.ndarray            # bin probabilities, conditional on the window (sums to 1)
    reference: np.ndarray       # integral of sqrt(f) over each bin / sqrt(bin width)
    truncation: float           # probability outside the window
    resolution: float           # infidelity from binning, inside the window
    encoding: float             # both: 1 - (1 - truncation)(1 - resolution)

    @property
    def amplitudes(self) -> np.ndarray:
        """Target state sqrt(p_j): real, non-negative, unit norm."""
        return np.sqrt(self.prob)

    def fidelity_with_continuous(self, state) -> float:
        """|<sqrt(f) | state>|^2 with the register read as a piecewise-constant function.

        This is the end-to-end fidelity: it charges truncation, binning and any error of `state`.
        """
        return float(abs(np.vdot(self.reference, np.asarray(state))) ** 2)


class Density:
    """Terminal log-return density on a fine grid, with fourth-order cumulative integrals."""

    def __init__(self, p: HestonParams, maturity: float = 1.0, drift: float = 0.0, *,
                 points: int = 1 << 18, max_points: int = 1 << 21, tol: float = 2e-4):
        self.params, self.maturity, self.drift = p, maturity, drift
        self.mean, self.sigma = moments(p, maturity, drift)
        # coarse pass: where is the probability?
        x, f, _ = _invert(p, maturity, drift, self.mean, 160 * self.sigma, 1 << 16)
        f = np.clip(f, 0, None)
        c = np.cumsum(f); c /= c[-1]
        lo, hi = x[np.searchsorted(c, 1e-11)], x[np.searchsorted(c, 1 - 1e-11)]
        half = max(1.5 * max(self.mean - lo, hi - self.mean), 12 * self.sigma)
        # fine pass, refined until the characteristic function has decayed at the grid edge
        n = points
        while True:
            x, f, edge = _invert(p, maturity, drift, self.mean, half, n)
            if edge < 1e-9 or n >= max_points:
                break
            n *= 2
        negative = float(-f.min() / f.max())
        f = np.clip(f, 0, None)
        self.x, self.dx, self.halfwidth, self.points = x, x[1] - x[0], half, n
        total = float(CubicSpline(x, f).antiderivative()(x[-1]))
        f = f / total
        self.pdf, self.root = f, np.sqrt(f)
        self._F = CubicSpline(x, f).antiderivative()
        self._S = CubicSpline(x, self.root).antiderivative()
        self._I = CubicSpline(x, 4 * np.gradient(self.root, self.dx) ** 2).antiderivative()   # f'^2 / f
        self.cdf = self._F(x)
        m1 = float(np.sum(x * f) * self.dx)
        s1 = float(np.sqrt(np.sum((x - m1) ** 2 * f) * self.dx))
        self.checks = dict(mass_error=abs(total - 1), negative=negative, cf_at_edge=edge,
                           mean_error=abs(m1 - self.mean) / self.sigma, std_error=abs(s1 / self.sigma - 1))
        if (self.checks["mass_error"] > tol or negative > 1e-6 or edge > 1e-6
                or self.checks["mean_error"] > tol or self.checks["std_error"] > tol):
            raise ArithmeticError(f"density failed its accuracy checks: {self.checks}")

    # ---- windows -------------------------------------------------------------------------
    def quantile(self, q: float) -> float:
        return float(np.interp(q, self.cdf, self.x))

    def window(self, tail: float):
        """Equal-tailed window leaving probability `tail` outside in total."""
        return self.quantile(tail / 2), self.quantile(1 - tail / 2)

    def mass(self, left: float, right: float) -> float:
        self._inside(left, right)
        return float(self._F(right) - self._F(left))

    def _inside(self, left, right):
        if not (self.x[0] <= left < right <= self.x[-1]):
            raise ValueError(f"window [{left:.4g}, {right:.4g}] must lie inside the computed range "
                             f"[{self.x[0]:.4g}, {self.x[-1]:.4g}]")

    # ---- the length scale that sets the number of qubits -----------------------------------
    def fisher_width(self, left: float | None = None, right: float | None = None) -> float:
        """w_F = 1 / sqrt( integral f'^2 / f ), for the density conditioned on [left, right].

        Resolution loss of a register with bin width h is (h / w_F)^2 / 48 to leading order.
        w_F equals the standard deviation for a Gaussian and is smaller otherwise.
        """
        if left is None:
            left, right = self.window(1e-10)
        self._inside(left, right)
        return 1.0 / np.sqrt(float(self._I(right) - self._I(left)) / self.mass(left, right))

    # ---- the register ------------------------------------------------------------------------
    def encode(self, n_qubits: int, left: float, right: float) -> Register:
        self._inside(left, right)
        edges = np.linspace(left, right, 2 ** n_qubits + 1)
        h = (right - left) / 2 ** n_qubits
        m = np.clip(np.diff(self._F(edges)), 0, None)
        s = np.diff(self._S(edges))
        q = float(self._F(right) - self._F(left))
        overlap = float(np.sum(np.sqrt(m) * s)) / (q * np.sqrt(h))
        return Register(n_qubits, left, right, h, m / m.sum(), s / np.sqrt(h),
                        truncation=1 - q, resolution=1 - overlap ** 2, encoding=1 - q * overlap ** 2)


def density(p: HestonParams, maturity: float = 1.0, drift: float = 0.0, **kw) -> Density:
    return Density(p, maturity, drift, **kw)


def discretize_pdf(p: HestonParams, maturity: float = 1.0, n_qubits: int = 8, cutoff: float = 2.5,
                   drift: float = 0.05) -> Register:
    """Fixed symmetric window [-cutoff, cutoff], the convention of the earlier repository
    (8 qubits, cutoff 2.5, one-year maturity, drift 0.05)."""
    return Density(p, maturity, drift).encode(n_qubits, -cutoff, cutoff)
