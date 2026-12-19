"""Decisions made before any circuit is run: the cutoff window and the number of qubits.

The circuit depth is fixed (18 layers, see circuit.py), so two decisions remain.

    window   equal-tailed, leaving TAIL_SHARE of the register budget outside
             (or the window the caller supplies)
    qubits   smallest n with bin width <= w_F * sqrt(48 * resolution budget), where w_F is the
             Fisher width of the density; restricted to the registers a network exists for

The register budget is REGISTER_SHARE of the end-to-end infidelity target. Both shares are
design choices. See Section 5 of the paper for the derivation and validation of the rule.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .discretise import Density, Register
from .heston import HestonParams

REGISTER_SHARE = 0.5                 # share of the end-to-end target given to the register
TAIL_SHARE = 0.1                     # share of the register budget left outside the window
AVAILABLE_QUBITS = (6, 7, 8, 9, 10, 11)
DEFAULT_TARGET = 1e-3                # 99.9 % fidelity


def rule_window(dens: Density, target: float = DEFAULT_TARGET):
    """The window for an end-to-end target: leaves TAIL_SHARE * REGISTER_SHARE * target outside."""
    return dens.window(TAIL_SHARE * REGISTER_SHARE * target)


def rule_qubits(width: float, fisher_width: float, resolution_budget: float) -> int:
    """Smallest n with (h / w_F)^2 / 48 <= resolution_budget, h = width / 2^n."""
    return math.ceil(math.log2(width / (fisher_width * math.sqrt(48 * resolution_budget))))


@dataclass
class Decision:
    status: str                      # "ok", "more_qubits_needed" or "window_too_narrow"
    note: str
    n_qubits: int
    rule_qubits: int                 # what the rule asks for, before restriction to available registers
    left: float
    right: float
    target: float
    register_budget: float
    fisher_width: float
    sigma: float
    bins_per_fisher_width: float
    register: Register = field(repr=False)
    density: Density = field(repr=False)

    @property
    def amplitudes(self) -> np.ndarray:
        return self.register.amplitudes

    def summary(self) -> dict:
        r = self.register
        return dict(status=self.status, note=self.note, n_qubits=self.n_qubits, rule_qubits=self.rule_qubits,
                    left=self.left, right=self.right, target=self.target, register_budget=self.register_budget,
                    truncation=r.truncation, resolution=r.resolution, encoding=r.encoding,
                    fisher_width=self.fisher_width, sigma=self.sigma,
                    fisher_over_sigma=self.fisher_width / self.sigma,
                    bins_per_fisher_width=self.bins_per_fisher_width)


def decide(p: HestonParams, maturity: float = 1.0, *, target: float = DEFAULT_TARGET,
           window: tuple[float, float] | None = None, n_qubits: int | None = None,
           available=AVAILABLE_QUBITS, drift: float = 0.0, dens: Density | None = None) -> Decision:
    """Choose the window and the register for one Heston state.

    window    optional (left, right) in log-return units; if omitted the rule chooses it
    n_qubits  optional; forces the register (used to build per-n training sets)
    """
    dens = dens or Density(p, maturity, drift)
    budget = REGISTER_SHARE * target
    status, note = "ok", ""
    if window is None:
        left, right = rule_window(dens, target)
        resolution_budget = (1 - TAIL_SHARE) * budget
    else:
        left, right = map(float, window)
        outside = 1 - dens.mass(left, right)
        resolution_budget = budget - outside
        if resolution_budget <= 0.1 * budget:
            status = "window_too_narrow"
            note = (f"the window leaves {outside:.2e} of the probability outside; the register budget is "
                    f"{budget:.2e}. Widen the window or relax the target.")
            resolution_budget = (1 - TAIL_SHARE) * budget
    wf = dens.fisher_width(left, right)
    n_rule = rule_qubits(right - left, wf, resolution_budget)
    if n_qubits is None:
        n = min(max(n_rule, min(available)), max(available))
        if n_rule > max(available) and status == "ok":
            status = "more_qubits_needed"
            note = (f"the rule asks for {n_rule} qubits; the largest register available is {n}. "
                    f"The encoding loss below exceeds the register budget.")
    else:
        n = int(n_qubits)
    reg = dens.encode(n, left, right)
    if status == "ok" and reg.encoding > budget * 1.02:
        status, note = "more_qubits_needed", (f"encoding loss {reg.encoding:.2e} exceeds the register budget "
                                              f"{budget:.2e} at {n} qubits")
    return Decision(status, note, n, n_rule, left, right, target, budget, wf, dens.sigma,
                    wf / reg.bin_width, reg, dens)
