"""The entry point: Heston parameters in, explicit circuit and prepared state out.

    from hsp import HestonParams, prepare_state
    out = prepare_state(HestonParams(0.0127, 3.08, 0.025, 0.552, -0.71))      # window chosen by rule
    out = prepare_state(params, window=(-1.5, 0.5))                           # your own cutoff window

    out.decision          window, qubits, encoding loss, status
    out.angles            (19, n, 2): [rotation layer, qubit, (Ry angle, Rz angle)]
    out.gates             ordered list of ("rz"|"ry", qubit, angle) and ("cx", control, target)
    out.qasm              the same circuit as OpenQASM 2.0
    out.state             the 2^n complex amplitudes the circuit prepares
    out.fidelity_register     |<target register state | prepared>|^2
    out.fidelity_end_to_end   fidelity with the exact continuous Heston state
    out.method            "network", "network+refine" or "optimiser"
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import circuit
from .decide import AVAILABLE_QUBITS, DEFAULT_TARGET, Decision, decide
from .heston import HestonParams


@dataclass
class Preparation:
    decision: Decision
    angles: np.ndarray
    state: np.ndarray = field(repr=False)
    fidelity_register: float
    fidelity_end_to_end: float
    method: str
    met_target: bool

    @property
    def n_qubits(self) -> int:
        return self.decision.n_qubits

    @property
    def gates(self):
        return circuit.gate_list(self.angles, self.n_qubits)

    @property
    def qasm(self) -> str:
        return circuit.to_qasm(self.angles, self.n_qubits)

    def summary(self) -> dict:
        d = self.decision.summary()
        d.update(method=self.method, layers=circuit.LAYERS, n_angles=circuit.n_angles(self.n_qubits),
                 cnot_count=circuit.cnot_count(self.n_qubits), fidelity_register=self.fidelity_register,
                 fidelity_end_to_end=self.fidelity_end_to_end, circuit_infidelity=1 - self.fidelity_register,
                 end_to_end_infidelity=1 - self.fidelity_end_to_end, met_target=self.met_target)
        return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in d.items()}

    def to_json(self) -> str:
        return json.dumps(dict(summary=self.summary(), angles=self.angles.tolist(),
                               gates=[list(g) for g in self.gates],
                               target_amplitudes=self.decision.amplitudes.tolist(),
                               state_real=self.state.real.tolist(), state_imag=self.state.imag.tolist()), indent=1)


def _network_angles(amplitudes, n_qubits, models_dir):
    """Angles from the trained network for this register, or None with the reason."""
    try:
        from . import network
    except ImportError:
        return None, "PyTorch is not installed"
    path = network.model_path(models_dir, n_qubits)
    if not path.exists():
        return None, f"no trained network at {path}"
    model, _ = network.load_model(path)
    return network.predict_angles(model, amplitudes), ""


def prepare_state(p: HestonParams, maturity: float = 1.0, *, window: tuple[float, float] | None = None,
                  target: float = DEFAULT_TARGET, n_qubits: int | None = None, drift: float = 0.0,
                  models_dir="models", angles_from: str = "auto", refine: int = 0,
                  available=AVAILABLE_QUBITS) -> Preparation:
    """Decide the register, obtain the angles, build the circuit and measure its fidelity.

    window        optional cutoff (left, right) in log-return units; chosen by rule if omitted
    angles_from   "network"    use the trained network for the chosen n; error if it is missing
                  "optimiser"  fit the angles to this state directly (no network; slower)
                  "auto"       network if available, otherwise the optimiser, with a warning
    refine        if > 0, polish the network's angles with that many optimiser iterations
    """
    if angles_from not in ("auto", "network", "optimiser"):
        raise ValueError("angles_from must be 'auto', 'network' or 'optimiser'")
    dec = decide(p, maturity, target=target, window=window, n_qubits=n_qubits, available=available, drift=drift)
    n, amps = dec.n_qubits, dec.amplitudes
    angles, method = None, ""
    if angles_from in ("auto", "network"):
        angles, why = _network_angles(amps, n, Path(models_dir))
        if angles is None and angles_from == "network":
            raise FileNotFoundError(f"cannot use the network for {n} qubits: {why}")
        if angles is None:
            warnings.warn(f"{why}; fitting the angles directly instead (method = 'optimiser')", stacklevel=2)
        else:
            method = "network"
            if refine:
                angles, _ = circuit.optimise_angles(amps, n, init=angles, maxiter=refine)
                method = "network+refine"
    if angles is None:
        angles, _ = circuit.optimise_angles(amps, n)
        method = "optimiser"
    state = circuit.simulate(np.asarray(angles), n)
    f_reg = circuit.fidelity(amps, state)
    f_end = dec.register.fidelity_with_continuous(state)
    return Preparation(dec, np.asarray(angles).reshape(circuit.angle_shape(n)), state, f_reg, f_end, method,
                       met_target=bool(1 - f_end <= target))
