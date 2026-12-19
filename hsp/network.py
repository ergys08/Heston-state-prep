"""One angle-predicting network per register size (requires PyTorch).

Each network maps the 2^n amplitudes of a target state to the 2 n 19 rotation angles of the
18-layer circuit in circuit.py. It is trained by minimising the infidelity between the target
and the state the circuit prepares from the predicted angles; the circuit is simulated with the
same code as the numpy reference (circuit.simulate with xp=torch), so gradients flow through it.

NOTE: this module could not be executed where the repository was written (PyTorch was not
installed there). The simulator it calls is tested under numpy; run tests/test_network.py after
installing PyTorch to confirm this module on your machine.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import circuit

HIDDEN = 512


class AngleNet(nn.Module):
    """Multilayer perceptron: 2^n amplitudes -> tanh hidden layer -> circuit angles."""

    def __init__(self, n_qubits: int, hidden: int = HIDDEN, layers: int = circuit.LAYERS):
        super().__init__()
        self.n_qubits, self.hidden, self.layers = n_qubits, hidden, layers
        self.net = nn.Sequential(nn.Linear(2 ** n_qubits, hidden), nn.Tanh(),
                                 nn.Linear(hidden, circuit.n_angles(n_qubits, layers)))

    def forward(self, amplitudes):
        return self.net(amplitudes)


def prepared_states(angles, n_qubits: int, layers: int = circuit.LAYERS):
    """Circuit output for a batch of angle vectors: complex tensor (batch, 2^n)."""
    return circuit.simulate(angles, n_qubits, layers, xp=torch)


def infidelity(targets, angles, n_qubits: int, layers: int = circuit.LAYERS):
    """1 - |<target|psi(angles)>|^2 for each row of a batch (targets are real)."""
    psi = prepared_states(angles, n_qubits, layers)
    overlap = (targets.to(psi.dtype) * psi).sum(dim=-1)
    return 1 - overlap.abs() ** 2


def model_path(models_dir, n_qubits: int) -> Path:
    return Path(models_dir) / f"angle_net_n{n_qubits}.pt"


def save_model(model: AngleNet, path, **meta):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), n_qubits=model.n_qubits, hidden=model.hidden,
                    layers=model.layers, meta=meta), path)


def load_model(path) -> tuple[AngleNet, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = AngleNet(blob["n_qubits"], blob["hidden"], blob["layers"]).double()
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob.get("meta", {})


def predict_angles(model: AngleNet, amplitudes) -> np.ndarray:
    """Angles for one target state, shape (layers + 1, n, 2)."""
    with torch.no_grad():
        x = torch.as_tensor(np.asarray(amplitudes), dtype=torch.float64)[None]
        out = model.double()(x)[0].numpy()
    return out.reshape(circuit.angle_shape(model.n_qubits, model.layers))
