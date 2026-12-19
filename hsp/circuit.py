"""The fixed variational circuit: an 18-layer staircase (chain) of CNOTs with RyRz rotations.

    |0...0>  --  R  --  [ CNOT chain  --  R ] x 18

    R           on every qubit: Ry(alpha) Rz(beta)   (Rz acts first)
    CNOT chain  CNOT(0 -> 1), CNOT(1 -> 2), ..., CNOT(n-2 -> n-1), in that order

Angles have shape (LAYERS + 1, n, 2): [rotation layer, qubit, (alpha, beta)].
That is 2 n (LAYERS + 1) angles and LAYERS (n - 1) CNOTs: 304 angles and 126 CNOTs at 8 qubits.

Qubit 0 is the most significant bit of the basis index, so basis state |j> is bin j of the register.

`simulate` is written against a small common subset of numpy and torch, so the same code is the
numpy reference simulator and the differentiable simulator used for training (pass xp=torch).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

LAYERS = 18


def n_angles(n: int, layers: int = LAYERS) -> int:
    return 2 * n * (layers + 1)


def cnot_count(n: int, layers: int = LAYERS) -> int:
    return layers * (n - 1)


def angle_shape(n: int, layers: int = LAYERS):
    return (layers + 1, n, 2)


def chain_permutation(n: int):
    """(src, dest) index arrays of the CNOT chain: new_state = state[src], state = new_state[dest]."""
    j = np.arange(2 ** n)
    bits = [(j >> (n - 1 - q)) & 1 for q in range(n)]
    for q in range(n - 1):
        bits[q + 1] = bits[q + 1] ^ bits[q]
    dest = np.zeros_like(j)
    for q in range(n):
        dest |= bits[q] << (n - 1 - q)
    return np.argsort(dest), dest


# ---------------------------------------------------------------------------------------------
# simulator (numpy or torch)
# ---------------------------------------------------------------------------------------------
def _rotation_layer(state, a, n, xp):
    """state (B, 2^n) complex; a (B, n, 2) real."""
    B = state.shape[0]
    for q in range(n):
        c, s = xp.cos(a[:, q, 0] / 2), xp.sin(a[:, q, 0] / 2)
        em, ep = xp.exp(-0.5j * a[:, q, 1]), xp.exp(0.5j * a[:, q, 1])
        st = state.reshape(B, 2 ** q, 2, 2 ** (n - q - 1))
        s0, s1 = st[:, :, 0, :], st[:, :, 1, :]
        r00, r01 = (c * em)[:, None, None], (-s * ep)[:, None, None]
        r10, r11 = (s * em)[:, None, None], (c * ep)[:, None, None]
        state = xp.stack([r00 * s0 + r01 * s1, r10 * s0 + r11 * s1], 2).reshape(B, 2 ** n)
    return state


def simulate(angles, n: int, layers: int = LAYERS, xp=np):
    """Output state(s) of the circuit. angles: (..., layers + 1, n, 2) or flat (..., 2 n (layers+1)).

    Returns complex amplitudes of shape (2^n,) for one angle set, (B, 2^n) for a batch.
    """
    single = angles.ndim in (1, 3)
    a = angles.reshape(-1, layers + 1, n, 2)
    B = a.shape[0]
    src, _ = chain_permutation(n)
    if xp is np:
        state = np.zeros((B, 2 ** n), dtype=complex)
    else:                                                       # torch
        ctype = xp.complex64 if a.dtype == xp.float32 else xp.complex128
        state = xp.zeros((B, 2 ** n), dtype=ctype, device=a.device)
        src = xp.as_tensor(src, device=a.device)
    state[:, 0] = 1.0
    state = _rotation_layer(state, a[:, 0], n, xp)
    for layer in range(1, layers + 1):
        state = state[:, src]
        state = _rotation_layer(state, a[:, layer], n, xp)
    return state[0] if single else state


def fidelity(target, state) -> float:
    """|<target|state>|^2 for unit vectors."""
    return float(abs(np.vdot(target, state)) ** 2)


# ---------------------------------------------------------------------------------------------
# explicit circuit
# ---------------------------------------------------------------------------------------------
def gate_list(angles, n: int, layers: int = LAYERS):
    """The circuit as an ordered list of gates acting on |0...0>:
    ("rz", qubit, angle), ("ry", qubit, angle), ("cx", control, target)."""
    a = np.asarray(angles, dtype=float).reshape(layers + 1, n, 2)
    gates = []
    for layer in range(layers + 1):
        if layer:
            gates += [("cx", q, q + 1) for q in range(n - 1)]
        for q in range(n):
            gates += [("rz", q, float(a[layer, q, 1])), ("ry", q, float(a[layer, q, 0]))]
    return gates


def to_qasm(angles, n: int, layers: int = LAYERS, little_endian: bool = True) -> str:
    """OpenQASM 2.0 text of the circuit.

    With little_endian=True (default) qubit q of this module is written as q[n-1-q], so that in
    tools that treat q[0] as the least significant bit (Qiskit) basis index j is still bin j.
    """
    m = (lambda q: n - 1 - q) if little_endian else (lambda q: q)
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];"]
    for g in gate_list(angles, n, layers):
        if g[0] == "cx":
            lines.append(f"cx q[{m(g[1])}],q[{m(g[2])}];")
        else:
            lines.append(f"{g[0]}({g[2]:.15g}) q[{m(g[1])}];")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# direct optimisation of the angles (numpy, analytic gradient)
# ---------------------------------------------------------------------------------------------
def _apply_1q(state, q, n, mat):
    st = state.reshape(2 ** q, 2, 2 ** (n - q - 1))
    return np.stack([mat[0, 0] * st[:, 0] + mat[0, 1] * st[:, 1],
                     mat[1, 0] * st[:, 0] + mat[1, 1] * st[:, 1]], 1).reshape(-1)


def _rotation(alpha, beta):
    c, s = np.cos(alpha / 2), np.sin(alpha / 2)
    em, ep = np.exp(-0.5j * beta), np.exp(0.5j * beta)
    return np.array([[c * em, -s * ep], [s * em, c * ep]])


def infidelity_and_gradient(angles, target, n: int, layers: int = LAYERS):
    """1 - |<target|psi(angles)>|^2 and its gradient (adjoint method), for one target state."""
    a = np.asarray(angles, dtype=float).reshape(layers + 1, n, 2)
    src, dest = chain_permutation(n)
    psi = np.zeros(2 ** n, dtype=complex); psi[0] = 1.0
    after = []
    for layer in range(layers + 1):
        if layer:
            psi = psi[src]
        for q in range(n):
            psi = _apply_1q(psi, q, n, _rotation(a[layer, q, 0], a[layer, q, 1]))
        after.append(psi)
    lam = np.asarray(target, dtype=complex)
    o = np.vdot(lam, psi)
    grad = np.zeros_like(a)
    g_alpha = np.array([[0.0, -0.5], [0.5, 0.0]])
    for layer in range(layers, -1, -1):
        psi = after[layer]
        for q in range(n):
            sh = (2 ** q, 2, 2 ** (n - q - 1))
            M = np.tensordot(np.conj(lam).reshape(sh), psi.reshape(sh), axes=([0, 2], [0, 2]))
            ca, sa = np.cos(a[layer, q, 0]), np.sin(a[layer, q, 0])
            g_beta = -0.5j * np.array([[ca, sa], [sa, -ca]])
            grad[layer, q, 0] = 2 * np.real(np.conj(o) * np.sum(g_alpha * M))
            grad[layer, q, 1] = 2 * np.real(np.conj(o) * np.sum(g_beta * M))
        for q in range(n):
            lam = _apply_1q(lam, q, n, _rotation(a[layer, q, 0], a[layer, q, 1]).conj().T)
        if layer:
            lam = lam[dest]
    return 1 - abs(o) ** 2, -grad.reshape(-1)


def optimise_angles(target, n: int, init=None, layers: int = LAYERS, maxiter: int = 1500,
                    restarts: int = 2, seed: int = 0):
    """Fit the angles to one target state with L-BFGS. Returns (angles, infidelity).

    With `init` (for example a network's prediction) one run is made from it. Otherwise `restarts`
    runs are made from small random Ry angles with Rz = 0, and the best is returned.
    """
    target = np.asarray(target)
    starts = [np.asarray(init, dtype=float).reshape(-1)] if init is not None else []
    rng = np.random.default_rng(seed)
    while len(starts) < max(restarts, 1) and init is None:
        a = np.zeros(angle_shape(n, layers)); a[..., 0] = rng.normal(0, 0.3, a.shape[:2])
        starts.append(a.reshape(-1))
    best = None
    for x0 in starts:
        r = minimize(infidelity_and_gradient, x0, args=(target, n, layers), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=maxiter, ftol=1e-14, gtol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    return best.x.reshape(angle_shape(n, layers)), float(best.fun)
