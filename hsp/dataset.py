"""Training data: one set of target states per register size.

For each calibration (one per trading day) and each n in AVAILABLE_QUBITS, the terminal density
is discretised on the rule window for the chosen fidelity target (default 99.9 %), giving
2^n amplitudes. Each register size gets its own file, `train_n<n>.npz`, with

    amplitudes   (states, 2^n)  target states, real and non-negative
    dates, params, left, right, truncation, resolution, encoding
    rule_qubits  the register the decision rule would choose for that state
    historical   True for calibrated states, False for augmented ones

`synthetic_calibrations` exists only so the pipeline can be exercised before market data is
connected. Its output is NOT market data and is labelled as such.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .decide import AVAILABLE_QUBITS, DEFAULT_TARGET, decide
from .discretise import Density
from .heston import HestonParams

PARAM_COLUMNS = ["v0", "kappa", "theta", "xi", "rho"]


def load_calibrations(path_or_df, n_days: int | None = 150, end=None) -> pd.DataFrame:
    """Calibration table (columns date, v0, kappa, theta, xi, rho [, status]); last `n_days` rows up to `end`."""
    df = pd.read_csv(path_or_df) if not isinstance(path_or_df, pd.DataFrame) else path_or_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    if "status" in df.columns:
        df = df[df["status"] == "ok"]
    df = df.dropna(subset=PARAM_COLUMNS).sort_values("date")
    if end is not None:
        df = df[df["date"] <= pd.to_datetime(end).date()]
    return (df.tail(n_days) if n_days else df).reset_index(drop=True)


def synthetic_calibrations(n_days: int = 150, end="2026-12-18", seed: int = 0) -> pd.DataFrame:
    """SYNTHETIC parameter paths for smoke tests: a mean-reverting random walk around typical
    index-option values. Not market data."""
    rng = np.random.default_rng(seed)
    centre = np.log([0.02, 3.0, 0.03, 0.55])
    x, rho, rows = centre.copy(), -0.7, []
    days = pd.bdate_range(end=end, periods=n_days).date
    for d in days:
        x += 0.1 * (centre - x) + rng.normal(0, [0.10, 0.06, 0.05, 0.05])
        rho = float(np.clip(rho + 0.1 * (-0.7 - rho) + rng.normal(0, 0.02), -0.95, -0.3))
        v0, kappa, theta, xi = np.exp(x)
        rows.append(dict(date=d, v0=v0, kappa=kappa, theta=theta, xi=xi, rho=rho, status="ok", source="SYNTHETIC"))
    return pd.DataFrame(rows)


def fubini_study(a, b) -> float:
    return float(np.arccos(np.clip(abs(np.dot(a, b)), 0.0, 1.0)))


def augment(states: np.ndarray, count: int, seed: int = 0, radius_quantile: float = 0.75) -> np.ndarray:
    """`count` extra states near the historical ones, as in the paper's historical-local set:
    each is a smooth multiplicative perturbation of a random anchor, moved to a Fubini-Study
    distance drawn uniformly from 10 % to 100 % of a radius. The radius is the given quantile of
    the distances between consecutive historical states. Amplitudes stay real and non-negative.
    """
    rng = np.random.default_rng(seed)
    steps = [fubini_study(states[i], states[i + 1]) for i in range(len(states) - 1)]
    radius = float(np.quantile(steps, radius_quantile))
    dim = states.shape[1]
    grid = np.linspace(0, 1, dim)
    out = []
    while len(out) < count:
        a = states[rng.integers(len(states))]
        noise = sum(rng.normal() / k * np.cos(np.pi * k * grid + rng.uniform(0, 2 * np.pi)) for k in range(1, 6))
        b = a * np.exp(0.5 * noise)
        b /= np.linalg.norm(b)
        v = b - np.dot(a, b) * a
        if np.linalg.norm(v) < 1e-12:
            continue
        v /= np.linalg.norm(v)
        angle = rng.uniform(0.1, 1.0) * radius
        new = np.clip(np.cos(angle) * a + np.sin(angle) * v, 0, None)
        out.append(new / np.linalg.norm(new))
    return np.array(out)


def build_training_sets(calibrations, out_dir, *, qubits=AVAILABLE_QUBITS, target: float = DEFAULT_TARGET,
                        maturity: float = 1.0, n_days: int | None = 150, end=None, n_augment: int = 0,
                        seed: int = 0, verbose: bool = True) -> pd.DataFrame:
    """Write train_n<n>.npz for every n in `qubits`; return a per-state summary table."""
    cal = load_calibrations(calibrations, n_days, end)
    if cal.empty:
        raise ValueError("no usable calibrations")
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    per_n = {n: [] for n in qubits}
    summary, kept = [], []
    for row in cal.itertuples():
        try:
            p = HestonParams(*(float(getattr(row, c)) for c in PARAM_COLUMNS))
            dens = Density(p, maturity)
            decisions = {n: decide(p, maturity, target=target, n_qubits=n, dens=dens) for n in qubits}
        except (ArithmeticError, ValueError) as exc:
            summary.append(dict(date=row.date, status=f"failed: {exc}"[:200]))
            continue
        kept.append(row)
        first = next(iter(decisions.values()))
        summary.append(dict(date=row.date, status="ok", rule_qubits=first.rule_qubits, left=first.left,
                            right=first.right, fisher_over_sigma=first.fisher_width / first.sigma,
                            **{f"encoding_n{n}": d.register.encoding for n, d in decisions.items()}))
        for n, d in decisions.items():          # keep numbers only: a Decision holds the whole density
            r = d.register
            per_n[n].append(dict(amplitudes=d.amplitudes, left=d.left, right=d.right, truncation=r.truncation,
                                 resolution=r.resolution, encoding=r.encoding, rule_qubits=d.rule_qubits))
    source = str(cal["source"].iloc[0]) if "source" in cal.columns else "unknown"
    for n, recs in per_n.items():
        amps = np.array([r["amplitudes"] for r in recs])
        historical = np.ones(len(amps), dtype=bool)
        if n_augment:
            extra = augment(amps, n_augment, seed + n)
            amps = np.concatenate([amps, extra]); historical = np.concatenate([historical, np.zeros(len(extra), bool)])
        column = lambda key: np.array([r[key] for r in recs])
        np.savez_compressed(
            out_dir / f"train_n{n}.npz", amplitudes=amps, historical=historical, n_qubits=n, target=target,
            maturity=maturity, source=source,
            dates=np.array([str(r.date) for r in kept]),
            params=np.array([[getattr(r, c) for c in PARAM_COLUMNS] for r in kept], dtype=float),
            left=column("left"), right=column("right"), truncation=column("truncation"),
            resolution=column("resolution"), encoding=column("encoding"), rule_qubits=column("rule_qubits"))
        if verbose:
            print(f"n = {n:2d}: {len(recs)} calibrated + {int((~historical).sum())} augmented states "
                  f"-> {out_dir / f'train_n{n}.npz'}", flush=True)
    table = pd.DataFrame(summary)
    table.to_csv(out_dir / "summary.csv", index=False)
    return table
