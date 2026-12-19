"""Command line: python -m hsp <command> ...

    decide      window and qubits for a parameterisation (no circuit)
    prepare     full pipeline: decision, angles, explicit circuit, fidelity
    calibrate   Heston calibrations for the last N trading days (needs a market data source)
    build-data  training sets per register size from a calibration table
    train       train the network for one register size (needs PyTorch)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from .decide import AVAILABLE_QUBITS, DEFAULT_TARGET, decide
from .heston import HestonParams


def _add_state_args(q):
    for name in ("v0", "kappa", "theta", "xi", "rho"):
        q.add_argument(f"--{name}", type=float, required=True)
    q.add_argument("--maturity", type=float, default=1.0, help="years (default 1)")
    q.add_argument("--target", type=float, default=DEFAULT_TARGET, help="end-to-end infidelity target (default 1e-3)")
    q.add_argument("--window", type=float, nargs=2, metavar=("LEFT", "RIGHT"),
                   help="optional cutoff window in log-return units; chosen by rule if omitted")
    q.add_argument("--qubits", type=int, default=None, help="force the register size")
    q.add_argument("--drift", type=float, default=0.0)


def _params(a):
    return HestonParams(a.v0, a.kappa, a.theta, a.xi, a.rho)


def _show(d):
    for k, v in d.items():
        print(f"{k:24s} {v:.6g}" if isinstance(v, float) else f"{k:24s} {v}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m hsp", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("decide", help="window and qubits only")
    _add_state_args(q)

    q = sub.add_parser("prepare", help="decision, angles, circuit and fidelity")
    _add_state_args(q)
    q.add_argument("--models", default="models")
    q.add_argument("--angles-from", choices=("auto", "network", "optimiser"), default="auto")
    q.add_argument("--refine", type=int, default=0, help="optimiser iterations applied to the network's angles")
    q.add_argument("--qasm", help="write the circuit as OpenQASM 2.0 to this file")
    q.add_argument("--json", help="write angles, gates, state and summary to this file")
    q.add_argument("--print-gates", action="store_true")

    q = sub.add_parser("calibrate", help="calibrate the last N trading days")
    q.add_argument("--end", default=date.today().isoformat())
    q.add_argument("--days", type=int, default=150)
    q.add_argument("--source", default=None, help="placeholder (default), csv or onetick")
    q.add_argument("--market-dir", default=None)
    q.add_argument("--from-index", action="store_true", help="estimate from S&P 500 and VIX closes instead of options")
    q.add_argument("--out", default="data/calibrations/heston_calibrations.csv")

    q = sub.add_parser("build-data", help="training sets per register size")
    q.add_argument("--calibrations", default="data/calibrations/heston_calibrations.csv")
    q.add_argument("--synthetic", action="store_true", help="use SYNTHETIC parameter paths (smoke test only)")
    q.add_argument("--out", default="data/training")
    q.add_argument("--days", type=int, default=150)
    q.add_argument("--end", default=None)
    q.add_argument("--target", type=float, default=DEFAULT_TARGET)
    q.add_argument("--maturity", type=float, default=1.0)
    q.add_argument("--augment", type=int, default=0, help="extra perturbed states per register (paper: 850)")
    q.add_argument("--qubits", type=int, nargs="+", default=list(AVAILABLE_QUBITS))

    q = sub.add_parser("train", help="train the network for one or all register sizes")
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument("--n", type=int)
    g.add_argument("--all", action="store_true")
    q.add_argument("--data", default="data/training")
    q.add_argument("--models", default="models")
    q.add_argument("--epochs", type=int, default=100)
    q.add_argument("--lr", type=float, default=3e-3)
    q.add_argument("--batch-size", type=int, default=64)
    q.add_argument("--holdout", type=int, default=0, help="keep the last k days out of training and report on them")
    q.add_argument("--device", default="cpu")

    a = ap.parse_args(argv)

    if a.cmd == "decide":
        d = decide(_params(a), a.maturity, target=a.target, window=a.window, n_qubits=a.qubits, drift=a.drift)
        _show(d.summary())
        return 0 if d.status == "ok" else 1

    if a.cmd == "prepare":
        from .prepare import prepare_state
        out = prepare_state(_params(a), a.maturity, window=a.window, target=a.target, n_qubits=a.qubits,
                            drift=a.drift, models_dir=a.models, angles_from=a.angles_from, refine=a.refine)
        _show(out.summary())
        if a.print_gates:
            for g_ in out.gates:
                print(*g_)
        if a.qasm:
            Path(a.qasm).write_text(out.qasm)
        if a.json:
            Path(a.json).write_text(out.to_json())
        return 0 if out.met_target else 1

    if a.cmd == "calibrate":
        from datetime import timedelta
        from .calibrate import calibrate_history, estimate_from_index
        from .market import get_source
        src = get_source(a.source, a.market_dir)
        end = date.fromisoformat(a.end)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        if a.from_index:
            closes = src.index_closes(end - timedelta(days=int((a.days + 260) * 1.5)), end)
            df = estimate_from_index(closes).tail(a.days)
            df.to_csv(a.out, index=False)
        else:
            df = calibrate_history(src, end, a.days, a.out)
        print(f"{int((df['status'] == 'ok').sum())} calibrations written to {a.out}")
        return 0

    if a.cmd == "build-data":
        from .dataset import build_training_sets, synthetic_calibrations
        if a.synthetic:
            print("WARNING: using SYNTHETIC calibrations. These are not market data.", file=sys.stderr)
            cal = synthetic_calibrations(a.days, a.end or "2026-12-18")
        else:
            cal = a.calibrations
        table = build_training_sets(cal, a.out, qubits=a.qubits, target=a.target, maturity=a.maturity,
                                    n_days=a.days, end=a.end, n_augment=a.augment)
        ok = table[table["status"] == "ok"]
        print(f"{len(ok)} states; qubits the rule would choose:",
              json.dumps({int(k): int(v) for k, v in ok["rule_qubits"].value_counts().sort_index().items()}))
        return 0

    if a.cmd == "train":
        from .train import train
        for n in (AVAILABLE_QUBITS if a.all else [a.n]):
            train(n, a.data, a.models, epochs=a.epochs, lr=a.lr, batch_size=a.batch_size, holdout=a.holdout,
                  device=a.device)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
