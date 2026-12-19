# heston-stateprep

Automated quantum state preparation for Heston terminal distributions.

A Heston parameterisation goes in. The cutoff window and the number of qubits are decided by
rule, a neural network for that register size predicts the angles of a fixed 18-layer circuit,
and the explicit circuit, the prepared state and its fidelity come out.

```python
from hsp import HestonParams, prepare_state

out = prepare_state(HestonParams(v0=0.0127, kappa=3.08, theta=0.025, xi=0.552, rho=-0.71))
out = prepare_state(params, window=(-1.5, 0.5))      # optional: your own cutoff window

out.decision.summary()     # window, qubits, truncation / resolution / encoding loss, status
out.angles                 # (19, n, 2): [rotation layer, qubit, (Ry angle, Rz angle)]
out.gates                  # ordered ("rz"|"ry", qubit, angle) and ("cx", control, target)
out.qasm                   # the same circuit as OpenQASM 2.0
out.state                  # the 2^n amplitudes the circuit prepares
out.fidelity_register      # against the target register state
out.fidelity_end_to_end    # against the exact continuous Heston state
out.method                 # "network", "network+refine" or "optimiser"
```

```bash
python -m hsp prepare --v0 0.0127 --kappa 3.08 --theta 0.025 --xi 0.552 --rho -0.71 --qasm circuit.qasm
python -m hsp prepare ... --window -1.5 0.5
```

## Status: what works today and what is waiting on you

| Part | State |
|---|---|
| Density, discretisation, decision rule | Done and tested |
| 18-layer circuit: simulator, explicit gates, OpenQASM | Done and tested |
| Direct angle optimiser (used when no network exists) | Done and tested |
| Option-chain calibrator | Done; tested on prices generated from known parameters, not on market quotes |
| **Market data source** | **Placeholder.** `hsp/market.py` raises until a provider is connected |
| **Calibrations for the last 150 days** | **Not generated**: they need the market data |
| **Training sets** | Builder done and tested on synthetic parameters; real sets need the calibrations |
| **Networks and training** | Code written but **never executed** (PyTorch was not available where this was written). Run `pytest tests/test_network.py` first |
| Trained weights | None. You train one network per register size |

Until a network is trained, `prepare_state` falls back to fitting the angles directly for the
one state you asked for and says so (`method == "optimiser"`, with a warning). Pass
`angles_from="network"` to make a missing network an error instead.

## The pipeline, in order

```bash
pip install -e .            # numpy, scipy, pandas
pip install torch           # only for the networks
pytest                      # tests/test_network.py is skipped without torch

# 1. calibrate the last 150 trading days (needs a market data source, see below)
python -m hsp calibrate --end 2026-12-19 --days 150 --source csv --market-dir data/market

# 2. build one training set per register size (6 to 11 qubits), 99.9 % rule window
python -m hsp build-data --calibrations data/calibrations/heston_calibrations.csv

# 3. train one network per register size
python -m hsp train --all --holdout 30

# 4. prepare any state
python -m hsp prepare --v0 ... --kappa ... --theta ... --xi ... --rho ...
```

To exercise steps 2 to 4 before market data exists: `python -m hsp build-data --synthetic`.
That uses made-up parameter paths, labelled `SYNTHETIC` in the output files. Do not train
networks you intend to use on it.

## Connecting market data

`hsp/market.py` defines `MarketDataSource` with three methods: `trading_days`, `option_chain`
and `index_closes`. The default source is a placeholder that raises `MarketDataNotConfigured`.

- **Files you downloaded:** put one option chain per day in `data/market/options/YYYY-MM-DD.csv`
  with columns `quote_date, expiry, strike, option_type, bid, ask` (optionally `forward,
  discount`), and use `--source csv`.
- **A provider API (for example OneTick):** fill in `OneTickSource` in `hsp/market.py`. It is an
  empty stub. Keep credentials in the environment, not in the repository.
- **Index closes only:** `python -m hsp calibrate --from-index` estimates parameters from
  S&P 500 and VIX closes in `data/market/index.csv` (`date, spx, vix`). This is a rough estimate
  from index data, not a fit to option prices.

## Design

**Circuit** (`hsp/circuit.py`). A rotation layer `Ry(a) Rz(b)` on every qubit, then 18 times: a
staircase of CNOTs `0->1, 1->2, ..., n-2->n-1` followed by another rotation layer. That is
`2 n 19` angles and `18 (n - 1)` CNOTs: 304 angles and 126 CNOTs at 8 qubits. Qubit 0 is the
most significant bit, so basis state `|j>` is bin `j`. The OpenQASM export reverses the qubit
labels so that the same holds in Qiskit's convention.

**Decisions** (`hsp/decide.py`). The depth is fixed, so two decisions remain. For an end-to-end
infidelity target (default 1e-3), half is budgeted to the register. The window is equal-tailed
and leaves 10 % of that budget outside. The number of qubits is the smallest `n` whose bin
width satisfies `(h / w_F)^2 / 48 <= ` the rest of the budget, where `w_F` is the Fisher width
of the density. `n` is then restricted to 6 to 11, the registers that have a network. The status
is `ok`, `more_qubits_needed` or `window_too_narrow`. The two budget shares are design choices.

**Networks** (`hsp/network.py`, `hsp/train.py`). One multilayer perceptron per register size:
`2^n` amplitudes, one hidden layer of 512 tanh units, `2 n 19` angles out. The loss is the
infidelity between the target and the state the circuit prepares, differentiated through the
simulator. Weights are saved as `models/angle_net_n<n>.pt`.

**Training data** (`hsp/dataset.py`). For each calibrated day and each `n`, the state on the
rule window for the 99.9 % target. `--augment 850` adds perturbed states near the calibrated
ones, as in the paper's historical-local set; the default is no augmentation.

**Discretisation** (`hsp/discretise.py`). Fourier inversion of the characteristic function with
accuracy checks (mass, moments, decay of the characteristic function); the density is rejected
rather than approximated if a check fails. `discretize_pdf` keeps the earlier repository's
convention (8 qubits, window ±2.5, drift 0.05).

## Known limits

- Fidelity is measured by exact state-vector simulation. No hardware noise is modelled.
- The decision rule was validated for calibrated S&P 500 states (see the paper, Section 5).
  States far outside that range can need more than 11 qubits; the status then says so.
- A network trained on 150 days of one market regime is not expected to cover every Heston
  parameterisation. `fidelity_register` reports what it actually achieved for each state, and
  `refine=N` polishes its angles with N optimiser iterations.
- The direct optimiser takes about 1 s at 6 qubits and about 30 s at 11.
