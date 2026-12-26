# heston-stateprep

Automated quantum state preparation for Heston terminal distributions.

A Heston parameterisation goes in. The cutoff window and the number of qubits are decided by
rule, the neural network for that register size predicts the angles of a fixed 18-layer
circuit, and the explicit circuit, the prepared state and its fidelity come out. Nothing is
decided by hand and nothing is tuned per state.

```python
from hsp import HestonParams, prepare_state

out = prepare_state(HestonParams(v0=0.0127, kappa=3.08, theta=0.025, xi=0.552, rho=-0.71))

out.decision.summary()     # window, qubits, truncation / resolution / encoding loss, status
out.angles                 # (19, n, 2): [rotation layer, qubit, (Ry angle, Rz angle)]
out.gates                  # ordered ("rz"|"ry", qubit, angle) and ("cx", control, target)
out.qasm                   # the same circuit as OpenQASM 2.0
out.state                  # the 2^n complex amplitudes the circuit prepares
out.fidelity_register      # fidelity with the target register state
out.fidelity_end_to_end    # fidelity with the exact continuous Heston state
```

## Current state

| Part | State |
|---|---|
| Calibrations | 751 trading days, 27 Dec 2023 to 23 Dec 2026, in `data/calibrations/heston_calibrations.csv`. Estimated from S&P 500 daily closes only (method `returns`, section 5) |
| Training sets | Built for the last 150 of those days (21 May to 23 Dec 2026), one per register size, in `data/training/` |
| Networks | **Not trained yet.** Run `python -m hsp train --all` (needs PyTorch). The network and training code has not been executed; run `pytest tests/test_network.py` first |
| Market data | Read from files in `data/market/`. The raw S&P 500 file is not committed (it is licensed data); download `SP500.csv` from FRED to rerun the calibration. A provider API (`OneTickSource`) is an empty stub |
| Option-chain calibration | Implemented and tested on generated prices; not yet run on market quotes, since no option data is connected |

Until a network exists for a register, `prepare_state` fits the angles for the requested state
directly and reports `method = "optimiser"`.

## Contents

1. [How the product is built](#1-how-the-product-is-built)
2. [Installation](#2-installation)
3. [Quick start](#3-quick-start)
4. [Stage 1: market data](#4-stage-1-market-data)
5. [Stage 2: calibration](#5-stage-2-calibration)
6. [Stage 3: discretisation](#6-stage-3-discretisation)
7. [Stage 4: decisions](#7-stage-4-decisions)
8. [Stage 5: the circuit](#8-stage-5-the-circuit)
9. [Stage 6: training data](#9-stage-6-training-data)
10. [Stage 7: networks and training](#10-stage-7-networks-and-training)
11. [Stage 8: preparing a state](#11-stage-8-preparing-a-state)
12. [Command line reference](#12-command-line-reference)
13. [Conventions](#13-conventions)
14. [Testing](#14-testing)
15. [Limits](#15-limits)

---

## 1. How the product is built

The product has two halves. The **offline half** runs occasionally and produces trained
networks. The **online half** runs per request and uses them.

```
OFFLINE (retrain when the market regime moves)

  market data ──> calibration ──> training data ──> training
  option chains   150 daily        one set per       one network per
  per day         Heston fits      register size     register size
  market.py       calibrate.py     dataset.py        network.py, train.py


ONLINE (per request, about a second)

  Heston parameters (+ optional window)
        │
        ▼
  density ──> decision ──> amplitudes ──> network ──> circuit ──> fidelity
  discretise.py  decide.py   2^n values    angles      gates,      measured
                 window, n                 for that n  QASM        exactly
        └──────────────────── prepare.py ────────────────────┘
```

Three ideas hold it together.

**The depth is fixed; the register is not.** The circuit is always the same 18-layer staircase.
What varies per state is the cutoff window and the number of qubits. Those two decisions are
made by closed-form rules from the density alone, before any circuit exists, so they can be
automated and they never involve trial and error.

**One network per register size.** A network maps amplitudes to angles for one fixed circuit,
so each register size from 6 to 11 qubits has its own network. The decision rule picks the
register; the register picks the network.

**Every answer carries its own verdict.** The output always reports the encoding loss, the
circuit infidelity, the end-to-end fidelity against the exact continuous state, and a status.
A state the system cannot prepare well is reported as such, not returned silently.

### Repository layout

```
hsp/
  heston.py       parameters, characteristic function, moments
  discretise.py   density by Fourier inversion, windows, Fisher width, register encoding
  decide.py       window and qubit rule, status
  circuit.py      18-layer circuit: simulator, gate list, OpenQASM, direct angle optimiser
  network.py      angle-predicting network (PyTorch)
  train.py        training loop
  market.py       market data sources
  calibrate.py    option-chain calibration, index-based estimate
  dataset.py      training sets per register size
  prepare.py      prepare_state: the entry point
  __main__.py     command line
data/
  market/         option chains and index closes
  calibrations/   heston_calibrations.csv
  training/       train_n6.npz ... train_n11.npz, summary.csv
models/           angle_net_n6.pt ... angle_net_n11.pt
tests/
```

---

## 2. Installation

```bash
git clone <this repository> && cd heston-stateprep
pip install -e .            # numpy, scipy, pandas
pip install torch           # needed for the networks (training and prediction)
pip install pytest && pytest
```

Python 3.9 or later. Everything except `network.py` and `train.py` runs without PyTorch.

---

## 3. Quick start

The full pipeline, from market data to a prepared state:

```bash
# 1. calibrate every day the data in data/market supports
python -m hsp calibrate

# 2. build one training set per register size (6 to 11 qubits) from the last 150 days,
#    on the 99.9 % rule window
python -m hsp build-data

# 3. train one network per register size, holding out the most recent 30 days
python -m hsp train --all --holdout 30

# 4. prepare a state
python -m hsp prepare --v0 0.0127 --kappa 3.08 --theta 0.025 --xi 0.552 --rho -0.71 \
       --qasm circuit.qasm --json result.json
```

Steps 1 to 3 are the offline half. Step 4 is all a user of the trained product runs. The
outputs of steps 1 and 2 are already in the repository, so you can start at step 3.

---

## 4. Stage 1: market data

`hsp/market.py` supplies end-of-day S&P 500 index option chains and index closes through one
interface, `MarketDataSource`:

| Method | Returns |
|---|---|
| `trading_days(end, n)` | the last `n` trading days up to `end`, oldest first |
| `option_chain(day)` | one row per option contract for that day |
| `index_closes(start, end)` | daily closes: `date, spx, vix` |

### Sources

| Name | Class | State |
|---|---|---|
| `csv` (default) | `CsvFolderSource` | working: reads files from a folder |
| `onetick` | `OneTickSource` | not implemented: an empty stub that raises an error |

Select a source with `--source` or the environment variable `HSP_MARKET_SOURCE`. The folder
for the `csv` source is `--market-dir` or `HSP_MARKET_DIR` (default `data/market`). Provider
credentials, when a provider is added, must come from the environment and never from the
repository.

### Files the csv source reads

Index closes, in either of two layouts:

- `data/market/SP500.csv` and optionally `data/market/VIXCLS.csv`, exactly as downloaded from
  FRED (two columns: a date and a value; blank values on holidays are skipped).
- `data/market/index.csv` with columns `date, spx, vix`, the VIX in index points (17.3, not 0.173).

Option chains, `data/market/options/YYYY-MM-DD.csv` (or `.parquet`), one file per quote date:

| Column | Meaning |
|---|---|
| `quote_date` | date of the quote |
| `expiry` | expiry date |
| `strike` | strike price |
| `option_type` | `C` or `P` |
| `bid`, `ask` | end-of-day quotes |
| `forward`, `discount` | optional; inferred from put-call parity when absent |

Everything under `data/market/` is ignored by git, because index and option data are licensed.

### Adding a provider

Subclass `MarketDataSource`, implement the three methods, and add one line to `get_source`.
Nothing downstream changes.

---

## 5. Stage 2: calibration

`hsp/calibrate.py` turns market data into one Heston parameter set per trading day.

```bash
python -m hsp calibrate                     # picks the best method the data supports
python -m hsp calibrate --method returns    # or name it
```

writes `data/calibrations/heston_calibrations.csv` with columns
`date, v0, kappa, theta, xi, rho, status, source` plus method-specific diagnostics.

### Three methods

| Method | Data needed | What it is | Quality |
|---|---|---|---|
| `options` | daily option chains | least-squares fit of Heston prices to quotes | the standard; matches the 2013 dataset of the paper |
| `index` | S&P 500 and VIX closes | `v0` from the VIX, the rest from the variance series | rough |
| `returns` | S&P 500 closes only | a GARCH model of daily returns, mapped to Heston | roughest; **the method used for the calibrations in this repository** |

`--method auto` (the default) uses `options` if chain files exist, otherwise `index` if a VIX
series is present, otherwise `returns`. The three methods do not agree with each other:
`options` gives risk-neutral parameters, `returns` gives real-world ones.

### `returns`: what the repository's calibrations are

For each date, a GJR-GARCH(1,1) model is fitted by quasi-maximum likelihood to the trailing
504 trading days of demeaned daily log returns,

```
h[t+1] = omega + (alpha + gamma * [r[t] < 0]) * r[t]^2 + beta * h[t]
```

and mapped to Heston by matching, at the long-run variance level and with `dt = 1/252`, the
drift, the variance and the return correlation of the one-day change in variance:

| Parameter | From the fitted model |
|---|---|
| `theta` | `mean(r^2) / dt` |
| `kappa` | `(1 - alpha - gamma/2 - beta) / dt` |
| `xi` | `sqrt(c * theta / dt)`, with `c = 3 (alpha^2 + alpha gamma + gamma^2/2) - (alpha + gamma/2)^2` |
| `rho` | `-0.798 * gamma / sqrt(c)` |
| `v0` | `h[T] / dt`, the model's variance forecast for the next day |

`kappa`, `theta`, `xi` and `rho` change slowly from day to day because they come from the whole
window; `v0` changes daily. The first 504 returns of the data produce no calibration: the
S&P 500 file covers 23 Dec 2021 to 23 Dec 2026 (1,255 closes), which gives 751 calibrated days
from 27 Dec 2023.

**How accurate it is.** On 240 simulated Heston paths with known parameters (four parameter
sets, 504-day window), the estimate divided by the truth had these medians and interquartile
ranges:

| Parameter | Median | Interquartile range |
|---|---|---|
| `kappa` | 0.78 | 0.47 to 1.47 |
| `theta` | 0.86 | 0.59 to 1.23 |
| `xi` | 1.18 | 1.00 to 1.38 |
| `v0` | 0.98 | 0.67 to 1.62 |
| `rho` | 0.08 closer to zero | 0.00 to 0.18 closer to zero |

So each parameter is within roughly a factor of 1.5 of the truth half of the time, with `xi`
somewhat overstated and `kappa` somewhat understated. This is far looser than an option-chain
fit.

**What it gave on the market data.**

- `rho` sits at -0.714 on almost every day. That is the most negative value the mapping can
  produce (it is reached when `alpha = 0`), so read it as "strong leverage, at the limit of the
  method" and not as a measured -0.714.
- `kappa` is high in the recent period (9 to 16 over the last 150 days): in this sample volatility
  spikes died out within weeks. Option-implied values are typically lower.
- Because `kappa` is high, the one-year distribution depends only weakly on the day's `v0`, so
  the 150 training states are close to one another: the median fidelity between any two of them
  is 0.9991 and the lowest is 0.94. A network trained on them covers a narrow region.

Treat these calibrations as a market-driven stand-in that lets the whole pipeline run, not as
market-quality parameters. They are real-world-measure estimates, whereas option-chain
calibration gives risk-neutral ones.

| Setting | Default | Where |
|---|---|---|
| Window | 504 trading days | `--window` |

Extra columns: `alpha`, `gamma`, `beta` (the fitted model) and `at_bound` (`True` when the
fitted persistence is at its upper limit, so `kappa` is not identified).

### `options`

1. **Clean the chain.** Keep quotes with a positive bid and `ask >= bid`.
2. **Forward and discount per expiry.** Taken from the chain if present; otherwise from a
   linear fit of call minus put mid prices against strike (put-call parity).
3. **Out-of-the-money quotes only.** Puts below the forward and calls above it, converted to
   equivalent call prices.
4. **Price with Heston.** Lewis single-integral formula, 256-point Gauss-Legendre quadrature.
5. **Fit.** Bounded least squares on price errors divided by Black vega, which approximates
   implied-volatility errors. Each day starts from the previous day's parameters, with three
   further starting points tried if the fit is worse than 5 volatility basis points.

| Setting | Default | Where |
|---|---|---|
| Shortest expiry used | 7 days | `min_days` in `calibrate_chain` |
| Longest expiry used | 2 years | `max_years` |
| Strike range | 0.6 to 1.4 times the forward | `moneyness` |
| Parameter bounds, lower | v0 1e-4, kappa 0.05, theta 1e-4, xi 0.02, rho -0.99 | `LOWER` |
| Parameter bounds, upper | v0 2, kappa 20, theta 2, xi 5, rho 0.5 | `UPPER` |
| First starting point | 0.04, 2.0, 0.04, 0.5, -0.7 | `DEFAULT_START` |

Diagnostics: `rmse_iv` is the root-mean-square fit error in implied-volatility units (0.002 =
20 basis points); `at_bound = True` means a parameter stopped at a bound and the day is
unreliable. This method recovers known parameters from generated option prices, with and
without noise. It has not yet been run on market quotes.

### `index`

`v0 = (VIX/100)^2`; `kappa`, `theta` and `xi` from a regression of daily variance changes over
a trailing 252-day window; `rho` from the correlation of returns with variance shocks.

### Common settings

| Setting | Default | Flag |
|---|---|---|
| Last date considered | today | `--end` |
| Keep only the last N days | all | `--days` |
| Output file | `data/calibrations/heston_calibrations.csv` | `--out` |

---

## 6. Stage 3: discretisation

`hsp/discretise.py` turns a parameterisation into the amplitudes of an n-qubit register.

```python
from hsp import HestonParams, Density

d = Density(HestonParams(0.0127, 3.08, 0.025, 0.552, -0.71), maturity=1.0)
left, right = d.window(5e-5)          # equal-tailed window leaving 5e-5 outside
reg = d.encode(8, left, right)        # 8-qubit register on that window

reg.amplitudes      # sqrt(p_j), the target state: real, non-negative, unit norm
reg.truncation      # probability outside the window
reg.resolution      # infidelity from binning, inside the window
reg.encoding        # both together: what the register loses before any circuit
d.fisher_width()    # the length scale that sets the number of qubits
```

### Method

1. **Density.** The characteristic function of the terminal log-return is inverted by FFT on
   2^18 points. The grid is centred on the exact mean and sized from a coarse first pass.
2. **Checks.** The density is accepted only if its mass, mean and standard deviation match the
   exact values to 2e-4, it has no negative values beyond 1e-6 of its peak, and the
   characteristic function has decayed below 1e-6 at the highest frequency used. Otherwise the
   grid is doubled, up to 2^21 points, and if the checks still fail an `ArithmeticError` is
   raised. A density is never silently approximated.
3. **Bins.** The window is split into `2^n` equal bins. Bin probabilities come from a
   fourth-order cumulative integral of the density, renormalised over the window.
4. **Loss.** The register is compared with the exact continuous amplitude `sqrt(f)`, so the
   reported loss is meaningful across different register sizes and windows.

### Settings

| Setting | Default | Meaning |
|---|---|---|
| `maturity` | 1.0 | years |
| `drift` | 0.0 | a drift only translates the density by `drift * maturity` |
| `points` | 2^18 | FFT grid size |
| `max_points` | 2^21 | largest grid tried before giving up |
| `tol` | 2e-4 | tolerance of the accuracy checks |

### Legacy fixed window

`discretize_pdf(p, maturity=1.0, n_qubits=8, cutoff=2.5, drift=0.05)` reproduces the convention
of the earlier `heston-nn` repository: a symmetric window `[-cutoff, cutoff]` and 8 qubits.

---

## 7. Stage 4: decisions

`hsp/decide.py` chooses the window and the number of qubits. The depth is fixed, so these are
the only two decisions.

```python
from hsp import decide
d = decide(params)                          # rule chooses window and qubits
d = decide(params, window=(-1.5, 0.5))      # your window; rule chooses qubits
d = decide(params, n_qubits=8)              # force the register
d.summary()
```

### The rule

Let `target` be the end-to-end infidelity you accept (default 1e-3, that is 99.9 % fidelity).

| Step | Rule | At the default target |
|---|---|---|
| Register budget | half of the target | 5e-4 |
| Window | equal-tailed, leaving 10 % of the register budget outside | 5e-5 outside |
| Qubits | smallest `n` with `(h / w_F)^2 / 48 <=` the rest of the budget, `h = width / 2^n` | at least 6.8 bins per Fisher width |
| Restriction | `n` is clamped to the registers that have a network | 6 to 11 |

`w_F` is the Fisher width of the density, `1 / sqrt(integral f'^2 / f)`: the length over which
the amplitude changes. It equals the standard deviation for a Gaussian and is smaller for
peaked, fat-tailed densities, which is why those need more qubits. The law
`resolution loss = (h / w_F)^2 / 48` and the rule are derived and validated in Section 5 of the
paper.

With a window you supply, the truncated mass is whatever your window leaves outside, and the
resolution budget is the register budget minus that.

### Settings

| Setting | Default | Where |
|---|---|---|
| End-to-end target | 1e-3 | `target=` / `--target` |
| Register share of the target | 0.5 | `REGISTER_SHARE` |
| Tail share of the register budget | 0.1 | `TAIL_SHARE` |
| Registers available | 6, 7, 8, 9, 10, 11 | `AVAILABLE_QUBITS` |

The two shares are design choices. Lowering `REGISTER_SHARE` leaves more of the target to the
circuit at the cost of more qubits.

### Status

| Status | Meaning | What to do |
|---|---|---|
| `ok` | the register meets its budget | nothing |
| `more_qubits_needed` | the rule asks for more than 11 qubits, or the forced register is too coarse | relax the target, or train a larger register |
| `window_too_narrow` | your window leaves more outside than the register budget allows | widen the window or relax the target |

`rule_qubits` in the summary is what the rule asked for before the clamp, so you can see how far
a state is from the available registers.

### Typical outcomes at the default target

| State | `w_F / sigma` | Qubits |
|---|---|---|
| Near-Gaussian, calm markets | 0.6 and above | 6 to 8 |
| Moderately fat-tailed | 0.3 to 0.6 | 7 to 9 |
| Strongly fat-tailed | 0.1 to 0.3 | 8 to 10 |
| Crisis calibrations | below 0.1 | 11 or more |

---

## 8. Stage 5: the circuit

`hsp/circuit.py` defines the one circuit every network is trained for.

```
|0...0>  ──  R  ──  [ CNOT chain  ──  R ]  x 18

R           on every qubit: Ry(a) Rz(b), with Rz applied first
CNOT chain  CNOT(0 -> 1), CNOT(1 -> 2), ..., CNOT(n-2 -> n-1), in that order
```

| Qubits | Angles `2 n 19` | CNOTs `18 (n - 1)` |
|---|---|---|
| 6 | 228 | 90 |
| 7 | 266 | 108 |
| 8 | 304 | 126 |
| 9 | 342 | 144 |
| 10 | 380 | 162 |
| 11 | 418 | 180 |

Angles are stored with shape `(19, n, 2)`: `[rotation layer, qubit, (Ry angle, Rz angle)]`.

| Function | Purpose |
|---|---|
| `simulate(angles, n)` | exact state vector; works on numpy arrays and on torch tensors |
| `gate_list(angles, n)` | the circuit as an ordered list of gates |
| `to_qasm(angles, n)` | OpenQASM 2.0 text |
| `infidelity_and_gradient(angles, target, n)` | loss and analytic gradient for one target |
| `optimise_angles(target, n, init=None)` | fit the angles to one state directly with L-BFGS |

The direct optimiser is not part of the normal path. It exists to polish a network's angles
(`refine`), to prepare a state the network handles badly, and as a reference for what the
circuit can reach. It takes about 1 s at 6 qubits and about 30 s at 11.

---

## 9. Stage 6: training data

`hsp/dataset.py` builds one training set per register size from the calibration table.

```bash
python -m hsp build-data                       # 150 days, 6 to 11 qubits, 99.9 % rule window
python -m hsp build-data --augment 850         # add 850 perturbed states per register
```

For each calibrated day the density is computed once. For each register size the state is then
encoded on the rule window for the target. Every register size therefore sees the same 150
days, on the same windows, at its own resolution.

Output, in `data/training/`:

- `train_n<n>.npz` with arrays `amplitudes (states, 2^n)`, `historical`, `dates`, `params`,
  `left`, `right`, `truncation`, `resolution`, `encoding`, `rule_qubits`, and the scalars
  `n_qubits`, `target`, `maturity`, `source`.
- `summary.csv` with one row per day: the window, `w_F / sigma`, the register the rule would
  choose, and the encoding loss at each register size.

`rule_qubits` tells you which register each day belongs to under the decision rule. A network
for a register that few days are assigned to is trained mostly on states that, in use, would be
routed elsewhere; check `summary.csv` before deciding which registers are worth training.

**In the current data the rule assigns all 150 days to 7 qubits** (over all 751 calibrated days:
7 qubits for 642, 6 for 105 and 8 for 4). The 7-qubit network is therefore the one that will be
used for states like these. The other five are still trained on the same 150 days at their own
resolution, and are used when a state, a tighter target or a user-supplied window calls for a
different register.

To train on every calibrated day instead of the last 150, run `python -m hsp build-data --days 0`.

### Settings

| Setting | Default | Flag |
|---|---|---|
| Calibration table | `data/calibrations/heston_calibrations.csv` | `--calibrations` |
| Days used | last 150 | `--days` |
| End date | last date in the table | `--end` |
| Fidelity target for the window | 1e-3 | `--target` |
| Maturity | 1 year | `--maturity` |
| Register sizes | 6 to 11 | `--qubits` |
| Augmented states per register | 0 | `--augment` |
| Output folder | `data/training` | `--out` |

### Augmentation

With `--augment N`, `N` extra states are generated near the calibrated ones, as in the paper's
historical-local training set. Each is a smooth multiplicative perturbation of a randomly
chosen calibrated state, moved to a Fubini-Study distance drawn uniformly between 10 % and
100 % of a radius. The radius is the 75th percentile of the distances between consecutive
calibrated days. Amplitudes stay real and non-negative. Augmented states are marked
`historical = False` and are never used as holdout.

---

## 10. Stage 7: networks and training

`hsp/network.py` defines the network; `hsp/train.py` trains it.

```bash
python -m hsp train --n 8                       # one register
python -m hsp train --all --holdout 30          # all six, reporting on the last 30 days
```

### Architecture

| Layer | Size |
|---|---|
| Input | `2^n` amplitudes of the target state |
| Hidden | 512 units, tanh |
| Output | `2 n 19` circuit angles |

The loss is the infidelity `1 - |<target | circuit(angles)>|^2`, averaged over the batch. The
circuit is simulated inside the loss with the same code as the reference simulator, so
gradients pass through it to the network weights. Weights are saved as
`models/angle_net_n<n>.pt` together with the training summary.

### Settings

| Setting | Default | Flag |
|---|---|---|
| Epochs | 100 | `--epochs` |
| Optimiser | Adam | |
| Learning rate | 3e-3 | `--lr` |
| Batch size | 64 | `--batch-size` |
| Weight decay | 1e-5 | `weight_decay=` in `train()` |
| Hidden units | 512 | `HIDDEN` in `network.py` |
| Holdout | 0 days | `--holdout` |
| Random seed | 0 | `seed=` in `train()` |
| Device | cpu | `--device` |
| Precision | float64 | |

The learning rate, batch size, weight decay and hidden size follow the paper. The paper trained
10 epochs on 1,000 states, about 160 gradient steps. With 150 states the same number of steps
is about 55 epochs, hence the default of 100. With `--augment 850` in the previous stage, 10 to
20 epochs is the comparable setting.

### Holdout

`--holdout k` removes the most recent `k` calibrated days from training and reports the
network's fidelity on them. This is the out-of-sample test that matters for use: it asks
whether a network trained on the past prepares the days that follow.

### Reading the result

Training prints, and stores in the model file, for the training set and the holdout:

| Field | Meaning |
|---|---|
| `mean`, `min` | mean and worst fidelity |
| `share_above_0_99` | fraction of states at 99 % fidelity or better |
| `share_above_0_999` | fraction at 99.9 % or better |

A network is fit for use at the default target when its holdout fidelities sit at or above
about 0.9995, since the circuit has half of the 1e-3 target to spend.

### When to retrain

Retrain when the fidelities reported by `prepare` on new days drift down, or after a change of
market regime. The offline pipeline (calibrate, build-data, train) is three commands and can be
scheduled.

---

## 11. Stage 8: preparing a state

`hsp/prepare.py` is the entry point.

```python
from hsp import HestonParams, prepare_state

p = HestonParams(v0=0.0127, kappa=3.08, theta=0.025, xi=0.552, rho=-0.71)

out = prepare_state(p)                              # everything decided by rule
out = prepare_state(p, window=(-1.5, 0.5))          # your cutoff window
out = prepare_state(p, target=1e-4)                 # tighter target
out = prepare_state(p, maturity=0.25)               # three-month horizon
out = prepare_state(p, refine=300)                  # polish the network's angles
out = prepare_state(p, angles_from="optimiser")     # no network: fit this state directly
```

### Settings

| Argument | Default | Meaning |
|---|---|---|
| `p` | required | `HestonParams(v0, kappa, theta, xi, rho)` |
| `maturity` | 1.0 | years |
| `window` | `None` | `(left, right)` in log-return units; chosen by rule when omitted |
| `target` | 1e-3 | end-to-end infidelity accepted |
| `n_qubits` | `None` | force the register size |
| `drift` | 0.0 | translates the density; pass your window in the same units |
| `models_dir` | `"models"` | where the trained networks are |
| `angles_from` | `"auto"` | `"network"`, `"optimiser"` or `"auto"` (below) |
| `refine` | 0 | optimiser iterations applied to the network's angles |
| `available` | 6 to 11 | registers to choose from |

`angles_from`:

| Value | Behaviour |
|---|---|
| `"network"` | use the trained network for the chosen register; raise an error if it is missing |
| `"optimiser"` | fit the angles to this one state directly; no network involved |
| `"auto"` | use the network; if it is missing, fall back to the optimiser with a warning |

Use `"network"` in production so that a missing model is an error and not a slow fallback.

### What comes back

| Field | Content |
|---|---|
| `decision` | the `Decision`: window, qubits, losses, status, the density and register |
| `angles` | array `(19, n, 2)` |
| `gates` | ordered list of `("rz", q, angle)`, `("ry", q, angle)`, `("cx", control, target)` |
| `qasm` | OpenQASM 2.0 text of the circuit |
| `state` | the `2^n` complex amplitudes the circuit prepares |
| `fidelity_register` | `|<target register state | prepared>|^2`: how well the circuit did |
| `fidelity_end_to_end` | fidelity with the exact continuous Heston state: the product's accuracy |
| `method` | `"network"`, `"network+refine"` or `"optimiser"` |
| `met_target` | whether `1 - fidelity_end_to_end <= target` |
| `summary()` | all of the scalars above as a dictionary |
| `to_json()` | summary, angles, gates, target amplitudes and prepared state as JSON |

### The error budget

The end-to-end infidelity is, to a good approximation, the sum of two parts:

```
end-to-end infidelity  ≈  encoding loss  +  circuit infidelity
                          (truncation + resolution;      (1 - fidelity_register;
                           set by window and qubits)      set by the network)
```

This tells you what to change when a target is missed:

| Symptom | Cause | Remedy |
|---|---|---|
| `encoding` above the register budget | register too coarse or window too narrow | see the status; more qubits or a wider window |
| `circuit_infidelity` large, `encoding` fine | the network is weak on this state | `refine=300`, or retrain with data nearer this state |
| both fine but `met_target` false | the two parts together just exceed the target | relax the target slightly or use `refine` |

---

## 12. Command line reference

Every command is `python -m hsp <command>`; `--help` on any of them lists its flags.

### `decide`

Window and qubits only; no circuit is built.

```bash
python -m hsp decide --v0 0.0127 --kappa 3.08 --theta 0.025 --xi 0.552 --rho -0.71
```

### `prepare`

```bash
python -m hsp prepare --v0 0.0127 --kappa 3.08 --theta 0.025 --xi 0.552 --rho -0.71 \
       [--maturity 1.0] [--target 1e-3] [--window LEFT RIGHT] [--qubits N] [--drift 0.0] \
       [--models models] [--angles-from auto|network|optimiser] [--refine 0] \
       [--qasm circuit.qasm] [--json result.json] [--print-gates]
```

Prints the summary. The exit code is 0 when the target is met and 1 otherwise, so the command
can be used in scripts.

### `calibrate`

```bash
python -m hsp calibrate [--method auto|options|index|returns] [--end YYYY-MM-DD] [--days N] \
       [--window N] [--source csv] [--market-dir data/market] \
       [--out data/calibrations/heston_calibrations.csv]
```

### `build-data`

```bash
python -m hsp build-data [--calibrations FILE] [--out data/training] [--days 150] [--end DATE] \
       [--target 1e-3] [--maturity 1.0] [--augment 0] [--qubits 6 7 8 9 10 11]
```

`--synthetic` replaces the calibration table with made-up parameter paths, labelled
`SYNTHETIC`, for testing the pipeline without market data. Do not train networks for use on it.

### `train`

```bash
python -m hsp train (--n N | --all) [--data data/training] [--models models] [--epochs 100] \
       [--lr 3e-3] [--batch-size 64] [--holdout 0] [--device cpu]
```

---

## 13. Conventions

- **Log-returns.** Windows are in units of `X = log(S_T / S_0)`. With a drift, both the density
  and any window you pass shift by `drift * maturity`.
- **Bins.** Bin `j` of `2^n` covers `[left + j h, left + (j + 1) h)`.
- **Qubit order.** Qubit 0 is the most significant bit of the bin index, so basis state `|j>`
  is bin `j`.
- **OpenQASM.** `to_qasm` writes qubit `q` as `q[n-1-q]` by default, so that in tools where
  `q[0]` is the least significant bit (Qiskit) the basis index is still the bin index. Pass
  `little_endian=False` to keep the labels as they are in this package.
- **Gates.** `Ry(a) = exp(-i a Y / 2)`, `Rz(b) = exp(-i b Z / 2)`.
- **Fidelity.** Always the squared overlap `|<a|b>|^2`.

---

## 14. Testing

```bash
pytest                          # everything
pytest tests/test_core.py       # no PyTorch needed
pytest tests/test_network.py    # the PyTorch parts; skipped if torch is missing
```

`test_core.py` covers the density checks, the resolution law and its bound, drift invariance,
the decision rule (budget met, smallest register, clamping, user windows), the simulator
against dense matrix multiplication, the analytic gradient against finite differences, the
OpenQASM text, end-to-end preparation, the option pricer against Black-Scholes, the calibrator
on prices generated from known parameters, the index-based estimator on a simulated path, the
market sources, and the training-set builder with augmentation.

`test_network.py` checks that the torch simulator matches the numpy one, that torch's gradient
matches the analytic one, model save and load, and a short train-then-prepare run.

---

## 15. Limits

- **Simulation only.** Fidelities are from exact state-vector simulation. Hardware noise and
  gate errors are not modelled.
- **Fidelity, not price.** Accuracy is measured as fidelity with the continuous Heston state.
  The effect on an option price computed from the prepared state is not measured.
- **Up to 11 qubits.** States that need more are reported with `more_qubits_needed` and
  prepared at 11 qubits with the encoding loss stated.
- **Networks are regime-bound.** A network trained on 150 days covers the states near those
  days. Parameters far from the training period can be decided and encoded correctly but
  prepared poorly; `fidelity_register` shows this, and `refine` or `angles_from="optimiser"`
  recovers the circuit's own accuracy at the cost of time.
- **The decision rule was validated on calibrated S&P 500 states** at maturities from one week
  to two years. It rests on a law that holds for any smooth density, but extreme
  parameterisations are outside what was tested.
- **Calibration quality bounds everything.** The calibrations in this repository come from
  index returns alone and are rough (section 5). They imply fast mean reversion, so the states
  built from them are closer to Gaussian and closer to one another than states from
  option-implied parameters such as the 2013 dataset of the paper. Networks trained on them
  learn that narrow region.
