"""Tests that run without PyTorch."""
import numpy as np
import pandas as pd
import pytest

from hsp import HestonParams, decide, prepare_state, discretize_pdf, Density
from hsp import circuit as C
from hsp.calibrate import (calibrate_chain, estimate_from_index, estimate_from_returns, heston_call,
                           black_call, implied_vol)
from hsp.dataset import build_training_sets, synthetic_calibrations, augment, fubini_study
from hsp.heston import characteristic_function, moments
from hsp.market import MarketDataNotConfigured, get_source, CsvFolderSource

P = HestonParams(0.0127282, 3.0799383, 0.0250317, 0.5516994, -0.710509)      # median of the 2013 calibrations


# ---- density and discretisation ---------------------------------------------------------------
def test_density_checks_and_moments():
    d = Density(P)
    assert d.checks["std_error"] < 1e-5 and d.checks["mass_error"] < 1e-10
    assert abs(characteristic_function(0.0, P, 1.0) - 1) < 1e-14
    mean, sigma = moments(P, 1.0, drift=0.05)
    assert abs(mean - (0.05 + moments(P, 1.0)[0])) < 1e-14 and sigma == pytest.approx(d.sigma, rel=1e-12)


def test_near_gaussian_fisher_width_equals_sigma():
    d = Density(HestonParams(0.04, 5.0, 0.04, 0.02, 0.0))
    assert d.fisher_width() / d.sigma == pytest.approx(1.0, abs=2e-3)


def test_resolution_law_and_bound():
    d = Density(P)
    left, right = d.window(1e-6)
    wf = d.fisher_width(left, right)
    for n in range(4, 13):
        r = d.encode(n, left, right)
        b = wf / r.bin_width
        assert r.resolution <= 1 / (2 * np.pi ** 2 * b ** 2)
        if b >= 6.8:
            assert r.resolution * 48 * b ** 2 == pytest.approx(1.0, abs=0.02)
        assert r.prob.sum() == pytest.approx(1.0) and r.encoding >= r.truncation - 1e-12


def test_drift_only_translates():
    a, b = Density(P, 1.0, 0.0), Density(P, 1.0, 0.05)
    la, ra = a.window(1e-4)
    assert np.allclose(a.encode(8, la, ra).prob, b.encode(8, la + 0.05, ra + 0.05).prob, atol=1e-9)


def test_legacy_fixed_window():
    r = discretize_pdf(P)
    assert r.n_qubits == 8 and (r.left, r.right) == (-2.5, 2.5) and 5e-4 < r.encoding < 1e-3


# ---- decisions --------------------------------------------------------------------------------
def test_decision_meets_budget_and_is_minimal():
    for target in (1e-2, 1e-3, 1e-4):
        d = decide(P, target=target, available=range(3, 15))
        assert d.status == "ok" and d.register.encoding <= d.register_budget
        fewer = d.density.encode(d.n_qubits - 1, d.left, d.right)
        assert fewer.encoding > d.register_budget


def test_decision_restricted_to_available_registers():
    hard = HestonParams(0.5, 1.0, 0.05, 2.5, -0.8)
    d = decide(hard, target=1e-4)
    assert d.n_qubits == 11 and d.rule_qubits > 11 and d.status == "more_qubits_needed"
    easy = decide(HestonParams(0.04, 5.0, 0.04, 0.02, 0.0), target=1e-2)
    assert easy.n_qubits == 6 and easy.rule_qubits < 6 and easy.status == "ok"


def test_user_window():
    d = decide(P, window=(-2.5, 2.5))
    assert (d.left, d.right) == (-2.5, 2.5) and d.status == "ok" and d.register.encoding <= d.register_budget
    narrow = decide(P, window=(-0.2, 0.2))
    assert narrow.status == "window_too_narrow"


# ---- circuit ----------------------------------------------------------------------------------
def test_circuit_counts():
    assert C.n_angles(8) == 304 and C.cnot_count(8) == 126 and C.angle_shape(8) == (19, 8, 2)
    gates = C.gate_list(np.zeros(C.angle_shape(8)), 8)
    assert sum(g[0] == "cx" for g in gates) == 126 and sum(g[0] in ("ry", "rz") for g in gates) == 304


def _dense(a, n):
    eye, psi = np.eye(2), np.zeros(2 ** n, complex)
    psi[0] = 1

    def on(m, q):
        out = np.array([[1.0]])
        for k in range(n):
            out = np.kron(out, m if k == q else eye)
        return out

    def cx(c, t):
        u = np.zeros((2 ** n, 2 ** n))
        for j in range(2 ** n):
            b = [(j >> (n - 1 - k)) & 1 for k in range(n)]
            if b[c]:
                b[t] ^= 1
            u[sum(v << (n - 1 - k) for k, v in enumerate(b)), j] = 1
        return u

    for layer in range(a.shape[0]):
        if layer:
            for q in range(n - 1):
                psi = cx(q, q + 1) @ psi
        for q in range(n):
            al, be = a[layer, q]
            rz = np.diag([np.exp(-0.5j * be), np.exp(0.5j * be)])
            ry = np.array([[np.cos(al / 2), -np.sin(al / 2)], [np.sin(al / 2), np.cos(al / 2)]])
            psi = on(ry @ rz, q) @ psi
    return psi


def test_simulator_against_dense_matrices():
    rng = np.random.default_rng(0)
    for n in (2, 4):
        a = rng.normal(size=C.angle_shape(n))
        assert np.abs(C.simulate(a, n) - _dense(a, n)).max() < 1e-12
    batch = rng.normal(size=(3, C.n_angles(4)))
    assert np.allclose(C.simulate(batch, 4)[1], C.simulate(batch[1], 4))


def test_gradient_against_finite_differences():
    rng = np.random.default_rng(1)
    n = 4
    x = rng.normal(size=C.n_angles(n))
    t = rng.random(2 ** n); t /= np.linalg.norm(t)
    f, g = C.infidelity_and_gradient(x, t, n)
    num = np.array([(C.infidelity_and_gradient(x + 1e-6 * e, t, n)[0]
                     - C.infidelity_and_gradient(x - 1e-6 * e, t, n)[0]) / 2e-6 for e in np.eye(len(x))])
    assert np.abs(num - g).max() < 1e-7 and f == pytest.approx(1 - C.fidelity(t, C.simulate(x, n)))


def test_qasm_text():
    a = np.arange(C.n_angles(3), dtype=float).reshape(C.angle_shape(3)) / 100
    lines = C.to_qasm(a, 3).strip().splitlines()
    assert lines[2] == "qreg q[3];" and lines[3].startswith("rz(") and lines[3].endswith("q[2];")
    assert sum(line.startswith("cx") for line in lines) == C.cnot_count(3)
    assert "cx q[2],q[1];" in lines and "cx q[0],q[1];" in C.to_qasm(a, 3, little_endian=False)


# ---- end to end -------------------------------------------------------------------------------
def test_prepare_with_optimiser_reaches_target():
    out = prepare_state(P, angles_from="optimiser", available=(6,), target=1e-2)
    assert out.method == "optimiser" and out.n_qubits == 6
    assert out.fidelity_register > 0.9999 and abs(np.linalg.norm(out.state) - 1) < 1e-12
    assert np.allclose(C.simulate(out.angles, 6), out.state)
    assert 1 - out.fidelity_end_to_end == pytest.approx(out.decision.register.encoding, abs=1e-4)
    assert out.met_target and len(out.gates) == C.n_angles(6) + C.cnot_count(6)


def test_prepare_requires_network_when_asked(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_state(P, angles_from="network", models_dir=tmp_path)


# ---- calibration ------------------------------------------------------------------------------
def test_pricer_black_scholes_limit_and_parity():
    flat = HestonParams(0.04, 2.0, 0.04, 0.02, 0.0)
    k = np.array([80.0, 100.0, 120.0])
    assert np.allclose(heston_call(100, k, 0.5, 0.98, flat), black_call(100, k, 0.5, 0.98, 0.2), atol=2e-3)
    assert np.allclose(implied_vol(black_call(100, k, 0.5, 0.98, 0.31), 100, k, 0.5, 0.98), 0.31, atol=1e-8)


def _synthetic_chain(p, quote="2026-12-18"):
    rows = []
    for days in (30, 91, 182, 365):
        T, F, D = days / 365, 6000.0 * np.exp(0.03 * days / 365), np.exp(-0.04 * days / 365)
        expiry = (pd.Timestamp(quote) + pd.Timedelta(days=days)).date()
        k = np.round(F * np.linspace(0.7, 1.3, 25), 0)
        call = heston_call(F, k, T, D, p)
        put = call - D * (F - k)
        for kk, c, pp in zip(k, call, put):
            rows.append(dict(quote_date=quote, expiry=expiry, strike=kk, option_type="C", bid=c * 0.999, ask=c * 1.001))
            rows.append(dict(quote_date=quote, expiry=expiry, strike=kk, option_type="P", bid=pp * 0.999, ask=pp * 1.001))
    return pd.DataFrame(rows)


def test_calibration_recovers_known_parameters():
    truth = HestonParams(0.03, 2.5, 0.05, 0.6, -0.65)
    fit, info = calibrate_chain(_synthetic_chain(truth))
    assert info["rmse_iv"] < 1e-4 and info["n_expiries"] == 4
    assert np.allclose(fit.as_tuple(), truth.as_tuple(), rtol=0.02)


def test_index_estimate_on_simulated_path():
    rng = np.random.default_rng(3)
    kappa, theta, xi, rho, dt, n = 4.0, 0.04, 0.5, -0.7, 1 / 252, 1500
    v, s = np.empty(n), np.empty(n)
    v[0], s[0] = theta, 100.0
    for t in range(1, n):
        z1, z2 = rng.normal(), rng.normal()
        zv = rho * z1 + np.sqrt(1 - rho ** 2) * z2
        s[t] = s[t - 1] * np.exp(-0.5 * v[t - 1] * dt + np.sqrt(v[t - 1] * dt) * z1)
        v[t] = max(v[t - 1] + kappa * (theta - v[t - 1]) * dt + xi * np.sqrt(v[t - 1] * dt) * zv, 1e-6)
    closes = pd.DataFrame(dict(date=pd.bdate_range("2021-01-01", periods=n).date, spx=s, vix=100 * np.sqrt(v)))
    est = estimate_from_index(closes, window=1250)
    assert est["xi"].median() == pytest.approx(xi, rel=0.1) and est["rho"].median() == pytest.approx(rho, abs=0.08)
    assert est["theta"].median() == pytest.approx(theta, rel=0.5) and est["v0"].iloc[-1] == pytest.approx(v[-1])


def _heston_path(kappa, theta, xi, rho, n, seed, sub=4):
    rng = np.random.default_rng(seed)
    dt, v, x = 1 / 252 / sub, theta, 0.0
    logs = np.zeros(n + 1)
    for i in range(n):
        for _ in range(sub):
            z1, z2 = rng.normal(), rng.normal()
            x += -0.5 * v * dt + np.sqrt(v * dt) * z1
            v = max(v + kappa * (theta - v) * dt + xi * np.sqrt(v * dt) * (rho * z1 + np.sqrt(1 - rho ** 2) * z2), 1e-8)
        logs[i + 1] = x
    return logs


def test_returns_estimate_on_simulated_paths():
    """Rough by nature: medians over several simulated paths should land near the truth."""
    kappa, theta, xi, rho = 4.0, 0.03, 0.6, -0.5
    est = []
    for seed in range(10):
        logs = _heston_path(kappa, theta, xi, rho, 1008, seed)
        closes = pd.DataFrame(dict(date=pd.bdate_range("2021-01-01", periods=1009).date, spx=100 * np.exp(logs)))
        est.append(estimate_from_returns(closes, window=1008).iloc[-1])
    est = pd.DataFrame(est)
    assert est["theta"].median() == pytest.approx(theta, rel=0.35)
    assert est["xi"].median() == pytest.approx(xi, rel=0.35)
    assert est["rho"].median() == pytest.approx(rho, abs=0.2)
    assert 0.4 * kappa < est["kappa"].median() < 2.0 * kappa
    assert (est["status"] == "ok").all() and (est["rho"] >= -0.7141).all()


def test_returns_estimate_needs_enough_history():
    closes = pd.DataFrame(dict(date=pd.bdate_range("2026-01-01", periods=100).date, spx=np.linspace(100, 110, 100)))
    with pytest.raises(ValueError):
        estimate_from_returns(closes, window=504)


def test_fred_style_files(tmp_path):
    (tmp_path / "SP500.csv").write_text("observation_date,SP500\n2026-12-21,7349.16\n2026-12-22,7318.07\n"
                                        "2026-12-23,7378.44\n2026-12-24,\n")
    closes = CsvFolderSource(tmp_path).index_closes(pd.Timestamp("2026-12-01").date(), pd.Timestamp("2026-12-31").date())
    assert list(closes["spx"]) == [7349.16, 7318.07, 7378.44] and closes["vix"].isna().all()
    (tmp_path / "VIXCLS.csv").write_text("observation_date,VIXCLS\n2026-12-22,17.5\n")
    closes = CsvFolderSource(tmp_path).index_closes(pd.Timestamp("2026-12-01").date(), pd.Timestamp("2026-12-31").date())
    assert closes["vix"].notna().sum() == 1 and len(closes) == 3


def test_market_placeholder_and_csv_source(tmp_path):
    with pytest.raises(MarketDataNotConfigured):
        get_source("placeholder").option_chain(pd.Timestamp("2026-12-18").date())
    (tmp_path / "options").mkdir()
    _synthetic_chain(P).to_csv(tmp_path / "options" / "2026-12-18.csv", index=False)
    src = CsvFolderSource(tmp_path)
    days = src.trading_days(pd.Timestamp("2026-12-19").date(), 150)
    assert len(days) == 1 and len(src.option_chain(days[0])) == 200


# ---- training data ----------------------------------------------------------------------------
def test_training_sets(tmp_path):
    cal = synthetic_calibrations(12, seed=1)
    table = build_training_sets(cal, tmp_path, qubits=(6, 7), n_days=10, n_augment=5, verbose=False)
    assert (table["status"] == "ok").sum() == 10
    blob = np.load(tmp_path / "train_n7.npz")
    amps = blob["amplitudes"]
    assert amps.shape == (15, 128) and blob["historical"].sum() == 10 and str(blob["source"]) == "SYNTHETIC"
    assert np.allclose(np.linalg.norm(amps, axis=1), 1) and amps.min() >= 0
    assert np.all(blob["truncation"] == pytest.approx(5e-5, rel=1e-3))


def test_augmented_states_stay_within_radius():
    cal = synthetic_calibrations(20, seed=2)
    amps = np.array([decide(HestonParams(r.v0, r.kappa, r.theta, r.xi, r.rho), n_qubits=6).amplitudes
                     for r in cal.itertuples()])
    radius = np.quantile([fubini_study(amps[i], amps[i + 1]) for i in range(len(amps) - 1)], 0.75)
    extra = augment(amps, 30, seed=0)
    nearest = [min(fubini_study(e, a) for a in amps) for e in extra]
    assert max(nearest) <= radius * 1.001 and extra.min() >= 0
