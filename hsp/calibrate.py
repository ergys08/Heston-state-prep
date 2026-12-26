"""Heston calibration.

    calibrate_chain(chain)            fit the five parameters to one day's option chain
    calibrate_history(source, end)    the last n trading days, written as a table of calibrations
    estimate_from_index(closes)       rough alternative from S&P 500 and VIX closes only
    estimate_from_returns(closes)     GARCH-based estimate from S&P 500 closes alone

The market data itself comes from a `MarketDataSource` (see market.py), which is still a
placeholder. The calibrator is tested on option prices generated from known parameters.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from scipy.signal import lfilter
from scipy.stats import norm

from .heston import HestonParams, characteristic_function, mean_integrated_variance

LOWER = np.array([1e-4, 0.05, 1e-4, 0.02, -0.99])      # v0, kappa, theta, xi, rho
UPPER = np.array([2.0, 20.0, 2.0, 5.0, 0.5])
DEFAULT_START = np.array([0.04, 2.0, 0.04, 0.5, -0.7])
_GL_X, _GL_W = np.polynomial.legendre.leggauss(256)


# ---------------------------------------------------------------------------------------------
# pricing
# ---------------------------------------------------------------------------------------------
def heston_call(forward, strike, maturity, discount, p: HestonParams):
    """Call price by the Lewis (2001) single-integral formula. Arrays broadcast over strikes."""
    strike = np.atleast_1d(np.asarray(strike, dtype=float))
    k = np.log(forward / strike)
    upper = max(60.0, 14.0 / np.sqrt(mean_integrated_variance(p, maturity)))
    u = 0.5 * upper * (_GL_X + 1)
    w = 0.5 * upper * _GL_W
    phi = characteristic_function(u - 0.5j, p, maturity, 0.0)
    integrand = np.real(np.exp(1j * np.outer(k, u)) * phi) / (u ** 2 + 0.25)
    return discount * (forward - np.sqrt(forward * strike) / np.pi * (integrand @ w))


def black_call(forward, strike, maturity, discount, vol):
    s = vol * np.sqrt(maturity)
    d1 = np.log(forward / strike) / s + 0.5 * s
    return discount * (forward * norm.cdf(d1) - strike * norm.cdf(d1 - s))


def black_vega(forward, strike, maturity, discount, vol):
    s = vol * np.sqrt(maturity)
    d1 = np.log(forward / strike) / s + 0.5 * s
    return discount * forward * norm.pdf(d1) * np.sqrt(maturity)


def implied_vol(price, forward, strike, maturity, discount):
    """Black implied volatility of call prices by bisection (vectorised); NaN outside no-arbitrage bounds."""
    price, strike = np.asarray(price, dtype=float), np.asarray(strike, dtype=float)
    lo, hi = np.full(price.shape, 1e-4), np.full(price.shape, 5.0)
    bad = (price <= discount * np.maximum(forward - strike, 0)) | (price >= discount * forward)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        above = black_call(forward, strike, maturity, discount, mid) > price
        hi, lo = np.where(above, mid, hi), np.where(above, lo, mid)
    return np.where(bad, np.nan, 0.5 * (lo + hi))


# ---------------------------------------------------------------------------------------------
# one day
# ---------------------------------------------------------------------------------------------
def _prepare_chain(chain: pd.DataFrame, min_days=7, max_years=2.0, moneyness=(0.6, 1.4)):
    """Out-of-the-money mid quotes as equivalent call prices, grouped by expiry."""
    df = chain.copy()
    df["quote_date"], df["expiry"] = pd.to_datetime(df["quote_date"]), pd.to_datetime(df["expiry"])
    df["T"] = (df["expiry"] - df["quote_date"]).dt.days / 365.0
    df = df[(df["bid"] > 0) & (df["ask"] >= df["bid"]) & (df["T"] >= min_days / 365.0) & (df["T"] <= max_years)]
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    df["option_type"] = df["option_type"].astype(str).str.upper().str[0]
    groups = []
    for T, g in df.groupby("T"):
        calls, puts = g[g.option_type == "C"].set_index("strike"), g[g.option_type == "P"].set_index("strike")
        if "forward" in g.columns and "discount" in g.columns and g["forward"].notna().all():
            F, D = float(g["forward"].iloc[0]), float(g["discount"].iloc[0])
        else:                                   # put-call parity: C - P = D (F - K)
            both = calls.index.intersection(puts.index)
            if len(both) < 3:
                continue
            slope, intercept = np.polyfit(both.values, (calls.loc[both, "mid"] - puts.loc[both, "mid"]).values, 1)
            D = -slope
            F = intercept / D
            if not (0.5 < D <= 1.05 and F > 0):
                continue
        K, price = [], []
        for strike, row in puts.iterrows():      # OTM puts -> call prices by parity
            if moneyness[0] * F <= strike < F:
                K.append(strike); price.append(row["mid"] + D * (F - strike))
        for strike, row in calls.iterrows():
            if F <= strike <= moneyness[1] * F:
                K.append(strike); price.append(row["mid"])
        if len(K) < 3:
            continue
        K, price = np.array(K), np.array(price)
        iv = implied_vol(price, F, K, T, D)
        ok = np.isfinite(iv)
        if ok.sum() >= 3:
            groups.append(dict(T=float(T), F=F, D=D, K=K[ok], price=price[ok], iv=iv[ok],
                               vega=black_vega(F, K[ok], T, D, iv[ok])))
    if not groups:
        raise ValueError("no usable expiries in the option chain")
    return groups


def calibrate_chain(chain: pd.DataFrame, start=None, **filters):
    """Least-squares fit to one day's chain. Residuals are price errors divided by Black vega,
    which approximates implied-volatility errors. Returns (HestonParams, diagnostics)."""
    groups = _prepare_chain(chain, **filters)
    n_opt = sum(len(g["K"]) for g in groups)

    def residuals(x):
        p = HestonParams(*x)
        return np.concatenate([(heston_call(g["F"], g["K"], g["T"], g["D"], p) - g["price"])
                               / np.maximum(g["vega"], 1e-8 * g["F"]) for g in groups])

    starts = [np.clip(np.asarray(start, dtype=float), LOWER, UPPER)] if start is not None else []
    starts += [DEFAULT_START, np.array([0.02, 4.0, 0.03, 0.8, -0.6]), np.array([0.09, 1.0, 0.06, 1.2, -0.8])]
    best = None
    for x0 in starts:
        r = least_squares(residuals, x0, bounds=(LOWER, UPPER), x_scale="jac",
                          diff_step=1e-5, xtol=1e-12, ftol=1e-14, gtol=1e-14, max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
        if np.sqrt(2 * best.cost / n_opt) < 5e-4:          # 5 volatility basis points: good enough
            break
    rmse = float(np.sqrt(2 * best.cost / n_opt))
    at_bound = bool(np.any(np.isclose(best.x, LOWER, rtol=1e-3) | np.isclose(best.x, UPPER, rtol=1e-3)))
    return HestonParams(*best.x), dict(rmse_iv=rmse, n_options=n_opt, n_expiries=len(groups), at_bound=at_bound)


# ---------------------------------------------------------------------------------------------
# many days
# ---------------------------------------------------------------------------------------------
def calibrate_history(source, end: date, n_days: int = 150, out_csv=None, verbose=True) -> pd.DataFrame:
    """Calibrate the last `n_days` trading days up to `end`, warm-starting each day from the last."""
    rows, start = [], None
    for day in source.trading_days(end, n_days):
        try:
            p, info = calibrate_chain(source.option_chain(day), start=start)
        except Exception as exc:                          # keep going; record the failure
            rows.append(dict(date=day, status=f"failed: {exc}"[:200]))
            continue
        start = np.array(p.as_tuple())
        rows.append(dict(date=day, v0=p.v0, kappa=p.kappa, theta=p.theta, xi=p.xi, rho=p.rho,
                         status="ok", source="options", **info))
        if verbose:
            print(day, "rmse_iv %.4f" % info["rmse_iv"], flush=True)
    df = pd.DataFrame(rows)
    if out_csv is not None:
        df.to_csv(out_csv, index=False)
    return df


def estimate_from_index(closes: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """Rough parameters from index closes alone (columns date, spx, vix); one row per date after
    the first `window` days. v0 = (VIX/100)^2; kappa, theta, xi from a regression of daily variance
    changes over the trailing window; rho from the correlation of returns with variance shocks.
    This is an estimate from index data, not a fit to option prices.
    """
    dt = 1 / 252
    v = (closes["vix"].to_numpy() / 100.0) ** 2
    r = np.diff(np.log(closes["spx"].to_numpy()), prepend=np.nan)
    rows = []
    for t in range(window, len(closes)):
        v0, v1, ret = v[t - window:t], v[t - window + 1:t + 1], r[t - window + 1:t + 1]
        b, a = np.polyfit(v0, v1 - v0, 1)
        kappa = float(np.clip(-b / dt, LOWER[1], UPPER[1]))
        theta = float(np.clip(a / (kappa * dt), LOWER[2], UPPER[2]))
        shock = (v1 - v0 - (a + b * v0)) / np.sqrt(v0 * dt)
        xi = float(np.clip(np.std(shock), LOWER[3], UPPER[3]))
        rho = float(np.clip(np.corrcoef(ret / np.sqrt(v0 * dt), shock)[0, 1], LOWER[4], UPPER[4]))
        rows.append(dict(date=closes["date"].iloc[t], v0=float(np.clip(v[t], LOWER[0], UPPER[0])), kappa=kappa,
                         theta=theta, xi=xi, rho=rho, status="ok", source="index"))
    return pd.DataFrame(rows)


def _gjr_variance(x2, neg, s2, alpha, gamma, beta):
    """Conditional variances h_0..h_T of a GJR-GARCH(1,1) with variance targeting:
    h_{t+1} = omega + (alpha + gamma [r_t < 0]) r_t^2 + beta h_t,  h_0 = s2,
    omega = s2 (1 - alpha - gamma/2 - beta). h_T is the forecast for the day after the sample."""
    u = s2 * (1 - alpha - 0.5 * gamma - beta) + (alpha + gamma * neg) * x2
    return np.concatenate([[s2], lfilter([1.0], [1.0, -beta], u, zi=[beta * s2])[0]])


def _gjr_fit(x, start=None):
    """Quasi-maximum-likelihood GJR-GARCH(1,1) on demeaned returns x. Returns (alpha, gamma, beta, h_T)."""
    x2, neg, s2 = x * x, (x < 0).astype(float), float(np.mean(x * x))

    def nll(p):
        a, g, b = p
        if a < 0 or g < 0 or b <= 0 or a + g <= 1e-4 or a + 0.5 * g + b >= 0.9995:
            return 1e10
        h = _gjr_variance(x2, neg, s2, a, g, b)[:-1]
        return 0.5 * float(np.sum(np.log(h) + x2 / h))

    starts = [(0.03, 0.10, 0.88), (0.01, 0.20, 0.80), (0.05, 0.05, 0.90)]
    if start is not None:
        starts.insert(0, tuple(start))
    best = None
    for x0 in starts:
        r = minimize(nll, x0, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-7, maxiter=800))
        if best is None or r.fun < best.fun:
            best = r
    a, g, b = (float(max(v, 0.0)) for v in best.x)
    return a, g, b, float(_gjr_variance(x2, neg, s2, a, g, b)[-1])


def estimate_from_returns(closes: pd.DataFrame, window: int = 504) -> pd.DataFrame:
    """Parameters from index closes alone (columns date, spx); one row per date once `window`
    daily returns are available.

    For each date a GJR-GARCH(1,1) model is fitted by quasi-maximum likelihood to the trailing
    window of demeaned daily log returns,

        h_{t+1} = omega + (alpha + gamma [r_t < 0]) r_t^2 + beta h_t,

    and mapped to Heston by matching, at the long-run variance level and with dt = 1/252, the
    drift, the variance and the return correlation of the one-day change in variance:

        theta = mean(r^2) / dt
        kappa = (1 - alpha - gamma/2 - beta) / dt
        xi    = sqrt(c theta / dt),   c = 3 (alpha^2 + alpha gamma + gamma^2/2) - (alpha + gamma/2)^2
        rho   = -0.798 gamma / sqrt(c)          (0.798 = E|z|^3 / 2 for a standard normal z)
        v0    = h_T / dt, the model's variance forecast for the next day

    These are real-world-measure estimates from returns only, not a fit to option prices. The
    mapping cannot produce rho below -0.714, which it reaches when alpha = 0.
    """
    dt = 1 / 252
    c_ = closes.dropna(subset=["spx"]).reset_index(drop=True)
    r = np.diff(np.log(c_["spx"].to_numpy(dtype=float)))
    if len(r) < window:
        raise ValueError(f"{len(r)} daily returns available; the window needs {window}")
    rows, start = [], None
    for t in range(window, len(r) + 1):
        x = r[t - window:t] - r[t - window:t].mean()
        a, g, b, h_next = _gjr_fit(x, start)
        start = (a, g, b)
        cc = 3 * (a * a + a * g + 0.5 * g * g) - (a + 0.5 * g) ** 2
        theta = float(np.mean(x * x)) / dt
        rows.append(dict(date=c_["date"].iloc[t], v0=h_next / dt, kappa=(1 - a - 0.5 * g - b) / dt, theta=theta,
                         xi=float(np.sqrt(cc * theta / dt)), rho=float(-0.7979 * g / np.sqrt(cc)), status="ok",
                         source="returns", alpha=a, gamma=g, beta=b,
                         at_bound=bool(a + 0.5 * g + b >= 0.999)))
    return pd.DataFrame(rows)
