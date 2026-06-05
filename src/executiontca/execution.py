from __future__ import annotations

import numpy as np
import pandas as pd

from .impact import ACParams


def ac_optimal_trajectory(
    X: int,
    params: ACParams,
    risk_aversion: float,
) -> np.ndarray:
    N = params.N
    T = params.T
    dt = T / N

    eta_tilde = max(params.eta - 0.5 * params.gamma * dt, 1e-10)
    kappa = np.sqrt(max(risk_aversion * params.sigma ** 2 / eta_tilde, 1e-20))
    kappa_T = kappa * T

    t_j = np.linspace(0.0, T, N + 1)

    if kappa_T > 500.0:
        # sinh overflows float64; above this threshold treat as immediate execution
        x_j = np.zeros(N + 1)
        x_j[0] = float(X)
    elif kappa_T < 1e-8:
        # kappa ≈ 0 → TWAP limit
        x_j = X * (1.0 - t_j / T)
    else:
        x_j = X * np.sinh(kappa * (T - t_j)) / np.sinh(kappa_T)

    # x decreasing → diff is negative; negate to get positive trade quantities
    v = -np.diff(x_j)
    return np.clip(v, 0.0, float(X))


def _trajectory_costs(v: np.ndarray, x: np.ndarray, params: ACParams) -> tuple[float, float]:
    dt = params.T / params.N
    X_total = float(v.sum())
    # E[cost] = 0.5*gamma*X^2 + eta * sum(v^2) / dt
    expected_cost = 0.5 * params.gamma * X_total ** 2 + params.eta * float(np.sum(v ** 2)) / dt
    # Var[cost] = sigma^2 * dt * sum(x_t^2)
    variance_cost = params.sigma ** 2 * dt * float(np.sum(x[:-1] ** 2))
    return expected_cost, variance_cost


def ac_efficient_frontier(X: int, params: ACParams, n_points: int = 50) -> pd.DataFrame:
    rows = []
    ref = float(X) if X > 0 else 1.0

    for lam in np.logspace(-6, 4, n_points):
        v = ac_optimal_trajectory(X, params, lam)
        x_j = np.concatenate([[X], X - np.cumsum(v)])
        e_cost, var_cost = _trajectory_costs(v, x_j, params)
        rows.append({
            "risk_aversion": lam,
            "expected_cost_bps": e_cost / ref * 10_000.0,
            "std_cost_bps": np.sqrt(max(var_cost, 0.0)) / ref * 10_000.0,
        })

    return pd.DataFrame(rows)


def default_volume_profile(N: int) -> np.ndarray:
    # U-shaped intraday volume: high at open and close, low at midday.
    # Modeled as sum of two decaying exponentials from each end + flat base.
    t = np.linspace(0.0, 1.0, N)
    profile = 0.4 * np.exp(-6.0 * t) + 0.4 * np.exp(-6.0 * (1.0 - t)) + 0.2
    return profile / profile.sum()


def twap_schedule(X: int, N: int) -> np.ndarray:
    return np.full(N, X / N)


def vwap_schedule(X: int, volume_profile: np.ndarray) -> np.ndarray:
    profile = np.asarray(volume_profile, dtype=float)
    profile = profile / profile.sum()
    return X * profile


def fit_volume_profile(bars_history: pd.DataFrame) -> np.ndarray:
    bars = bars_history.copy()
    bars["time_of_day"] = bars.index.time
    daily_totals = bars.groupby(bars.index.date)["volume"].transform("sum")
    bars["vol_frac"] = bars["volume"] / daily_totals.replace(0, np.nan)
    arr = bars.groupby("time_of_day")["vol_frac"].mean().values
    return arr / arr.sum()


__all__ = [
    "ac_efficient_frontier",
    "ac_optimal_trajectory",
    "default_volume_profile",
    "fit_volume_profile",
    "twap_schedule",
    "vwap_schedule",
]
