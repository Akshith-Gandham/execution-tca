from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


def fit_kyle_lambda(mid_changes: np.ndarray, signed_flow: np.ndarray) -> float:
    # OLS without intercept: λ = (x'x)^{-1} x'y
    x = signed_flow.ravel()
    return float(np.dot(x, mid_changes) / np.dot(x, x))


@dataclass
class SquareRootParams:
    eta: float
    sigma: float
    adv: float


def predict_impact_bps(qty: int, params: SquareRootParams) -> float:
    return params.eta * params.sigma * np.sqrt(qty / params.adv) * 10_000.0


def calibrate_sqrt_impact(trade_records: pd.DataFrame) -> SquareRootParams:
    sigma_arr = trade_records["sigma"].values
    adv_arr = trade_records["adv"].values
    qty_arr = trade_records["qty"].values
    impact_arr = trade_records["realized_impact_bps"].values

    def model(X, eta):
        q, a, s = X
        return eta * s * np.sqrt(q / a) * 10_000.0

    popt, _ = curve_fit(
        model,
        (qty_arr, adv_arr, sigma_arr),
        impact_arr,
        p0=[0.1],
        bounds=(0, np.inf),
    )
    return SquareRootParams(
        eta=float(popt[0]),
        sigma=float(sigma_arr.mean()),
        adv=float(adv_arr.mean()),
    )


@dataclass
class ACParams:
    gamma: float   # permanent impact (shifts fundamental value)
    eta: float     # temporary impact (recovered, bid-ask pressure)
    sigma: float   # price vol per sqrt(time)
    T: float       # liquidation horizon
    N: int         # number of trading intervals


def fit_ac_params(trade_records: pd.DataFrame) -> ACParams:
    impact = trade_records["realized_impact_bps"].values / 10_000.0
    qty = trade_records["qty"].values.astype(float)

    # impact = gamma*qty + eta*qty^2
    X = np.column_stack([qty, qty ** 2])
    coeffs, *_ = np.linalg.lstsq(X, impact, rcond=None)
    gamma = max(float(coeffs[0]), 1e-8)
    eta = max(float(coeffs[1]), 1e-8)

    sigma = float(trade_records["sigma"].mean()) if "sigma" in trade_records else 0.02
    T = float(trade_records["duration_intervals"].mean()) if "duration_intervals" in trade_records else 10.0
    return ACParams(gamma=gamma, eta=eta, sigma=sigma, T=T, N=int(round(T)))


__all__ = [
    "ACParams",
    "SquareRootParams",
    "calibrate_sqrt_impact",
    "fit_ac_params",
    "fit_kyle_lambda",
    "predict_impact_bps",
]
