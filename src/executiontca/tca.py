from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass
class ISResult:
    total_bps: float
    spread_cost_bps: float
    timing_cost_bps: float
    market_impact_bps: float
    fill_rate: float
    n_child_orders: int
    duration_minutes: float


def implementation_shortfall(
    order_qty: int,
    side: str,
    decision_price: float,
    fills: list[tuple[float, int, datetime]],
    arrival_price: float,
    quoted_spread: float,
) -> ISResult:
    sign = 1.0 if side == "buy" else -1.0
    scale = 10_000.0 / decision_price

    if not fills:
        return ISResult(
            total_bps=0.0,
            spread_cost_bps=0.0,
            timing_cost_bps=0.0,
            market_impact_bps=0.0,
            fill_rate=0.0,
            n_child_orders=0,
            duration_minutes=0.0,
        )

    total_filled = sum(qty for _, qty, _ in fills)
    exec_price = sum(px * qty for px, qty, _ in fills) / total_filled

    t_first = fills[0][2]
    t_last = fills[-1][2]
    duration_minutes = (t_last - t_first).total_seconds() / 60.0 if len(fills) > 1 else 0.0

    is_total = (exec_price - decision_price) * sign
    spread_cost = 0.5 * quoted_spread
    timing_cost = (arrival_price - decision_price) * sign
    # market_impact is residual so spread + timing + impact == total by construction
    market_impact = is_total - spread_cost - timing_cost

    return ISResult(
        total_bps=is_total * scale,
        spread_cost_bps=spread_cost * scale,
        timing_cost_bps=timing_cost * scale,
        market_impact_bps=market_impact * scale,
        fill_rate=total_filled / order_qty,
        n_child_orders=len(fills),
        duration_minutes=duration_minutes,
    )


def vwap_slippage(
    fills: list[tuple[float, int, datetime]],
    market_bars: "pd.DataFrame",
    side: str,
    decision_price: float,
) -> float:
    import pandas as pd

    if not fills:
        return 0.0

    sign = 1.0 if side == "buy" else -1.0
    total_filled = sum(qty for _, qty, _ in fills)
    exec_vwap = sum(px * qty for px, qty, _ in fills) / total_filled

    t_first = fills[0][2]
    t_last = fills[-1][2]
    window = market_bars[
        (market_bars.index >= t_first) & (market_bars.index <= t_last)
    ]
    if window.empty or "volume" not in window.columns:
        return 0.0

    vol = window["volume"].values
    total_vol = vol.sum()
    if total_vol == 0:
        return 0.0
    market_vwap = (window["close"].values * vol).sum() / total_vol

    return (exec_vwap - market_vwap) * sign * 10_000.0 / decision_price


__all__ = ["ISResult", "implementation_shortfall", "vwap_slippage"]
