from __future__ import annotations

import numpy as np
import pandas as pd

from lobsim._engine import LimitOrderBook, Order
from lobsim.backtest import make_price_process
from lobsim.config import BacktestConfig, FlowConfig, PriceProcessConfig
from lobsim.simulator import OrderFlowSimulator

_MM_HALF_SPREAD_TICKS = 2
_MM_QUOTE_SIZE = 10_000  # large enough to absorb any child order


def simulate_execution(
    schedule: np.ndarray,
    side: str = "buy",
    price_process_cfg: dict | None = None,
    lob_cfg: dict | None = None,
    n_sims: int = 100,
    seed: int = 42,
    tick_size: float = 0.01,
    decision_price: float | None = None,
) -> pd.DataFrame:
    rng_master = np.random.default_rng(seed)
    N = len(schedule)
    sign = 1.0 if side == "buy" else -1.0

    pp_cfg = PriceProcessConfig(**(price_process_cfg or {}))
    fl_cfg = FlowConfig(**(lob_cfg or {}))

    initial_price = pp_cfg.initial_price
    if decision_price is None:
        decision_price = initial_price

    # IOC at extreme price sweeps the full book depth
    EXTREME_OFFSET = 2000

    rows = []
    for sim_id in range(n_sims):
        sim_seed = int(rng_master.integers(0, 2 ** 31))
        price_rng = np.random.default_rng(sim_seed)
        flow_rng = np.random.default_rng(sim_seed ^ 0xDEAD_BEEF)

        cfg = BacktestConfig(tick_size=tick_size, seed=sim_seed)
        cfg.price_process = pp_cfg
        cfg.flow = fl_cfg

        price_proc = make_price_process(cfg, price_rng)
        flow_sim = OrderFlowSimulator(
            rng=flow_rng,
            tick_size=tick_size,
            arrival_rate=fl_cfg.arrival_rate,
            informed_fraction=fl_cfg.informed_fraction,
            mean_size=fl_cfg.mean_size,
            aggressive_fraction=fl_cfg.aggressive_fraction,
        )

        book = LimitOrderBook("none")
        ema_mid = initial_price
        ema_alpha = 0.5
        next_oid = 0
        total_filled = 0
        total_cost = 0.0

        for t in range(N):
            true_p = price_proc.step(cfg.dt)
            ema_mid = ema_alpha * true_p + (1.0 - ema_alpha) * ema_mid
            mid_tick = int(round(ema_mid / tick_size))

            mm_bid_oid = next_oid; next_oid += 1
            mm_ask_oid = next_oid; next_oid += 1
            try:
                book.submit(Order(
                    order_id=mm_bid_oid, side="buy",
                    price=mid_tick - _MM_HALF_SPREAD_TICKS,
                    quantity=_MM_QUOTE_SIZE, trader_id=2, tif="gtc", timestamp=t,
                ))
            except (ValueError, KeyError):
                mm_bid_oid = -1
            try:
                book.submit(Order(
                    order_id=mm_ask_oid, side="sell",
                    price=mid_tick + _MM_HALF_SPREAD_TICKS,
                    quantity=_MM_QUOTE_SIZE, trader_id=2, tif="gtc", timestamp=t,
                ))
            except (ValueError, KeyError):
                mm_ask_oid = -1

            bg = flow_sim.next_order(true_p, ema_mid)
            bg_oid = next_oid; next_oid += 1
            try:
                book.submit(Order(
                    order_id=bg_oid, side=bg.side, price=bg.price_tick,
                    quantity=bg.quantity, trader_id=99, tif="gtc", timestamp=t,
                ))
            except (ValueError, KeyError):
                bg_oid = -1

            qty_to_trade = int(schedule[t])
            if qty_to_trade > 0:
                our_price_tick = mid_tick + EXTREME_OFFSET if side == "buy" else mid_tick - EXTREME_OFFSET
                our_order = Order(
                    order_id=next_oid, side=side, price=our_price_tick,
                    quantity=qty_to_trade, trader_id=1, tif="ioc", timestamp=t,
                )
                next_oid += 1
                try:
                    trades = book.submit(our_order)
                except (ValueError, KeyError):
                    trades = []

                for tr in trades:
                    fill_px = tr.price * tick_size
                    fill_qty = tr.quantity
                    total_filled += fill_qty
                    total_cost += (fill_px - decision_price) * sign * fill_qty

            for oid in (mm_bid_oid, mm_ask_oid, bg_oid):
                if oid >= 0:
                    try:
                        book.cancel(oid)
                    except (ValueError, KeyError):
                        pass

        total_scheduled = int(schedule.sum())
        fill_rate = total_filled / total_scheduled if total_scheduled > 0 else 0.0
        cost_bps = (total_cost / total_filled * 10_000.0 / decision_price) if total_filled > 0 else 0.0

        rows.append({
            "sim_id": sim_id,
            "total_cost_bps": cost_bps,
            "fill_rate": fill_rate,
            "duration_steps": N,
        })

    return pd.DataFrame(rows)


__all__ = ["simulate_execution"]
