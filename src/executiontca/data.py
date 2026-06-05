from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parents[3] / "data"


def synthetic_lob_bars(
    n_steps: int = 390,
    seed: int = 42,
    informed_fraction: float = 0.2,
) -> pd.DataFrame:
    from lobsim.backtest import run_backtest
    from lobsim.config import BacktestConfig, FlowConfig

    cfg = BacktestConfig(
        n_steps=n_steps,
        seed=seed,
        flow=FlowConfig(informed_fraction=informed_fraction),
    )
    result = run_backtest(cfg)

    mid = np.array(result.mid_history)
    flow = np.array(result.flow_side_history)
    spread = np.array(result.quoted_spread_ticks)
    true_p = np.array(result.true_price_history)

    opens = np.roll(mid, 1)
    opens[0] = mid[0]

    highs = np.maximum(mid, true_p)
    lows = np.minimum(mid, true_p)

    volume = np.ones(n_steps)
    vwap = np.cumsum(mid * volume) / np.cumsum(volume)

    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": mid,
            "volume": volume,
            "vwap": vwap,
            "spread_ticks": spread,
            "signed_volume": flow,
        },
        index=pd.RangeIndex(n_steps, name="step"),
    )


def load_intraday(
    ticker: str,
    date: str | None = None,
    interval: str = "1m",
    use_cache: bool = True,
) -> pd.DataFrame:
    import yfinance as yf

    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / f"{ticker}_{date or 'recent'}_{interval}.parquet"

    if use_cache and cache.exists():
        return pd.read_parquet(cache)

    raw = yf.download(ticker, period="5d", interval=interval, progress=False)
    if raw.empty:
        raise RuntimeError(f"No data returned for {ticker} at {interval}")

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0).str.lower()
    else:
        raw.columns = raw.columns.str.lower()

    if date:
        raw = raw[raw.index.date.astype(str) == date]

    raw = raw[["open", "high", "low", "close", "volume"]].dropna()
    raw["vwap"] = (
        raw.groupby(raw.index.date, group_keys=False)
        .apply(lambda g: (g["close"] * g["volume"]).cumsum() / g["volume"].cumsum())
    )

    if use_cache:
        raw.to_parquet(cache)
    return raw


__all__ = ["load_intraday", "synthetic_lob_bars"]
