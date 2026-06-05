from datetime import datetime, timedelta

import pytest

from executiontca.tca import ISResult, implementation_shortfall, vwap_slippage


def _fills(price, qty, n=1):
    t0 = datetime(2024, 1, 2, 9, 30)
    return [(price, qty, t0 + timedelta(minutes=i)) for i in range(n)]


def test_perfect_fill_zero_is():
    result = implementation_shortfall(
        order_qty=100,
        side="buy",
        decision_price=100.0,
        fills=_fills(100.0, 100),
        arrival_price=100.0,
        quoted_spread=0.01,
    )
    # exec == decision, no timing delay → total IS = 0
    assert result.total_bps == pytest.approx(0.0, abs=1e-9)
    assert result.timing_cost_bps == pytest.approx(0.0, abs=1e-9)
    # market_impact is residual: when exec==decision, it offsets spread_cost (fill at mid saved half-spread)
    assert result.spread_cost_bps + result.timing_cost_bps + result.market_impact_bps == pytest.approx(0.0, abs=1e-9)


def test_buy_above_decision_positive_is():
    result = implementation_shortfall(
        order_qty=100,
        side="buy",
        decision_price=100.0,
        fills=_fills(100.10, 100),
        arrival_price=100.0,
        quoted_spread=0.02,
    )
    assert result.total_bps > 0.0


def test_sell_below_decision_positive_is():
    result = implementation_shortfall(
        order_qty=100,
        side="sell",
        decision_price=100.0,
        fills=_fills(99.90, 100),
        arrival_price=100.0,
        quoted_spread=0.02,
    )
    assert result.total_bps > 0.0


def test_is_decomposition_sums_to_total():
    result = implementation_shortfall(
        order_qty=200,
        side="buy",
        decision_price=50.0,
        fills=_fills(50.05, 200),
        arrival_price=50.02,
        quoted_spread=0.04,
    )
    reconstructed = result.spread_cost_bps + result.timing_cost_bps + result.market_impact_bps
    assert reconstructed == pytest.approx(result.total_bps, abs=1e-6)


def test_fill_rate():
    result = implementation_shortfall(
        order_qty=200,
        side="buy",
        decision_price=100.0,
        fills=_fills(100.0, 100),  # only 100 of 200 filled
        arrival_price=100.0,
        quoted_spread=0.01,
    )
    assert result.fill_rate == pytest.approx(0.5)


def test_empty_fills_returns_zero():
    result = implementation_shortfall(
        order_qty=100,
        side="buy",
        decision_price=100.0,
        fills=[],
        arrival_price=100.0,
        quoted_spread=0.01,
    )
    assert result.fill_rate == 0.0
    assert result.total_bps == 0.0


def test_vwap_slippage_zero_when_equal():
    import pandas as pd

    t0 = datetime(2024, 1, 2, 9, 30)
    fills = [(100.0, 50, t0), (100.0, 50, t0 + timedelta(minutes=1))]
    idx = pd.DatetimeIndex([t0, t0 + timedelta(minutes=1)])
    bars = pd.DataFrame({"close": [100.0, 100.0], "volume": [50, 50]}, index=idx)
    slippage = vwap_slippage(fills, bars, side="buy", decision_price=100.0)
    assert slippage == pytest.approx(0.0, abs=1e-9)
