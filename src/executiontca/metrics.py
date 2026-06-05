from __future__ import annotations

import pandas as pd


def summarize_execution(results: pd.DataFrame, schedule_name: str) -> dict:
    costs = results["total_cost_bps"]
    return {
        "schedule": schedule_name,
        "mean_cost_bps": float(costs.mean()),
        "std_cost_bps": float(costs.std()),
        "p95_cost_bps": float(costs.quantile(0.95)),
        "fill_rate": float(results["fill_rate"].mean()),
        "cost_sharpe": float(-costs.mean() / costs.std()) if costs.std() > 0 else float("nan"),
    }


__all__ = ["summarize_execution"]
