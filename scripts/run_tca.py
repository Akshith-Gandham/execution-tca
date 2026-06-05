from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# allow running without pip install
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))


def mode_screen(args):
    from executiontca.data import synthetic_lob_bars
    from executiontca.impact import SquareRootParams, fit_kyle_lambda, predict_impact_bps

    print("=" * 60)
    print("SCREEN MODE — Market Impact Calibration")
    print("=" * 60)

    print(f"\n{'informed_frac':>14}  {'kyle_lambda':>12}  {'impact_1000sh_bps':>18}")
    print("-" * 50)

    for frac in [0.1, 0.2, 0.4, 0.8]:
        bars = synthetic_lob_bars(n_steps=500, seed=args.seed, informed_fraction=frac)
        mid_changes = np.diff(bars["close"].values)
        signed_flow = bars["signed_volume"].values[:-1]
        lam = fit_kyle_lambda(mid_changes, signed_flow)
        sigma = float(np.std(mid_changes) * np.sqrt(252 * 390))
        impact = predict_impact_bps(1000, SquareRootParams(eta=0.1, sigma=sigma, adv=1_000_000))
        print(f"{frac:>14.1f}  {lam:>12.6f}  {impact:>18.2f}")

    print()


def mode_single(args):
    from executiontca.execution import ac_efficient_frontier, ac_optimal_trajectory, default_volume_profile, twap_schedule, vwap_schedule
    from executiontca.impact import ACParams
    from executiontca.metrics import summarize_execution
    from executiontca.simulator import simulate_execution

    print("=" * 60)
    print("SINGLE MODE — Execution Strategy Comparison")
    print("=" * 60)

    X = args.qty
    N = args.intervals
    params = ACParams(gamma=args.gamma, eta=args.eta, sigma=args.sigma, T=float(N), N=N)

    schedules = {
        "TWAP":      twap_schedule(X, N),
        "VWAP":      vwap_schedule(X, default_volume_profile(N)),
        "AC-optimal": ac_optimal_trajectory(X, params, risk_aversion=args.risk_aversion),
    }

    print(f"\nOrder: {X} shares, {N} intervals, seed={args.seed}")
    print(f"ACParams: gamma={params.gamma}, eta={params.eta}, sigma={params.sigma}")
    print()
    print(f"{'Strategy':>12}  {'Mean Cost bps':>14}  {'Std bps':>8}  {'P95 bps':>8}  {'Fill Rate':>10}  {'Cost Sharpe':>12}")
    print("-" * 72)

    for name, sched in schedules.items():
        results = simulate_execution(
            schedule=sched,
            side=args.side,
            n_sims=args.n_sims,
            seed=args.seed,
            decision_price=100.0,
        )
        s = summarize_execution(results, name)
        print(
            f"{name:>12}  {s['mean_cost_bps']:>14.2f}  "
            f"{s['std_cost_bps']:>8.2f}  {s['p95_cost_bps']:>8.2f}  "
            f"{s['fill_rate']:>10.3f}  {s['cost_sharpe']:>12.3f}"
        )

    print()
    print("AC Efficient Frontier (sample):")
    frontier = ac_efficient_frontier(X, params, n_points=7)
    print(frontier.to_string(index=False, float_format="{:.3f}".format))
    print()


def mode_statarb(args):
    sys.path.insert(0, str(Path(__file__).parents[2] / "StatisticalArbitrage" / "src"))

    from statarb.data import download_prices, COMMODITY_ETF_TICKERS
    from statarb.walk_forward import walk_forward_backtest

    from executiontca.data import synthetic_lob_bars
    from executiontca.execution import ac_optimal_trajectory, twap_schedule
    from executiontca.impact import ACParams, fit_kyle_lambda
    from executiontca.metrics import summarize_execution
    from executiontca.simulator import simulate_execution

    print("=" * 60)
    print("STATARB MODE — StatArb Net Sharpe After Realistic Costs")
    print("=" * 60)

    tickers = COMMODITY_ETF_TICKERS
    print(f"\nDownloading prices for {tickers}...")
    try:
        prices = download_prices(tickers, start="2015-01-01", end="2024-12-31")
    except Exception as e:
        print(f"Data download failed: {e}")
        print("Using synthetic fallback.")
        rng = np.random.default_rng(42)
        idx = pd.date_range("2015-01-01", "2024-12-31", freq="B")
        prices = pd.DataFrame(
            np.cumsum(rng.normal(0, 0.01, (len(idx), 2)), axis=0) + np.log(50),
            columns=tickers, index=idx,
        )

    pairs = [(tickers[0], tickers[1])]
    print("Running walk-forward backtest...")
    folds, agg_metrics = walk_forward_backtest(
        prices, pairs, formation_days=252, trading_days=63, costs_bps=0.0
    )

    traded_folds = [f for f in folds if f.backtest_df is not None]
    print(f"Folds traded: {len(traded_folds)}/{len(folds)}")

    bars = synthetic_lob_bars(n_steps=500, seed=42, informed_fraction=0.2)
    lam = fit_kyle_lambda(np.diff(bars["close"].values), bars["signed_volume"].values[:-1])
    print(f"Calibrated Kyle lambda = {lam:.6f}")

    params = ACParams(gamma=lam * 0.5, eta=lam, sigma=0.02, T=5.0, N=5)

    print("\nSimulating execution per StatArb trade...")
    cost_records = []
    for fold in traded_folds:
        bt = fold.backtest_df
        delta_pos = bt["position"].diff().fillna(0)
        for date, _ in bt[delta_pos != 0].iterrows():
            qty = max(int(abs(delta_pos.loc[date]) * 100), 1)
            t_side = "buy" if delta_pos.loc[date] > 0 else "sell"
            for name, sched in [
                ("TWAP", twap_schedule(qty, params.N)),
                ("AC", ac_optimal_trajectory(qty, params, risk_aversion=1.0)),
            ]:
                res = simulate_execution(sched, side=t_side, n_sims=20, seed=42, decision_price=100.0)
                s = summarize_execution(res, name)
                cost_records.append({"date": date, "schedule": name, "mean_cost_bps": s["mean_cost_bps"]})

    if cost_records:
        cost_df = pd.DataFrame(cost_records)
        print("\nAverage one-way execution cost vs StatArb assumed 5bps:")
        print(cost_df.groupby("schedule")["mean_cost_bps"].mean().to_string())

    print("\nStatArb Gross Sharpe (0bps):", agg_metrics.get("sharpe_ratio", "n/a"))
    print("\nRevised Sharpe by cost assumption:")
    for bps, sharpe in agg_metrics.get("sharpe_by_cost_bps", {}).items():
        print(f"  {bps:>5} bps:  {sharpe:>6.3f}  {'#' * max(0, int(sharpe * 10))}")
    print()


def main():
    parser = argparse.ArgumentParser(description="ExecutionTCA analysis tool")
    parser.add_argument("--mode", choices=["screen", "single", "statarb"], default="screen")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--qty", type=int, default=1000, help="Shares to execute (single mode)")
    parser.add_argument("--intervals", type=int, default=10, help="Number of execution intervals")
    parser.add_argument("--side", choices=["buy", "sell"], default="buy")
    parser.add_argument("--n-sims", type=int, default=50, help="Monte Carlo paths")
    parser.add_argument("--gamma", type=float, default=1e-6, help="AC permanent impact")
    parser.add_argument("--eta", type=float, default=1e-5, help="AC temporary impact")
    parser.add_argument("--sigma", type=float, default=0.02, help="Price vol")
    parser.add_argument("--risk-aversion", type=float, default=1.0, help="AC risk aversion")

    args = parser.parse_args()

    if args.mode == "screen":
        mode_screen(args)
    elif args.mode == "single":
        mode_single(args)
    elif args.mode == "statarb":
        mode_statarb(args)


if __name__ == "__main__":
    main()
