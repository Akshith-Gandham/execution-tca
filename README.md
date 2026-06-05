# ExecutionTCA

Transaction Cost Analysis and Optimal Execution — the third pillar of a three-project quant research suite:

| Project | What it does |
|---------|-------------|
| **LOBsimulator** | Cython LOB matching engine, Avellaneda-Stoikov MM, adverse selection decomposition |
| **StatisticalArbitrage** | Kalman-filtered pairs trading, walk-forward validation, Sharpe/drawdown metrics |
| **ExecutionTCA** (this) | Market impact models, IS decomposition, AC-optimal execution, LOB-based Monte Carlo |

**The closing question**: StatArb assumes 5 bps flat execution cost. What does the LOB say it actually costs?

---

## Concepts

### Three pillars

**1. Post-trade TCA** — what did we actually pay?

Implementation Shortfall (Perold 1988) decomposes execution cost into three components:

```
IS = Spread Cost + Timing Cost + Market Impact

Spread Cost   = ½ × quoted_spread                        (bid-ask friction)
Timing Cost   = (P_arrival − P_decision) × sign          (price drift while waiting)
Market Impact = IS_total − Spread − Timing               (residual: slippage during execution)
```

**2. Market impact models** — why did we pay it?

| Model | Formula | Use |
|-------|---------|-----|
| Kyle (1985) | `ΔP = λ × signed_flow` | OLS from LOB flow data; λ ∝ informed fraction |
| Square-root law | `MI = η × σ × √(Q/ADV)` | Calibrate η from trade records |
| Almgren-Chriss | `E[cost] = ½γX² + η·Σv²/dt` | Full permanent + temporary decomposition |

**3. Optimal execution** — how should we have traded?

Almgren-Chriss (2001) closed-form trajectory minimizes `E[cost] + λ·Var[cost]`:

```
x_j = X · sinh(κ(T−t_j)) / sinh(κT)      κ = √(λσ²/η̃)
```

Every point on the efficient frontier is Pareto-optimal — you cannot reduce expected cost without increasing timing risk. TWAP = limit as λ→0. Immediate execution = limit as λ→∞.

---

## Structure

```
ExecutionTCA/
├── src/executiontca/
│   ├── data.py          # synthetic_lob_bars() + load_intraday() (yfinance)
│   ├── tca.py           # implementation_shortfall(), vwap_slippage(), ISResult
│   ├── impact.py        # fit_kyle_lambda(), SquareRootParams, ACParams, fit_ac_params()
│   ├── execution.py     # ac_optimal_trajectory(), ac_efficient_frontier(), twap/vwap schedules
│   ├── simulator.py     # simulate_execution() — Monte Carlo over LOB paths
│   └── metrics.py       # summarize_execution()
├── scripts/
│   └── run_tca.py       # CLI: --mode screen | single | statarb
├── notebooks/
│   ├── 01_impact_model.ipynb        # Kyle λ calibration, λ vs informed fraction, sqrt law
│   └── 02_execution_strategies.ipynb # AC frontier, TWAP/VWAP/AC Monte Carlo, StatArb cost overlay
├── tests/
│   ├── test_is_correct.py    # IS decomposition correctness (7 tests)
│   └── test_ac_frontier.py   # AC trajectory properties (7 tests)
└── pyproject.toml
```

---

## Setup

Requires Python 3.11+. The LOB matching engine ([lob-simulator](https://github.com/Akshith-Gandham/lob-simulator)) must be installed first — Windows Python 3.13 binary included in that repo.

```bash
git clone https://github.com/Akshith-Gandham/lob-simulator
git clone https://github.com/Akshith-Gandham/pairs-trading
git clone https://github.com/Akshith-Gandham/execution-tca

pip install -e "../lob-simulator"
pip install -e "../pairs-trading"
pip install -e "."
```

---

## Usage

```powershell
# Set encoding for Greek symbols in output
$env:PYTHONIOENCODING = "utf-8"

# Calibrate Kyle λ across informed fractions — verifies λ ∝ informed flow
python scripts\run_tca.py --mode screen

# Compare TWAP vs VWAP vs AC-optimal over Monte Carlo LOB paths
python scripts\run_tca.py --mode single --qty 1000 --intervals 10 --n-sims 100

# Run StatArb walk-forward, overlay realistic execution costs, show net Sharpe
python scripts\run_tca.py --mode statarb

# Tests
python -m pytest tests\ -v
```

### CLI options (`--mode single`)

| Flag | Default | Description |
|------|---------|-------------|
| `--qty` | 1000 | Shares to execute |
| `--intervals` | 10 | Number of child order intervals |
| `--side` | buy | buy or sell |
| `--n-sims` | 50 | Monte Carlo paths |
| `--gamma` | 1e-6 | AC permanent impact coefficient |
| `--eta` | 1e-5 | AC temporary impact coefficient |
| `--sigma` | 0.02 | Price volatility |
| `--risk-aversion` | 1.0 | λ parameter — traces the efficient frontier |

---

## Key Results

**Screen mode** (default params, 500 LOB steps):

```
informed_frac   kyle_lambda   impact_1000sh_bps
          0.1      0.001972              359.28
          0.2      0.004017              359.28
          0.4      0.006702              359.28
          0.8      0.012312              359.28
```

Kyle λ is monotone increasing with informed fraction — more information asymmetry → more adverse price impact per unit of order flow. The square-root law impact is constant across rows because it depends on σ and ADV, not on *who* is trading.

**Single mode** (1000 shares, 10 intervals, 50 sims):

```
Strategy   Mean Cost bps   Std bps   P95 bps   Fill Rate
    TWAP            1.10     10.20     15.83       1.000
    VWAP            1.10     10.20     15.83       1.000
AC-optimal          2.45      2.93      6.97       1.000
```

AC-optimal front-loads trades relative to TWAP → higher mean cost but 3.5× lower standard deviation. This is the cost-risk tradeoff the efficient frontier quantifies.

---

## Dependencies

- `lobsim` — LOB matching engine (Cython), price processes, order flow simulation
- `statarb` — Kalman hedge ratio, pairs backtest, walk-forward validation
- `numpy`, `pandas`, `scipy` — numerics
- `yfinance` — real intraday data (optional; synthetic mode works offline)
- `matplotlib` — notebook plots
