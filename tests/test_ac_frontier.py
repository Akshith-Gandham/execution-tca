import numpy as np
import pytest

from executiontca.execution import ac_efficient_frontier, ac_optimal_trajectory, twap_schedule
from executiontca.impact import ACParams


@pytest.fixture
def params():
    return ACParams(gamma=1e-6, eta=1e-5, sigma=0.02, T=1.0, N=10)


def test_trajectory_sums_to_X(params):
    for lam in [1e-4, 1.0, 1e4]:
        v = ac_optimal_trajectory(100, params, lam)
        assert v.sum() == pytest.approx(100.0, abs=1e-4)


def test_low_risk_aversion_approaches_twap(params):
    twap = twap_schedule(100, params.N)
    ac_low = ac_optimal_trajectory(100, params, risk_aversion=1e-6)
    rel_error = np.max(np.abs(ac_low - twap)) / (100.0 / params.N)
    assert rel_error < 0.01, f"Low λ trajectory should be near TWAP, rel_error={rel_error:.4f}"


def test_high_risk_aversion_front_loads(params):
    v = ac_optimal_trajectory(100, params, risk_aversion=1e4)
    # First interval should carry significantly more than uniform share
    uniform = 100.0 / params.N
    assert v[0] > uniform * 2, f"High λ should front-load, v[0]={v[0]:.2f} vs uniform={uniform:.2f}"


def test_all_trajectories_non_negative(params):
    for lam in np.logspace(-6, 4, 20):
        v = ac_optimal_trajectory(100, params, lam)
        assert np.all(v >= -1e-9), f"Negative trade quantity at lambda={lam}"


def test_frontier_expected_cost_monotone(params):
    frontier = ac_efficient_frontier(100, params, n_points=20)
    # As risk_aversion increases (faster), expected cost increases (more impact)
    costs = frontier["expected_cost_bps"].values
    # Allow small tolerance for floating-point monotonicity
    diffs = np.diff(costs)
    violations = np.sum(diffs < -0.1)
    assert violations == 0, f"Expected cost should be non-decreasing in risk_aversion, {violations} violations"


def test_frontier_std_cost_monotone_decreasing(params):
    frontier = ac_efficient_frontier(100, params, n_points=20)
    # As risk_aversion increases (faster), variance (timing risk) decreases
    stds = frontier["std_cost_bps"].values
    diffs = np.diff(stds)
    violations = np.sum(diffs > 0.1)
    assert violations == 0, f"Std cost should be non-increasing in risk_aversion, {violations} violations"


def test_frontier_columns(params):
    frontier = ac_efficient_frontier(100, params, n_points=10)
    assert set(frontier.columns) >= {"risk_aversion", "expected_cost_bps", "std_cost_bps"}
    assert len(frontier) == 10
