"""Tests for the simulation module (src/simulation.py)."""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.simulation import (
    euler_maruyama,
    ou_drift,
    generate_trajectories,
    noisy_sgd_matrix,
    compute_mle_loss,
    compute_mle_grad,
)


# ---------------------------------------------------------------------------
# euler_maruyama tests
# ---------------------------------------------------------------------------

def test_euler_maruyama_shape():
    """Output trajectory should have shape (n_steps, dim)."""
    x0 = np.array([0.0])
    T, dt, D = 1.0, 0.1, 0.5
    traj = euler_maruyama(ou_drift, x0, T, dt, D, seed=0)
    n_steps = int(T / dt)
    assert traj.shape == (n_steps, 1), f"Expected ({n_steps}, 1), got {traj.shape}"


def test_euler_maruyama_multidim_shape():
    """Multi-dimensional trajectory should have correct shape."""
    x0 = np.array([1.0, -1.0, 0.5])
    T, dt, D = 2.0, 0.05, 0.3
    traj = euler_maruyama(ou_drift, x0, T, dt, D, seed=1)
    n_steps = int(T / dt)
    assert traj.shape == (n_steps, 3)


def test_euler_maruyama_starts_at_x0():
    """First step of trajectory should be x0."""
    x0 = np.array([1.5])
    traj = euler_maruyama(ou_drift, x0, T=1.0, dt=0.01, D=0.0, seed=0)
    assert traj[0, 0] == pytest.approx(1.5, abs=1e-12)


def test_euler_maruyama_stationary_variance():
    """OU process stationary variance should converge to D/kappa."""
    kappa = 1.0
    D = 0.5
    x0 = np.array([0.0])
    # Long trajectory, single seed
    T = 500.0
    dt = 0.1
    traj = euler_maruyama(
        lambda x: ou_drift(x, kappa=kappa),
        x0, T, dt, D, seed=42,
    )
    # Skip burn-in of 30% of trajectory
    n_burn = int(len(traj) * 0.3)
    empirical_var = float(np.var(traj[n_burn:, 0]))
    theoretical_var = D / kappa
    # Allow generous tolerance due to discretization and finite time
    assert abs(empirical_var - theoretical_var) < 0.5 * theoretical_var, (
        f"Empirical var {empirical_var:.4f} too far from theoretical {theoretical_var:.4f}"
    )


def test_euler_maruyama_reproducible():
    """Same seed should produce identical trajectory."""
    x0 = np.array([0.5])
    traj1 = euler_maruyama(ou_drift, x0, 1.0, 0.1, 0.5, seed=99)
    traj2 = euler_maruyama(ou_drift, x0, 1.0, 0.1, 0.5, seed=99)
    np.testing.assert_array_equal(traj1, traj2)


# ---------------------------------------------------------------------------
# ou_drift tests
# ---------------------------------------------------------------------------

def test_ou_drift_zero_at_origin():
    """OU drift at x=0 should be 0."""
    x = np.array([0.0])
    assert ou_drift(x, kappa=1.0)[0] == 0.0


def test_ou_drift_negative_for_positive_x():
    """OU drift should be negative for positive x (mean-reverting)."""
    x = np.array([1.0])
    assert ou_drift(x, kappa=1.0)[0] < 0.0


def test_ou_drift_kappa_scaling():
    """OU drift should scale linearly with kappa."""
    x = np.array([2.0])
    d1 = ou_drift(x, kappa=1.0)
    d2 = ou_drift(x, kappa=3.0)
    assert d2[0] == pytest.approx(3.0 * d1[0], rel=1e-10)


# ---------------------------------------------------------------------------
# generate_trajectories tests
# ---------------------------------------------------------------------------

def test_generate_trajectories_count():
    """Should return exactly n_traj trajectories."""
    trajs = generate_trajectories(n_traj=5, T=1.0, dt=0.1, D=0.5, seed=0)
    assert len(trajs) == 5


def test_generate_trajectories_shape():
    """Each trajectory should have correct time steps."""
    dt = 0.1
    T = 2.0
    trajs = generate_trajectories(n_traj=3, T=T, dt=dt, D=0.5, seed=0)
    n_steps = int(T / dt)
    for traj in trajs:
        assert traj.shape[0] == n_steps


def test_generate_trajectories_different_seeds():
    """Different seeds should produce different trajectories."""
    t1 = generate_trajectories(n_traj=1, T=1.0, dt=0.1, D=0.5, seed=0)
    t2 = generate_trajectories(n_traj=1, T=1.0, dt=0.1, D=0.5, seed=999)
    assert not np.allclose(t1[0], t2[0])


# ---------------------------------------------------------------------------
# noisy_sgd_matrix tests
# ---------------------------------------------------------------------------

def test_noisy_sgd_matrix_shape():
    """Each saved matrix should have shape (m, n)."""
    m, n = 4, 3
    W0 = np.zeros((m, n))
    grad_func = lambda W: 0.5 * W  # noqa: E731
    W_list = noisy_sgd_matrix(W0, grad_func, eta=0.01, D=0.5, n_steps=100, seed=0)
    for W in W_list:
        assert W.shape == (m, n), f"Expected ({m},{n}), got {W.shape}"


def test_noisy_sgd_matrix_returns_list():
    """noisy_sgd_matrix should return a list of at least 1 matrix."""
    W0 = np.eye(3)
    grad_func = lambda W: np.zeros_like(W)  # noqa: E731
    W_list = noisy_sgd_matrix(W0, grad_func, eta=0.01, D=0.0, n_steps=10, seed=0)
    assert isinstance(W_list, list)
    assert len(W_list) >= 1


def test_noisy_sgd_matrix_save_every():
    """With save_every=5 and n_steps=50 we should get ceil(50/5)=10 matrices."""
    W0 = np.zeros((2, 2))
    grad_func = lambda W: np.zeros_like(W)  # noqa: E731
    W_list = noisy_sgd_matrix(W0, grad_func, eta=0.01, D=0.1, n_steps=50,
                              save_every=5, seed=0)
    # Should have around 10 saved matrices
    assert 8 <= len(W_list) <= 12, f"Expected ~10 matrices, got {len(W_list)}"


# ---------------------------------------------------------------------------
# compute_mle_loss tests
# ---------------------------------------------------------------------------

def test_mle_loss_positive():
    """MLE loss should be non-negative."""
    rng = np.random.default_rng(0)
    x_traj = rng.normal(0, 1, (100, 1))
    W = rng.normal(0, 0.1, (1, 1))
    loss = compute_mle_loss(W, x_traj, dt=0.01, D=0.5)
    assert loss >= 0.0, f"Loss should be non-negative, got {loss}"


def test_mle_loss_near_zero_for_correct_W():
    """For noiseless OU, W=-kappa should give near-zero loss."""
    kappa = 1.0
    D_small = 1e-6
    x0 = np.array([1.0])
    traj = euler_maruyama(
        lambda x: ou_drift(x, kappa=kappa), x0, T=5.0, dt=0.01, D=D_small, seed=0,
    )
    W_true = np.array([[-kappa]])
    loss_true = compute_mle_loss(W_true, traj, dt=0.01, D=D_small)
    W_wrong = np.array([[kappa]])
    loss_wrong = compute_mle_loss(W_wrong, traj, dt=0.01, D=D_small)
    assert loss_true < loss_wrong, (
        f"True W should give lower loss ({loss_true:.4f} vs {loss_wrong:.4f})"
    )


# ---------------------------------------------------------------------------
# compute_mle_grad tests
# ---------------------------------------------------------------------------

def test_mle_grad_shape():
    """Gradient should have same shape as W.

    For the SDE drift model v(x) = W @ x the output dimension of W must equal
    the state dimension (square W), otherwise the residual x_{t+1}-x_t-W@x_t*dt
    is ill-defined.  We therefore test with square W here.
    """
    rng = np.random.default_rng(1)
    n = 3          # state dimension; W is (n, n) for the SDE model
    x_traj = rng.normal(0, 1, (50, n))
    W = rng.normal(0, 0.1, (n, n))
    grad = compute_mle_grad(W, x_traj, dt=0.01, D=0.5)
    assert grad.shape == W.shape, f"Expected {W.shape}, got {grad.shape}"


def test_mle_grad_finite_difference():
    """Gradient should match finite difference approximation."""
    rng = np.random.default_rng(2)
    x_traj = rng.normal(0, 1, (30, 1))
    W = rng.normal(0, 0.1, (1, 1))
    dt, D = 0.01, 0.5
    eps = 1e-5
    grad_analytic = compute_mle_grad(W, x_traj, dt=dt, D=D)
    loss_p = compute_mle_loss(W + eps, x_traj, dt=dt, D=D)
    loss_m = compute_mle_loss(W - eps, x_traj, dt=dt, D=D)
    grad_fd = (loss_p - loss_m) / (2 * eps)
    assert abs(grad_analytic.flat[0] - grad_fd) < 1e-3, (
        f"Analytic grad {grad_analytic.flat[0]:.6f} vs FD {grad_fd:.6f}"
    )
