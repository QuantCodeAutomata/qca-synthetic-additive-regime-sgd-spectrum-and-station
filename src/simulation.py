"""SDE simulation and MLE estimation functions for linear drift models."""

from typing import Callable, Optional

import numpy as np


def euler_maruyama(
    v_func: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    T: float,
    dt: float,
    D: float,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Simulate SDE dx = v(x)dt + sqrt(2D)dB using Euler-Maruyama.

    Parameters
    ----------
    v_func:
        Drift function mapping state x to drift array of the same shape.
    x0:
        Initial state of shape (dim,).
    T:
        Total simulation time.
    dt:
        Time step size.
    D:
        Diffusion coefficient (scalar).
    seed:
        Optional random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Trajectory array of shape (steps, dim) where steps = int(T / dt).
    """
    if seed is not None:
        np.random.seed(seed)

    x0 = np.atleast_1d(np.asarray(x0, dtype=float))
    dim = x0.shape[0]
    n_steps = int(T / dt)

    trajectory = np.empty((n_steps, dim))
    x = x0.copy()
    noise_scale = np.sqrt(2.0 * D * dt)

    for i in range(n_steps):
        trajectory[i] = x
        x = x + v_func(x) * dt + noise_scale * np.random.randn(dim)

    return trajectory


def ou_drift(x: np.ndarray, kappa: float = 1.0) -> np.ndarray:
    """Mean-reverting (Ornstein-Uhlenbeck) drift v(x) = -kappa * x.

    Parameters
    ----------
    x:
        Current state array.
    kappa:
        Mean-reversion rate (positive scalar).

    Returns
    -------
    np.ndarray
        Drift array -kappa * x.
    """
    return -kappa * np.asarray(x, dtype=float)


def generate_trajectories(
    n_traj: int,
    T: float,
    dt: float,
    D: float,
    kappa: float = 1.0,
    x0_range: tuple = (-2, 2),
    seed: Optional[int] = None,
) -> list:
    """Generate multiple independent SDE trajectories with OU drift.

    Each trajectory starts from a uniformly sampled initial condition within
    ``x0_range`` and is simulated via :func:`euler_maruyama`.

    Parameters
    ----------
    n_traj:
        Number of trajectories to generate.
    T:
        Total simulation time per trajectory.
    dt:
        Time step size.
    D:
        Diffusion coefficient.
    kappa:
        OU mean-reversion rate.
    x0_range:
        (low, high) bounds for uniform sampling of initial states.
    seed:
        Base random seed; per-trajectory seeds are derived from this.

    Returns
    -------
    list of np.ndarray
        List of trajectory arrays, each of shape (steps, 1).
    """
    rng = np.random.default_rng(seed)
    x0_values = rng.uniform(x0_range[0], x0_range[1], size=n_traj)

    trajectories = []
    for x0_val in x0_values:
        traj_seed = int(rng.integers(0, 2**31))
        traj = euler_maruyama(
            v_func=lambda x, k=kappa: ou_drift(x, k),
            x0=np.array([x0_val]),
            T=T,
            dt=dt,
            D=D,
            seed=traj_seed,
        )
        trajectories.append(traj)

    return trajectories


def noisy_sgd_matrix(
    W0: np.ndarray,
    grad_func: Callable[[np.ndarray], np.ndarray],
    eta: float,
    D: float,
    n_steps: int,
    delta_s: float = 1.0,
    seed: Optional[int] = None,
    save_every: int = 1,
) -> list:
    """Simulate noisy SGD on a matrix-valued weight variable.

    Update rule::

        W_{s+1} = W_s - eta * grad_L(W_s) * delta_s + sqrt(2*eta*D*delta_s) * Xi_s

    where ``Xi_s`` is an i.i.d. Gaussian random matrix at each step.

    Parameters
    ----------
    W0:
        Initial weight matrix of shape (m, n).
    grad_func:
        Callable returning the gradient matrix of the same shape as W.
    eta:
        Learning rate.
    D:
        Noise diffusion coefficient.
    n_steps:
        Total number of SGD update steps.
    delta_s:
        Step-size scaling factor (analogous to dt in continuous time).
    seed:
        Optional random seed.
    save_every:
        Snapshot interval; matrix is saved every ``save_every`` steps.

    Returns
    -------
    list of np.ndarray
        Saved weight matrix snapshots.
    """
    if seed is not None:
        np.random.seed(seed)

    W = W0.astype(float).copy()
    noise_scale = np.sqrt(2.0 * eta * D * delta_s)
    saved: list = []

    for s in range(n_steps):
        if s % save_every == 0:
            saved.append(W.copy())
        grad = grad_func(W)
        Xi = np.random.randn(*W.shape)
        W = W - eta * grad * delta_s + noise_scale * Xi

    return saved


def compute_mle_loss(
    W: np.ndarray,
    x_traj: np.ndarray,
    dt: float,
    D: float,
) -> float:
    """Compute the MLE loss for the linear drift model v_hat(x; W) = W @ x.

    The loss is the negative log-likelihood of the trajectory under the
    Euler-Maruyama discretisation::

        L_MLE = 1/(4*D*T*dt) * sum_t ||x_{t+1} - x_t - W @ x_t * dt||^2

    where T = (n_steps - 1) * dt is the total observation time.

    Parameters
    ----------
    W:
        Weight matrix of shape (dim, dim).
    x_traj:
        Trajectory array of shape (n_steps, dim).
    dt:
        Time step size.
    D:
        Diffusion coefficient.

    Returns
    -------
    float
        Scalar MLE loss value.
    """
    x_t = x_traj[:-1]    # (n_steps-1, dim)
    x_tp1 = x_traj[1:]   # (n_steps-1, dim)

    residuals = x_tp1 - x_t - (W @ x_t.T).T * dt  # (n_steps-1, dim)

    n_steps = x_traj.shape[0] - 1
    T_total = n_steps * dt

    return float(np.sum(residuals ** 2) / (4.0 * D * T_total * dt))


def compute_mle_grad(
    W: np.ndarray,
    x_traj: np.ndarray,
    dt: float,
    D: float,
) -> np.ndarray:
    """Compute the gradient of the MLE loss with respect to W.

    Differentiating ``L_MLE`` yields::

        dL/dW = -1/(2*D*T) * sum_t outer(residual_t, x_t)
              = -(residuals.T @ x_t) / (2*D*T)

    where residual_t = x_{t+1} - x_t - W @ x_t * dt and T = (n_steps-1)*dt.

    Parameters
    ----------
    W:
        Weight matrix of shape (m, dim).
    x_traj:
        Trajectory array of shape (n_steps, dim).
    dt:
        Time step size.
    D:
        Diffusion coefficient.

    Returns
    -------
    np.ndarray
        Gradient array of the same shape as W.
    """
    x_t = x_traj[:-1]    # (n_steps-1, dim)
    x_tp1 = x_traj[1:]   # (n_steps-1, dim)

    residuals = x_tp1 - x_t - (W @ x_t.T).T * dt  # (n_steps-1, dim)

    n_steps = x_traj.shape[0] - 1
    T_total = n_steps * dt

    # dL/dW = -(1/(2*D*T)) * residuals.T @ x_t
    return -(residuals.T @ x_t) / (2.0 * D * T_total)
