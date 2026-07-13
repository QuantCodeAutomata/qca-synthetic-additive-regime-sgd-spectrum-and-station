"""Synthetic dataset generators for SDE trajectories and noisy-SGD weight matrices."""

import os
import sys
from pathlib import Path

# Ensure the project root is on sys.path so src.* imports work regardless of
# where this script is invoked from.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.simulation import (
    generate_trajectories,
    noisy_sgd_matrix,
)

# Data directory (same directory as this file).
_DATA_DIR = Path(__file__).resolve().parent


def generate_ou_dataset(
    n_traj: int = 100,
    T: float = 10.0,
    dt: float = 0.01,
    D: float = 0.5,
    kappa: float = 1.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate OU process trajectories and persist them to a CSV file.

    Each row of the resulting DataFrame records the trajectory index, the
    discretised time point, and the 1-D position value.

    Parameters
    ----------
    n_traj:
        Number of independent trajectories.
    T:
        Total simulation time per trajectory.
    dt:
        Euler-Maruyama time step.
    D:
        Diffusion coefficient.
    kappa:
        OU mean-reversion rate.
    seed:
        Master random seed.

    Returns
    -------
    pd.DataFrame
        Tidy DataFrame with columns ``['traj_id', 'time', 'x']``.
        Also saved to ``data/ou_trajectories.csv``.
    """
    trajectories = generate_trajectories(
        n_traj=n_traj,
        T=T,
        dt=dt,
        D=D,
        kappa=kappa,
        seed=seed,
    )

    n_steps = int(T / dt)
    time_grid = np.arange(n_steps) * dt

    records = []
    for traj_id, traj in enumerate(trajectories):
        for t_idx in range(len(traj)):
            records.append(
                {
                    "traj_id": traj_id,
                    "time": time_grid[t_idx],
                    "x": float(traj[t_idx, 0]),
                }
            )

    df = pd.DataFrame(records)
    save_path = _DATA_DIR / "ou_trajectories.csv"
    df.to_csv(save_path, index=False)
    print(f"Saved OU dataset  : {save_path}  shape={df.shape}")
    return df


def generate_weight_matrix_dataset(
    m: int = 10,
    n: int = 8,
    eta: float = 0.01,
    D: float = 0.5,
    beta1: float = 1.0,
    n_steps: int = 5000,
    burn_in: int = 1000,
    seed: int = 42,
) -> list:
    """Generate a noisy-SGD trajectory of (m, n) weight matrices.

    The loss used is a scaled Frobenius regularisation::

        L(W) = (beta1 / 4) * ||W||_F^2,  grad_L(W) = (beta1 / 2) * W

    so that the stationary fluctuation scale is set by beta1 / (eta * D).
    Matrices are sampled from the chain at every step and the post-burn-in
    portion is returned and individually saved as ``.npy`` files.

    Parameters
    ----------
    m:
        Number of rows of the weight matrix.
    n:
        Number of columns of the weight matrix.
    eta:
        SGD learning rate.
    D:
        Noise diffusion coefficient.
    beta1:
        Regularisation (inverse-temperature) coefficient controlling loss
        curvature; appears in the theoretical singular-value density (Eq. 7).
    n_steps:
        Total SGD steps to simulate.
    burn_in:
        Number of leading snapshots to discard as burn-in.
    seed:
        Random seed.

    Returns
    -------
    list of np.ndarray
        Post-burn-in weight matrices, each of shape (m, n).
        Also saved to ``data/weight_matrices/`` as ``W_{step}.npy``.
    """
    rng = np.random.default_rng(seed)
    W0 = rng.standard_normal((m, n)) * 0.1

    # Gradient of L(W) = (beta1/4) * ||W||_F^2
    def grad_func(W: np.ndarray) -> np.ndarray:
        return (beta1 / 2.0) * W

    all_matrices = noisy_sgd_matrix(
        W0=W0,
        grad_func=grad_func,
        eta=eta,
        D=D,
        n_steps=n_steps,
        delta_s=1.0,
        seed=seed,
        save_every=1,
    )

    post_burnin = all_matrices[burn_in:]

    # Persist matrices.
    save_dir = _DATA_DIR / "weight_matrices"
    save_dir.mkdir(exist_ok=True)

    for step_idx, W in enumerate(post_burnin):
        np.save(save_dir / f"W_{step_idx:05d}.npy", W)

    print(
        f"Saved weight matrices: {save_dir}  "
        f"count={len(post_burnin)}  shape={post_burnin[0].shape}"
    )
    return post_burnin


def main() -> None:
    """Run both generators and print summary shapes."""
    print("=== Generating OU trajectory dataset ===")
    df = generate_ou_dataset()
    print(f"  DataFrame shape : {df.shape}")
    print(f"  Columns         : {list(df.columns)}")

    print("\n=== Generating weight matrix dataset ===")
    matrices = generate_weight_matrix_dataset()
    print(f"  Post-burn-in matrices : {len(matrices)}")
    print(f"  Matrix shape          : {matrices[0].shape}")


if __name__ == "__main__":
    main()
