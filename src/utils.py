"""Utility functions: sign alignment, distances, normalisation, plots, and statistics."""

import random
from typing import Callable, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless environments
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg
import scipy.stats


# ---------------------------------------------------------------------------
# Linear-algebra helpers
# ---------------------------------------------------------------------------

def align_svec_signs(U1: np.ndarray, U2: np.ndarray) -> np.ndarray:
    """Align column signs of U2 so each column best matches the corresponding column of U1.

    For each column k the sign is chosen so that U1[:, k] · U2[:, k] >= 0.

    Parameters
    ----------
    U1:
        Reference matrix of shape (m, r).
    U2:
        Matrix to align, of shape (m, r).

    Returns
    -------
    np.ndarray
        Sign-aligned copy of U2 with the same shape.
    """
    U1 = np.asarray(U1, dtype=float)
    U2 = np.asarray(U2, dtype=float)
    dots = np.einsum("ij,ij->j", U1, U2)  # column-wise dot products
    signs = np.where(dots >= 0, 1.0, -1.0)
    return U2 * signs[np.newaxis, :]


def principal_angles(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute the principal angles between the column spaces of A and B.

    Thin wrappers around :func:`scipy.linalg.subspace_angles`.

    Parameters
    ----------
    A:
        Matrix whose columns span the first subspace, shape (m, p).
    B:
        Matrix whose columns span the second subspace, shape (m, q).

    Returns
    -------
    np.ndarray
        Principal angles in radians, shape (min(p, q),), in ascending order.
    """
    return scipy.linalg.subspace_angles(A, B)


def cosine_similarity_vecs(v1: np.ndarray, v2: np.ndarray) -> float:
    """Cosine similarity between two vectors.

    Parameters
    ----------
    v1, v2:
        1-D arrays of the same length.

    Returns
    -------
    float
        Cosine similarity in [-1, 1].
    """
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / denom)


# ---------------------------------------------------------------------------
# Statistical distances
# ---------------------------------------------------------------------------

def wasserstein_1d(x: np.ndarray, y: np.ndarray) -> float:
    """1-D Wasserstein (Earth Mover's) distance between two sample distributions.

    Parameters
    ----------
    x, y:
        1-D arrays of samples (need not be equal length).

    Returns
    -------
    float
        Wasserstein-1 distance.
    """
    return float(scipy.stats.wasserstein_distance(x, y))


# ---------------------------------------------------------------------------
# Matrix normalisation
# ---------------------------------------------------------------------------

def row_normalize(W: np.ndarray) -> tuple:
    """Normalise each row of W so that its entries sum to 1.

    Rows whose sum is zero (or very small) are left unchanged and flagged.

    Parameters
    ----------
    W:
        Matrix of shape (m, n).

    Returns
    -------
    tuple
        ``(W_norm, valid_rows)`` where W_norm has the same shape as W and
        valid_rows is a boolean array of shape (m,) that is True for rows
        with nonzero sum.
    """
    W = np.asarray(W, dtype=float)
    row_sums = W.sum(axis=1)
    valid_rows = row_sums != 0.0
    W_norm = W.copy()
    W_norm[valid_rows] = W[valid_rows] / row_sums[valid_rows, np.newaxis]
    return W_norm, valid_rows


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_singular_values(
    sigma_list: list,
    labels: list,
    title: str,
    save_path: Optional[str] = None,
) -> None:
    """Plot scree plots (singular value spectra) for one or more matrices.

    Parameters
    ----------
    sigma_list:
        List of 1-D arrays of singular values; one array per matrix.
    labels:
        Legend labels, one per element of sigma_list.
    title:
        Figure title.
    save_path:
        If given, save the figure to this file path; otherwise display it.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    for sigma, label in zip(sigma_list, labels):
        ax.plot(np.arange(1, len(sigma) + 1), sigma, marker="o", markersize=4, label=label)
    ax.set_xlabel("Index k")
    ax.set_ylabel("Singular value σ_k")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    else:
        plt.show()
    plt.close(fig)


def plot_density_comparison(
    samples: np.ndarray,
    theory_func: Callable[[np.ndarray], np.ndarray],
    title: str,
    save_path: Optional[str] = None,
) -> None:
    """Plot empirical density (histogram) alongside a theoretical curve.

    Parameters
    ----------
    samples:
        1-D array of observed values.
    theory_func:
        Callable mapping a grid of x values to theoretical density values.
    title:
        Figure title.
    save_path:
        File path to save the figure; displays interactively if None.
    """
    samples = np.asarray(samples, dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.hist(samples, bins=40, density=True, alpha=0.5, color="steelblue", label="Empirical")

    x_grid = np.linspace(samples.min(), samples.max(), 300)
    ax.plot(x_grid, theory_func(x_grid), color="firebrick", linewidth=2, label="Theoretical")

    ax.set_xlabel("Value")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    else:
        plt.show()
    plt.close(fig)


def plot_qq(
    samples: np.ndarray,
    theory_ppf: Callable[[np.ndarray], np.ndarray],
    title: str,
    save_path: Optional[str] = None,
) -> None:
    """QQ plot comparing sample quantiles to a theoretical distribution.

    Parameters
    ----------
    samples:
        1-D array of observed values.
    theory_ppf:
        Percent-point function (inverse CDF) of the theoretical distribution.
        Accepts a float or array of probabilities in (0, 1).
    title:
        Figure title.
    save_path:
        File path to save the figure; displays interactively if None.
    """
    samples = np.asarray(samples, dtype=float)
    n = len(samples)
    probs = (np.arange(1, n + 1) - 0.5) / n  # Hazen plotting positions

    empirical_q = np.sort(samples)
    theoretical_q = theory_ppf(probs)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(theoretical_q, empirical_q, s=12, alpha=0.6, color="steelblue")

    q_min = min(theoretical_q.min(), empirical_q.min())
    q_max = max(theoretical_q.max(), empirical_q.max())
    ax.plot([q_min, q_max], [q_min, q_max], "r--", linewidth=1.5, label="y = x")

    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Empirical quantiles")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    else:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Random seed
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Set both numpy and Python random module seeds.

    Parameters
    ----------
    seed:
        Integer seed value.
    """
    np.random.seed(seed)
    random.seed(seed)


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------

def compute_skewness(x: np.ndarray) -> float:
    """Compute the sample skewness (Fisher definition, bias-corrected).

    Parameters
    ----------
    x:
        1-D array of samples.

    Returns
    -------
    float
        Sample skewness.
    """
    return float(scipy.stats.skew(x, bias=False))


def compute_kurtosis(x: np.ndarray) -> float:
    """Compute the sample excess kurtosis (Fisher definition, bias-corrected).

    Excess kurtosis is kurtosis minus 3, so that a normal distribution has
    excess kurtosis 0.

    Parameters
    ----------
    x:
        1-D array of samples.

    Returns
    -------
    float
        Sample excess kurtosis.
    """
    return float(scipy.stats.kurtosis(x, fisher=True, bias=False))
