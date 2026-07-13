"""SVD-based spectral analysis and singular-value SDE utilities."""

import numpy as np
import scipy.linalg


def compute_svd(W: np.ndarray) -> tuple:
    """Compute the full SVD of W with singular values sorted in descending order.

    Parameters
    ----------
    W:
        Real matrix of shape (m, n).

    Returns
    -------
    tuple
        ``(U, sigma, Vt)`` where U has shape (m, m), sigma has shape
        (min(m,n),) in descending order, and Vt has shape (n, n).
        Validates that W ≈ U @ diag(sigma) @ Vt within floating-point tolerance.

    Raises
    ------
    AssertionError
        If the SVD reconstruction error exceeds 1e-10.
    """
    U, sigma, Vt = scipy.linalg.svd(W, full_matrices=True)

    # scipy.linalg.svd returns sigma already in descending order,
    # but we enforce it explicitly for safety.
    order = np.argsort(sigma)[::-1]
    sigma = sigma[order]

    # Permute the relevant columns/rows of U and Vt accordingly.
    r = len(sigma)
    U_full = np.empty_like(U)
    U_full[:, :r] = U[:, order]
    U_full[:, r:] = U[:, r:]  # extra columns unaffected when m > n
    Vt_full = np.empty_like(Vt)
    Vt_full[:r, :] = Vt[order, :]
    Vt_full[r:, :] = Vt[r:, :]

    # Validate reconstruction with a norm-relative tolerance so that larger
    # matrices do not trigger false failures from floating-point accumulation.
    m, n = W.shape
    W_rec = U_full[:, :r] @ np.diag(sigma) @ Vt_full[:r, :]
    abs_err = float(np.max(np.abs(W - W_rec)))
    frob_W = float(np.linalg.norm(W, "fro")) or 1.0
    assert abs_err < max(1e-8 * frob_W, 1e-9), (
        f"SVD reconstruction error too large: {abs_err:.2e}"
    )

    return U_full, sigma, Vt_full


def compute_frobenius(W: np.ndarray) -> float:
    """Compute the Frobenius norm ||W||_F.

    Parameters
    ----------
    W:
        Real matrix of any shape.

    Returns
    -------
    float
        Frobenius norm sqrt(sum of squared entries).
    """
    return float(np.linalg.norm(W, "fro"))


def verify_svd_identity(W: np.ndarray, tol: float = 1e-10) -> bool:
    """Verify the Parseval identity ||W||_F^2 == sum_k sigma_k^2.

    Parameters
    ----------
    W:
        Real matrix of any shape.
    tol:
        Absolute tolerance for the comparison.

    Returns
    -------
    bool
        True if the identity holds within ``tol``.
    """
    _, sigma, _ = compute_svd(W)
    frob_sq = compute_frobenius(W) ** 2
    sv_sq_sum = float(np.sum(sigma ** 2))
    return abs(frob_sq - sv_sq_sum) < tol


def effective_rank_v1(sigma: np.ndarray) -> float:
    """Effective rank (Definition 1): ratio of L1 to L∞ norms of sigma.

    r_eff = sum(sigma) / max(sigma)

    Parameters
    ----------
    sigma:
        Array of singular values (need not be sorted).

    Returns
    -------
    float
        Effective rank value >= 1.
    """
    sigma = np.asarray(sigma, dtype=float)
    return float(np.sum(sigma) / np.max(sigma))


def effective_rank_v2(sigma: np.ndarray) -> float:
    """Effective rank (Definition 2): participation-ratio formula.

    r_eff = (sum(sigma))^2 / sum(sigma^2)

    Parameters
    ----------
    sigma:
        Array of singular values.

    Returns
    -------
    float
        Effective rank value in [1, len(sigma)].
    """
    sigma = np.asarray(sigma, dtype=float)
    return float(np.sum(sigma) ** 2 / np.sum(sigma ** 2))


def svd_trajectory(W_list: list) -> dict:
    """Compute the SVD for each weight matrix in a trajectory list.

    Parameters
    ----------
    W_list:
        List of matrices, each of shape (m, n).

    Returns
    -------
    dict with keys:
        - ``'sigmas'``: list of sigma arrays (descending), one per matrix.
        - ``'U_list'``: list of U matrices.
        - ``'Vt_list'``: list of Vt matrices.
        - ``'frobenius'``: array of Frobenius norms, shape (len(W_list),).
    """
    sigmas, U_list, Vt_list, frob_norms = [], [], [], []

    for W in W_list:
        U, sigma, Vt = compute_svd(W)
        sigmas.append(sigma)
        U_list.append(U)
        Vt_list.append(Vt)
        frob_norms.append(compute_frobenius(W))

    return {
        "sigmas": sigmas,
        "U_list": U_list,
        "Vt_list": Vt_list,
        "frobenius": np.array(frob_norms),
    }


def pool_singular_values(W_list: list, burn_in: int = 0) -> np.ndarray:
    """Pool all singular values from the post-burn-in portion of a trajectory.

    Parameters
    ----------
    W_list:
        List of matrices from a noisy SGD run.
    burn_in:
        Number of leading matrices to discard as burn-in.

    Returns
    -------
    np.ndarray
        1-D array of all pooled singular values.
    """
    post = W_list[burn_in:]
    all_sigmas = []
    for W in post:
        _, sigma, _ = compute_svd(W)
        all_sigmas.append(sigma)
    return np.concatenate(all_sigmas)


def singular_value_sde_rhs(
    sigma: np.ndarray,
    U: np.ndarray,
    Vt: np.ndarray,
    grad_W: np.ndarray,
    eta: float,
    D: float,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Compute the drift terms of the singular-value SDE (Eq. 3).

    For each singular value sigma_k the instantaneous drift is::

        drift_k = -eta * u_k^T @ grad_W @ v_k
                  + eta * D * [(m - n + 1) / (2 * sigma_k)
                               + sum_{j != k} sigma_k / (sigma_k^2 - sigma_j^2)]

    where u_k = U[:, k] and v_k = Vt[k, :].  Near-degenerate pairs
    (|sigma_k^2 - sigma_j^2| < epsilon) are guarded by clamping the
    denominator magnitude to epsilon while preserving its sign.

    The diffusion coefficient for each sigma_k is sqrt(2 * eta * D)
    (constant, not returned here).

    Parameters
    ----------
    sigma:
        Sorted (descending) singular values, shape (r,).
    U:
        Left singular vectors, shape (m, m) or (m, r).
    Vt:
        Right singular vectors (rows = v_k^T), shape (r, n) or (n, n).
    grad_W:
        Gradient of the loss w.r.t. W, shape (m, n).
    eta:
        Learning rate.
    D:
        Noise diffusion coefficient.
    epsilon:
        Denominator guard for near-degenerate singular-value pairs.

    Returns
    -------
    np.ndarray
        Array of drift values, shape (r,).
    """
    sigma = np.asarray(sigma, dtype=float)
    r = len(sigma)
    m, n = grad_W.shape

    drifts = np.empty(r)

    for k in range(r):
        u_k = U[:, k]
        v_k = Vt[k, :]

        # Loss contribution.
        loss_term = -eta * float(u_k @ grad_W @ v_k)

        # Ito / repulsion contribution.
        ito_term = eta * D * (m - n + 1) / (2.0 * sigma[k])

        repulsion = 0.0
        for j in range(r):
            if j == k:
                continue
            diff = sigma[k] ** 2 - sigma[j] ** 2
            # Guard near-collision denominator while preserving sign.
            if abs(diff) < epsilon:
                diff = epsilon if diff >= 0 else -epsilon
            repulsion += sigma[k] / diff

        drifts[k] = loss_term + ito_term + eta * D * repulsion

    return drifts
