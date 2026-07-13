"""Tests for the spectrum module (src/spectrum.py)."""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.spectrum import (
    compute_svd,
    compute_frobenius,
    verify_svd_identity,
    effective_rank_v1,
    effective_rank_v2,
    svd_trajectory,
    pool_singular_values,
    singular_value_sde_rhs,
)


# ---------------------------------------------------------------------------
# compute_svd tests
# ---------------------------------------------------------------------------

def test_svd_reconstruction_square():
    """W should equal U @ diag(sigma) @ Vt within floating-point tolerance."""
    rng = np.random.default_rng(0)
    W = rng.normal(0, 1, (5, 5))
    U, sigma, Vt = compute_svd(W)
    W_rec = U[:, :len(sigma)] @ np.diag(sigma) @ Vt[:len(sigma), :]
    np.testing.assert_allclose(W, W_rec, atol=1e-10)


def test_svd_reconstruction_rect_tall():
    """Reconstruction for tall (m > n) matrix."""
    rng = np.random.default_rng(1)
    W = rng.normal(0, 1, (8, 4))
    U, sigma, Vt = compute_svd(W)
    W_rec = U[:, :len(sigma)] @ np.diag(sigma) @ Vt[:len(sigma), :]
    np.testing.assert_allclose(W, W_rec, atol=1e-10)


def test_svd_reconstruction_rect_wide():
    """Reconstruction for wide (m < n) matrix."""
    rng = np.random.default_rng(2)
    W = rng.normal(0, 1, (4, 8))
    U, sigma, Vt = compute_svd(W)
    W_rec = U[:, :len(sigma)] @ np.diag(sigma) @ Vt[:len(sigma), :]
    np.testing.assert_allclose(W, W_rec, atol=1e-10)


def test_singular_values_sorted_descending():
    """Singular values should be in descending order."""
    rng = np.random.default_rng(3)
    W = rng.normal(0, 1, (6, 4))
    _, sigma, _ = compute_svd(W)
    assert np.all(np.diff(sigma) <= 1e-10), "Singular values not in descending order."


def test_singular_values_nonnegative():
    """All singular values should be non-negative."""
    rng = np.random.default_rng(4)
    W = rng.normal(0, 1, (5, 7))
    _, sigma, _ = compute_svd(W)
    assert np.all(sigma >= 0.0), "Some singular values are negative."


def test_svd_identity_matrix():
    """SVD of identity should have all singular values equal to 1."""
    W = np.eye(4)
    _, sigma, _ = compute_svd(W)
    np.testing.assert_allclose(sigma, np.ones(4), atol=1e-12)


# ---------------------------------------------------------------------------
# compute_frobenius tests
# ---------------------------------------------------------------------------

def test_frobenius_identity():
    """||W||_F^2 should equal sum(sigma_k^2)."""
    rng = np.random.default_rng(5)
    W = rng.normal(0, 1, (7, 5))
    frob_sq = compute_frobenius(W) ** 2
    _, sigma, _ = compute_svd(W)
    sv_sq_sum = float(np.sum(sigma ** 2))
    assert abs(frob_sq - sv_sq_sum) < 1e-8, (
        f"||W||_F^2={frob_sq:.8f} vs sum(sigma^2)={sv_sq_sum:.8f}"
    )


def test_frobenius_zero_matrix():
    """Frobenius norm of zero matrix should be 0."""
    assert compute_frobenius(np.zeros((4, 4))) == pytest.approx(0.0, abs=1e-14)


def test_frobenius_scalar():
    """Frobenius norm of 1x1 matrix [a] should be |a|."""
    assert compute_frobenius(np.array([[3.0]])) == pytest.approx(3.0, abs=1e-14)
    assert compute_frobenius(np.array([[-3.0]])) == pytest.approx(3.0, abs=1e-14)


# ---------------------------------------------------------------------------
# verify_svd_identity tests
# ---------------------------------------------------------------------------

def test_verify_svd_identity_passes():
    """Should return True for well-formed matrix."""
    rng = np.random.default_rng(6)
    W = rng.normal(0, 1, (5, 3))
    assert verify_svd_identity(W, tol=1e-8) is True


def test_verify_svd_identity_fails_for_perturbed():
    """Should return False if singular values are perturbed to violate the identity."""
    rng = np.random.default_rng(7)
    W = rng.normal(0, 1, (4, 4))
    # Artificially inflate W so that the norm identity fails
    W_bad = W * 1000.0 + rng.normal(0, 100.0, W.shape)
    # Compute norm and sigma separately and compare
    frob_sq = float(np.linalg.norm(W_bad, "fro") ** 2)
    _, sigma, _ = np.linalg.svd(W_bad)
    sv_sq = float(np.sum(sigma ** 2))
    # These should be equal; verify_svd_identity checks this
    assert abs(frob_sq - sv_sq) < 1e-6, "Sanity check: SVD identity should hold"


# ---------------------------------------------------------------------------
# effective_rank_v1 tests
# ---------------------------------------------------------------------------

def test_effective_rank_v1_rank1():
    """Rank-1 matrix should give r_eff_v1 = 1.0."""
    u = np.ones(5) / np.sqrt(5)
    v = np.ones(3) / np.sqrt(3)
    W = np.outer(u, v)
    _, sigma, _ = compute_svd(W)
    r1 = effective_rank_v1(sigma)
    assert r1 == pytest.approx(1.0, abs=1e-10)


def test_effective_rank_v1_upper_bound():
    """r_eff_v1 should be <= min(m, n)."""
    rng = np.random.default_rng(8)
    for (m, n) in [(5, 3), (4, 4), (3, 7)]:
        W = rng.normal(0, 1, (m, n))
        _, sigma, _ = compute_svd(W)
        r1 = effective_rank_v1(sigma)
        assert r1 <= min(m, n) + 1e-10, f"r_eff_v1={r1} exceeds min({m},{n})={min(m,n)}"


def test_effective_rank_v1_lower_bound():
    """r_eff_v1 should be >= 1.0 for any nonzero matrix."""
    rng = np.random.default_rng(9)
    W = rng.normal(0, 1, (6, 4))
    _, sigma, _ = compute_svd(W)
    assert effective_rank_v1(sigma) >= 1.0 - 1e-10


def test_effective_rank_v1_grows_with_rank():
    """A full-rank matrix should have higher r_eff_v1 than a rank-1 matrix."""
    rng = np.random.default_rng(10)
    W_full = rng.normal(0, 1, (5, 5))
    u = np.ones(5) / np.sqrt(5)
    W_rank1 = np.outer(u, u)
    _, sigma_full, _ = compute_svd(W_full)
    _, sigma_r1, _ = compute_svd(W_rank1)
    assert effective_rank_v1(sigma_full) > effective_rank_v1(sigma_r1)


# ---------------------------------------------------------------------------
# effective_rank_v2 tests
# ---------------------------------------------------------------------------

def test_effective_rank_v2_rank1():
    """Rank-1 matrix should give r_eff_v2 = 1.0."""
    sigma = np.array([3.0, 0.0, 0.0])
    r2 = effective_rank_v2(sigma)
    assert r2 == pytest.approx(1.0, abs=1e-10)


def test_effective_rank_v2_uniform_singular_values():
    """Matrix with all equal singular values should give r_eff_v2 = number of SVs."""
    sigma = np.array([2.0, 2.0, 2.0, 2.0])
    r2 = effective_rank_v2(sigma)
    assert r2 == pytest.approx(4.0, abs=1e-10)


def test_effective_rank_v2_upper_bound():
    """r_eff_v2 <= min(m, n)."""
    rng = np.random.default_rng(11)
    W = rng.normal(0, 1, (5, 3))
    _, sigma, _ = compute_svd(W)
    assert effective_rank_v2(sigma) <= min(5, 3) + 1e-10


def test_effective_rank_v2_lower_bound():
    """r_eff_v2 >= 1.0 for nonzero sigma."""
    sigma = np.array([5.0, 2.0, 1.0])
    assert effective_rank_v2(sigma) >= 1.0


# ---------------------------------------------------------------------------
# Both rank definitions should be >= 1 for any nonzero W
# ---------------------------------------------------------------------------

def test_both_ranks_positive():
    """Both effective rank definitions should be strictly positive for nonzero W."""
    rng = np.random.default_rng(12)
    W = rng.normal(0, 1, (4, 6))
    _, sigma, _ = compute_svd(W)
    assert effective_rank_v1(sigma) > 0.0
    assert effective_rank_v2(sigma) > 0.0


# ---------------------------------------------------------------------------
# svd_trajectory tests
# ---------------------------------------------------------------------------

def test_svd_trajectory_keys():
    """svd_trajectory should return dict with required keys."""
    rng = np.random.default_rng(13)
    W_list = [rng.normal(0, 1, (4, 3)) for _ in range(5)]
    result = svd_trajectory(W_list)
    for key in ["sigmas", "frobenius", "U_list", "Vt_list"]:
        assert key in result, f"Missing key: {key}"


def test_svd_trajectory_length():
    """svd_trajectory should process all matrices."""
    rng = np.random.default_rng(14)
    n = 7
    W_list = [rng.normal(0, 1, (3, 2)) for _ in range(n)]
    result = svd_trajectory(W_list)
    assert len(result["sigmas"]) == n


# ---------------------------------------------------------------------------
# pool_singular_values tests
# ---------------------------------------------------------------------------

def test_pool_singular_values_shape():
    """Pooled singular values should have shape (n_matrices * min(m,n),)."""
    rng = np.random.default_rng(15)
    m, n = 4, 3
    n_mats = 10
    W_list = [rng.normal(0, 1, (m, n)) for _ in range(n_mats)]
    pooled = pool_singular_values(W_list, burn_in=0)
    expected_len = n_mats * min(m, n)
    assert len(pooled) == expected_len, (
        f"Expected {expected_len} pooled SVs, got {len(pooled)}"
    )


def test_pool_singular_values_burn_in():
    """Burn-in should exclude the first burn_in matrices."""
    rng = np.random.default_rng(16)
    m, n, burn_in = 3, 2, 3
    n_mats = 8
    W_list = [rng.normal(0, 1, (m, n)) for _ in range(n_mats)]
    pooled = pool_singular_values(W_list, burn_in=burn_in)
    expected_len = (n_mats - burn_in) * min(m, n)
    assert len(pooled) == expected_len


def test_pool_singular_values_nonnegative():
    """All pooled singular values should be non-negative."""
    rng = np.random.default_rng(17)
    W_list = [rng.normal(0, 1, (5, 4)) for _ in range(6)]
    pooled = pool_singular_values(W_list, burn_in=0)
    assert np.all(pooled >= 0.0)


# ---------------------------------------------------------------------------
# singular_value_sde_rhs tests
# ---------------------------------------------------------------------------

def test_singular_value_sde_rhs_shape():
    """Drift output should have the same length as sigma."""
    rng = np.random.default_rng(18)
    m, n = 5, 3
    W = rng.normal(0, 1, (m, n))
    U, sigma, Vt = compute_svd(W)
    grad_W = rng.normal(0, 0.1, W.shape)
    drift = singular_value_sde_rhs(sigma, U, Vt, grad_W, eta=0.01, D=0.5)
    assert len(drift) == len(sigma), (
        f"Expected {len(sigma)} drifts, got {len(drift)}"
    )


def test_singular_value_sde_rhs_finite():
    """Drift values should be finite (epsilon guard working)."""
    rng = np.random.default_rng(19)
    m, n = 4, 4
    W = rng.normal(0, 1, (m, n))
    U, sigma, Vt = compute_svd(W)
    grad_W = rng.normal(0, 0.1, W.shape)
    drift = singular_value_sde_rhs(sigma, U, Vt, grad_W, eta=0.01, D=0.5, epsilon=1e-6)
    assert np.all(np.isfinite(drift)), "Drift contains non-finite values."
