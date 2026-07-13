"""Tests for the theory module (src/theory.py)."""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.theory import (
    theoretical_sv_density,
    fit_sv_density,
    ks_test_sv_density,
    pareto_exponent_formula,
    effective_diffusion,
    hill_estimator,
    pareto_exponent_single_factor,
    pareto_exponent_large_N,
    isotropic_density_rescaling,
    first_order_weight_distortion,
    crossover_index_q,
    norwegian_tax_delta,
)


# ---------------------------------------------------------------------------
# theoretical_sv_density tests
# ---------------------------------------------------------------------------

def test_theoretical_sv_density_nonnegative():
    """Density should be non-negative everywhere."""
    sigma_grid = np.linspace(0.01, 5.0, 200)
    density = theoretical_sv_density(sigma_grid, m=10, n=8, beta1=1.0, eta=0.01, D=0.5)
    assert np.all(density >= 0.0), "Density has negative values."


def test_theoretical_sv_density_normalizes():
    """Density should integrate to approximately 1 over a fine grid."""
    sigma_grid = np.linspace(0.001, 20.0, 5000)
    density = theoretical_sv_density(sigma_grid, m=10, n=8, beta1=1.0, eta=0.01, D=0.5)
    integral = float(np.trapz(density, sigma_grid))
    assert abs(integral - 1.0) < 0.02, (
        f"Density integrates to {integral:.4f}, expected ~1.0"
    )


def test_theoretical_sv_density_shape_exponent():
    """Increasing (m-n) should shift density toward larger sigma values."""
    sigma_grid = np.linspace(0.01, 5.0, 500)
    d1 = theoretical_sv_density(sigma_grid, m=8, n=8, beta1=1.0, eta=0.01, D=0.5)
    d2 = theoretical_sv_density(sigma_grid, m=10, n=8, beta1=1.0, eta=0.01, D=0.5)
    # Peak of d2 should be at larger sigma
    peak1 = sigma_grid[np.argmax(d1)]
    peak2 = sigma_grid[np.argmax(d2)]
    assert peak2 >= peak1, (
        f"Larger (m-n) should shift density right; got peak1={peak1:.2f}, peak2={peak2:.2f}"
    )


def test_theoretical_sv_density_beta1_effect():
    """Larger beta1 should compress density toward smaller sigma."""
    sigma_grid = np.linspace(0.01, 5.0, 500)
    d_small = theoretical_sv_density(sigma_grid, m=10, n=8, beta1=0.5, eta=0.01, D=0.5)
    d_large = theoretical_sv_density(sigma_grid, m=10, n=8, beta1=4.0, eta=0.01, D=0.5)
    peak_small = sigma_grid[np.argmax(d_small)]
    peak_large = sigma_grid[np.argmax(d_large)]
    assert peak_large <= peak_small, (
        f"Larger beta1 should compress density; got peak_small={peak_small:.2f}, "
        f"peak_large={peak_large:.2f}"
    )


# ---------------------------------------------------------------------------
# fit_sv_density tests
# ---------------------------------------------------------------------------

def test_fit_sv_density_returns_dict():
    """fit_sv_density should return a dict with required keys."""
    rng = np.random.default_rng(0)
    sigma_samples = rng.gamma(2, 1, size=100)
    result = fit_sv_density(sigma_samples, m=10, n=8)
    for key in ["shape_exponent", "scale_param", "beta1_over_etaD"]:
        assert key in result, f"Missing key: {key}"


def test_fit_sv_density_scale_positive():
    """Fitted scale parameter should be positive."""
    rng = np.random.default_rng(1)
    sigma_samples = np.abs(rng.normal(1.0, 0.5, size=50)) + 0.1
    result = fit_sv_density(sigma_samples, m=8, n=6)
    assert result["scale_param"] > 0.0, "Scale parameter should be positive."


# ---------------------------------------------------------------------------
# crossover_index_q tests
# ---------------------------------------------------------------------------

def test_crossover_index_q_formula():
    """q(T) = -s(T) / (3*sigma(T)) with known values."""
    s = -0.3
    sigma = 0.1
    q = crossover_index_q(s, sigma)
    expected = -s / (3.0 * sigma)
    assert q == pytest.approx(expected, rel=1e-10)


def test_crossover_index_q_positive_for_negative_skew():
    """Negative skewness (typical for returns) should give positive q."""
    q = crossover_index_q(skewness_T=-0.15, sigma_T=0.02)
    assert q > 0.0


def test_crossover_index_q_zero_for_zero_skew():
    """Zero skewness should give q=0."""
    q = crossover_index_q(skewness_T=0.0, sigma_T=0.05)
    assert q == pytest.approx(0.0, abs=1e-14)


# ---------------------------------------------------------------------------
# norwegian_tax_delta tests
# ---------------------------------------------------------------------------

def test_norwegian_tax_delta_housing_smallest():
    """Housing has the LARGEST delta (most tax relief) under delta=tau_w*(1-alpha).

    With assessment fractions housing=0.25, shares=0.80, deposits=1.00 the
    tax-relief formula delta_i = tau_w*(1-alpha_i) gives:
        delta_housing  = 0.75*tau_w  (maximum relief – most tax-favoured)
        delta_shares   = 0.20*tau_w
        delta_deposits = 0.00        (fully assessed – no relief)
    """
    tau_w = 0.01
    alpha = np.array([0.25, 0.80, 1.00])
    delta = norwegian_tax_delta(tau_w, alpha)
    assert delta[0] > delta[1] > delta[2], (
        f"Expected housing > shares > deposits (tax-relief ordering), got {delta}"
    )


def test_norwegian_tax_delta_values():
    """Test specific Norwegian values: delta_i = tau_w*(1-alpha_i)."""
    tau_w = 0.01
    alpha = np.array([0.25, 0.80, 1.00])
    delta = norwegian_tax_delta(tau_w, alpha)
    expected = tau_w * (1.0 - alpha)
    np.testing.assert_allclose(delta, expected, rtol=1e-12)


def test_norwegian_tax_delta_zero_for_full_assessment():
    """Asset with alpha=1 should have delta=0."""
    tau_w = 0.05
    alpha = np.array([0.5, 1.0])
    delta = norwegian_tax_delta(tau_w, alpha)
    assert delta[1] == pytest.approx(0.0, abs=1e-14)


# ---------------------------------------------------------------------------
# first_order_weight_distortion tests
# ---------------------------------------------------------------------------

def test_first_order_distortion_zero_for_uniform_delta():
    """If all delta_i are equal (uniform perturbation), Delta_w* should be 0."""
    delta = np.array([0.1, 0.1, 0.1])
    delta_bar = float(np.mean(delta))
    V_cov = np.eye(3)
    gamma = 1.0
    delta_w = first_order_weight_distortion(delta, delta_bar, V_cov, gamma)
    np.testing.assert_allclose(delta_w, np.zeros(3), atol=1e-12)


def test_first_order_distortion_direction():
    """Larger delta_i (higher tax) on asset i should reduce its weight."""
    delta = np.array([0.01, 0.05, 0.08])  # increasing effective tax
    delta_bar = float(np.mean(delta))
    V_cov = np.eye(3)
    gamma = 1.0
    delta_w = first_order_weight_distortion(delta, delta_bar, V_cov, gamma)
    # Asset 0 (lowest delta) should gain weight; asset 2 (highest delta) should lose
    assert delta_w[0] > 0.0, "Asset 0 (lowest delta) should gain weight."
    assert delta_w[2] < 0.0, "Asset 2 (highest delta) should lose weight."


def test_first_order_distortion_shape():
    """Output should have shape (N,) matching delta."""
    delta = np.array([0.01, 0.02, 0.03, 0.04])
    delta_bar = float(np.mean(delta))
    V_cov = np.eye(4) * 0.5
    gamma = 2.0
    result = first_order_weight_distortion(delta, delta_bar, V_cov, gamma)
    assert result.shape == (4,)


# ---------------------------------------------------------------------------
# pareto_exponent_formula tests
# ---------------------------------------------------------------------------

def test_pareto_exponent_formula():
    """alpha = 1 + mu / D_eff."""
    mu_radial = 0.5
    D_eff = 0.1
    alpha = pareto_exponent_formula(mu_radial, D_eff)
    assert alpha == pytest.approx(1.0 + mu_radial / D_eff, rel=1e-10)


def test_pareto_exponent_large_N():
    """alpha = 1 + beta1 / (2*eta*D)."""
    beta1, eta, D = 1.0, 0.01, 0.5
    alpha = pareto_exponent_large_N(beta1, eta, D)
    expected = 1.0 + beta1 / (2.0 * eta * D)
    assert alpha == pytest.approx(expected, rel=1e-10)


def test_pareto_exponent_single_factor():
    """Single-factor limit: mu = 1 + (m-1)*beta1/(2*eta*D), alpha = mu/2."""
    m, beta1, eta, D = 10, 1.0, 0.01, 0.5
    alpha = pareto_exponent_single_factor(m, beta1, eta, D)
    mu = 1.0 + (m - 1) * beta1 / (2.0 * eta * D)
    expected_alpha = mu / 2.0
    assert alpha == pytest.approx(expected_alpha, rel=1e-10)


# ---------------------------------------------------------------------------
# effective_diffusion tests
# ---------------------------------------------------------------------------

def test_effective_diffusion_brownian():
    """For BM with known D, estimator should be close to D."""
    rng = np.random.default_rng(42)
    D_true = 0.3
    dt = 0.01
    n = 10000
    x = np.cumsum(rng.normal(0, np.sqrt(2.0 * D_true * dt), size=n))
    D_est = effective_diffusion(x, dt)
    assert abs(D_est - D_true) < 0.1 * D_true + 0.02, (
        f"D_est={D_est:.4f}, D_true={D_true:.4f}"
    )


# ---------------------------------------------------------------------------
# isotropic_density_rescaling tests
# ---------------------------------------------------------------------------

def test_isotropic_rescaling_exact():
    """After isotropic scaling by k, sigmas should scale by sqrt(k)."""
    sigma_pre = np.array([3.0, 2.0, 1.0])
    k = 2.0
    sigma_post = np.sqrt(k) * sigma_pre
    sigma_rescaled = isotropic_density_rescaling(sigma_post, k)
    np.testing.assert_allclose(sigma_rescaled, sigma_pre, rtol=1e-10)


def test_isotropic_rescaling_k1():
    """With k=1.0, rescaling should leave sigmas unchanged."""
    sigma = np.array([4.0, 2.5, 1.2])
    sigma_rescaled = isotropic_density_rescaling(sigma, k=1.0)
    np.testing.assert_allclose(sigma_rescaled, sigma, rtol=1e-10)


# ---------------------------------------------------------------------------
# hill_estimator tests
# ---------------------------------------------------------------------------

def test_hill_estimator_pareto():
    """Hill estimator on Pareto samples with known tail should recover exponent."""
    rng = np.random.default_rng(0)
    alpha_true = 3.0
    # Pareto samples: X = U^{-1/alpha}
    u = rng.uniform(0, 1, size=5000)
    x = (1.0 / u) ** (1.0 / alpha_true)
    # Hill estimator with k=500 top order statistics
    alpha_hat = hill_estimator(x, k=500)
    assert abs(alpha_hat - alpha_true) < 0.5, (
        f"Hill estimator alpha_hat={alpha_hat:.3f}, true={alpha_true}"
    )
