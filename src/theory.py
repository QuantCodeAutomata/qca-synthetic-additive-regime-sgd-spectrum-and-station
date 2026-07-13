"""Theoretical density formulas, exponent estimators, and portfolio perturbation tools."""

import numpy as np
import scipy.special
import scipy.stats
import scipy.optimize


def theoretical_sv_density(
    sigma_grid: np.ndarray,
    m: int,
    n: int,
    beta1: float,
    eta: float,
    D: float,
) -> np.ndarray:
    """Compute the theoretical stationary singular-value density (Eq. 7).

    The unnormalised density is::

        p_raw(sigma) = sigma^((m - n + 1) / 2) * exp(-beta1 / (4*eta*D) * sigma^2)

    which is normalised so that the trapezoid integral over ``sigma_grid``
    equals 1.

    Parameters
    ----------
    sigma_grid:
        1-D array of sigma evaluation points (should be positive and dense).
    m:
        Number of rows of the weight matrix.
    n:
        Number of columns of the weight matrix.
    beta1:
        Regularisation / inverse-temperature coefficient.
    eta:
        Learning rate.
    D:
        Noise diffusion coefficient.

    Returns
    -------
    np.ndarray
        Normalised density values on ``sigma_grid``.
    """
    sigma_grid = np.asarray(sigma_grid, dtype=float)
    a = (m - n + 1) / 2.0
    b = beta1 / (4.0 * eta * D)

    p_raw = np.power(sigma_grid, a) * np.exp(-b * sigma_grid ** 2)
    Z = np.trapz(p_raw, sigma_grid)
    return p_raw / Z


def fit_sv_density(
    sigma_samples: np.ndarray,
    m: int,
    n: int,
) -> dict:
    """Fit the theoretical singular-value density (Eq. 7) to empirical samples.

    The shape exponent a = (m - n + 1) / 2 is fixed by the matrix dimensions.
    The scale parameter b = beta1 / (4*eta*D) is estimated by maximum likelihood::

        b_hat = N * (a + 1) / (2 * sum(sigma_i^2))

    Parameters
    ----------
    sigma_samples:
        1-D array of observed singular values.
    m:
        Number of rows of the weight matrix.
    n:
        Number of columns of the weight matrix.

    Returns
    -------
    dict with keys:
        - ``'shape_exponent'``: fixed exponent a = (m - n + 1) / 2.
        - ``'scale_param'``: MLE estimate of b = beta1 / (4*eta*D).
        - ``'beta1_over_etaD'``: implied beta1 / (eta*D) = 4 * scale_param.
    """
    sigma_samples = np.asarray(sigma_samples, dtype=float)
    N = len(sigma_samples)
    a = (m - n + 1) / 2.0

    # Analytical MLE: dl/db = N*(a+1)/(2*b) - sum(sigma^2) = 0
    b_hat = N * (a + 1) / (2.0 * np.sum(sigma_samples ** 2))

    return {
        "shape_exponent": a,
        "scale_param": b_hat,
        "beta1_over_etaD": 4.0 * b_hat,
    }


def ks_test_sv_density(
    sigma_samples: np.ndarray,
    m: int,
    n: int,
    beta1: float,
    eta: float,
    D: float,
) -> dict:
    """Kolmogorov-Smirnov test comparing empirical singular values to Eq. 7.

    The theoretical CDF is computed analytically via the regularised incomplete
    gamma function::

        CDF(sigma_0) = gammainc((a + 1) / 2, b * sigma_0^2)

    where a = (m - n + 1) / 2 and b = beta1 / (4*eta*D).

    Parameters
    ----------
    sigma_samples:
        1-D array of observed singular values.
    m:
        Row count of the weight matrix.
    n:
        Column count of the weight matrix.
    beta1:
        Regularisation coefficient.
    eta:
        Learning rate.
    D:
        Noise diffusion coefficient.

    Returns
    -------
    dict with keys:
        - ``'ks_stat'``: KS test statistic.
        - ``'p_value'``: corresponding p-value.
    """
    sigma_samples = np.asarray(sigma_samples, dtype=float)
    a = (m - n + 1) / 2.0
    b = beta1 / (4.0 * eta * D)
    half_shape = (a + 1) / 2.0

    def theoretical_cdf(s: np.ndarray) -> np.ndarray:
        return scipy.special.gammainc(half_shape, b * np.asarray(s) ** 2)

    ks_stat, p_value = scipy.stats.kstest(sigma_samples, theoretical_cdf)
    return {"ks_stat": float(ks_stat), "p_value": float(p_value)}


def pareto_exponent_formula(mu_radial: float, D_eff: float) -> float:
    """Compute the Pareto tail exponent from radial drift and effective diffusion (Eq. 21).

    alpha = 1 + mu_radial / D_eff

    Parameters
    ----------
    mu_radial:
        Radial drift coefficient.
    D_eff:
        Effective diffusion coefficient.

    Returns
    -------
    float
        Pareto exponent alpha.
    """
    return 1.0 + mu_radial / D_eff


def effective_diffusion(x_traj: np.ndarray, dt: float) -> float:
    """Estimate the effective diffusion coefficient from quadratic variation.

    D_eff = mean[(x_{t+1} - x_t)^2] / (2 * dt)

    Works for trajectories of any dimension; increments are computed element-wise
    and then averaged over both time and dimension.

    Parameters
    ----------
    x_traj:
        Trajectory array of shape (n_steps, dim) or (n_steps,).
    dt:
        Time step size.

    Returns
    -------
    float
        Empirical effective diffusion coefficient.
    """
    x_traj = np.asarray(x_traj, dtype=float)
    increments = np.diff(x_traj, axis=0)
    return float(np.mean(increments ** 2) / (2.0 * dt))


def hill_estimator(x: np.ndarray, k: int) -> float:
    """Hill tail-exponent estimator using the top-k order statistics.

    For a Pareto-tailed sample with P(X > t) ∝ t^{-alpha}, the Hill estimator
    is::

        alpha_hat = k / sum_{i=1}^{k} log(x_{(i)} / x_{(k+1)})

    where x_{(1)} >= x_{(2)} >= ... are descending order statistics.

    Parameters
    ----------
    x:
        1-D array of positive samples.
    k:
        Number of upper-order statistics to use (k < len(x)).

    Returns
    -------
    float
        Estimated Pareto exponent alpha.
    """
    x = np.asarray(x, dtype=float)
    x_sorted = np.sort(x)[::-1]  # descending
    threshold = x_sorted[k]       # (k+1)-th largest
    top_k = x_sorted[:k]
    hill_mean = float(np.mean(np.log(top_k / threshold)))
    return 1.0 / hill_mean


def pareto_exponent_single_factor(m: int, beta1: float, eta: float, D: float) -> float:
    """Pareto exponent in the single-factor (p=1) limit.

    mu = 1 + (m - 1) * beta1 / (2 * eta * D)
    alpha = mu / 2

    Parameters
    ----------
    m:
        Matrix row count (number of features).
    beta1:
        Regularisation / inverse-temperature coefficient.
    eta:
        Learning rate.
    D:
        Noise diffusion coefficient.

    Returns
    -------
    float
        Pareto exponent alpha.
    """
    mu = 1.0 + (m - 1) * beta1 / (2.0 * eta * D)
    return mu / 2.0


def pareto_exponent_large_N(beta1: float, eta: float, D: float) -> float:
    """Pareto exponent in the large-N (thermodynamic) limit.

    alpha = 1 + beta1 / (2 * eta * D)

    Parameters
    ----------
    beta1:
        Regularisation / inverse-temperature coefficient.
    eta:
        Learning rate.
    D:
        Noise diffusion coefficient.

    Returns
    -------
    float
        Pareto exponent alpha.
    """
    return 1.0 + beta1 / (2.0 * eta * D)


def isotropic_density_rescaling(sigma_post: np.ndarray, k: int) -> np.ndarray:
    """Rescale post-perturbation singular values by 1/sqrt(k) for density comparison.

    Under an isotropic perturbation of rank k, singular values of the perturbed
    matrix scale as sqrt(k) relative to the original, so dividing by sqrt(k)
    maps the post-perturbation distribution back to the pre-perturbation scale.

    Parameters
    ----------
    sigma_post:
        Array of post-perturbation singular values.
    k:
        Rank of the isotropic perturbation.

    Returns
    -------
    np.ndarray
        Rescaled singular values.
    """
    return np.asarray(sigma_post, dtype=float) / np.sqrt(k)


def first_order_weight_distortion(
    delta: np.ndarray,
    delta_bar: float,
    V_cov: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Compute the first-order optimal weight distortion Delta_w*.

    Delta_w* = -(1 / gamma) * V_cov^{-1} @ (delta - delta_bar * 1)

    where 1 is the vector of ones of the same length as ``delta``.

    Parameters
    ----------
    delta:
        N-vector of asset-level perturbations.
    delta_bar:
        Scalar mean perturbation level.
    V_cov:
        N x N covariance matrix of asset returns (must be invertible).
    gamma:
        Risk-aversion coefficient (positive scalar).

    Returns
    -------
    np.ndarray
        Weight distortion vector of shape (N,).
    """
    delta = np.asarray(delta, dtype=float)
    V_cov = np.asarray(V_cov, dtype=float)
    ones = np.ones_like(delta)
    return -(1.0 / gamma) * np.linalg.solve(V_cov, delta - delta_bar * ones)


def crossover_index_q(skewness_T: float, sigma_T: float) -> float:
    """Compute the crossover quality index q(T).

    q(T) = -skewness_T / (3 * sigma_T)

    Parameters
    ----------
    skewness_T:
        Sample skewness of the terminal wealth (or return) distribution.
    sigma_T:
        Standard deviation of the terminal wealth distribution.

    Returns
    -------
    float
        Crossover index value.
    """
    return -skewness_T / (3.0 * sigma_T)


def norwegian_tax_delta(tau_w: float, alpha_i: np.ndarray) -> np.ndarray:
    """Compute the Norwegian wealth-tax induced gradient-penalty delta for each asset.

    Formula (tax-relief convention, experiment description Eq. paper §6):

        delta_i = tau_w * (1 - alpha_i)

    Here alpha_i is the assessment fraction (share of asset value subject to
    wealth tax).  A *lower* alpha_i → more of the asset value is excluded from
    taxation → larger tax relief → higher delta_i.  Housing with
    alpha_housing = 0.25 therefore has the **largest** delta (most tax relief)
    and is the most tax-favoured relative to deposits where alpha_deposits = 1.00
    (fully assessed, delta_deposits = 0).

    Note on sign convention
    -----------------------
    The paper's gradient perturbation is:
        ∂L/∂W_ti  →  ∂L/∂W_ti + delta_i * W_ti
    with delta_i = tau_w*(1-alpha_i) representing the *subsidy/relief* magnitude.
    A fully assessed asset (alpha=1) receives no relief (delta=0).  Both
    formulations (alpha vs 1-alpha) are logged in the exp6 diagnostics for
    completeness.

    Parameters
    ----------
    tau_w:
        Wealth tax rate (scalar).
    alpha_i:
        Array of assessment fractions per asset, shape (N,).

    Returns
    -------
    np.ndarray
        Effective tax-relief delta values, shape (N,).
    """
    alpha_i = np.asarray(alpha_i, dtype=float)
    return tau_w * (1.0 - alpha_i)
