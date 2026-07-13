"""Experiment 6: Norwegian Tax Application - Spectral Neutrality and Anisotropic Distortion.

Tests the paper's isotropic neutrality counterfactual and the actual anisotropic distortion
induced by differential assessment fractions for housing, shares, and deposits
(alpha_housing=0.25, alpha_shares=0.80, alpha_deposits=1.00).
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.linalg
import scipy.stats
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.spectrum import compute_svd, effective_rank_v1, effective_rank_v2
from src.theory import first_order_weight_distortion, norwegian_tax_delta
from src.utils import row_normalize, principal_angles, wasserstein_1d, set_seed

# Asset class names for the Norwegian example
ASSETS = ["housing", "shares", "deposits"]
# Observed Norwegian assessment fractions (paper values)
ALPHA_NORWEGIAN = {
    "housing": 0.25,
    "shares": 0.80,
    "deposits": 1.00,
}


def build_synthetic_holdings_matrix(
    n_households: int = 200,
    n_years: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Build a synthetic holdings matrix W with rows=households, cols=3 asset classes.

    Uses log-normal-like positive values to mimic wealth distributions.

    Parameters
    ----------
    n_households : int
        Number of households (rows).
    n_years : int
        Number of years (stacks matrices for each year).
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray
        Holdings matrix of shape (n_households, 3) averaged over years,
        plus a 3D array (n_years, n_households, 3).
    """
    rng = np.random.default_rng(seed)
    # Log-normal wealth with different means per asset class
    log_means = np.array([12.5, 11.5, 11.0])  # housing > shares > deposits (log scale)
    log_stds = np.array([1.2, 1.5, 0.8])

    # Generate for each year
    W_years = []
    for yr in range(n_years):
        log_w = rng.normal(log_means, log_stds, size=(n_households, 3))
        W_yr = np.exp(log_w)
        # Some households have zero in certain asset classes
        zero_mask = rng.random((n_households, 3)) < 0.2
        W_yr[zero_mask] = 0.0
        W_years.append(W_yr)

    W_all = np.stack(W_years, axis=0)  # shape (n_years, n_households, 3)
    W_mean = W_all.mean(axis=0)  # shape (n_households, 3)
    return W_mean, W_all


def compute_tax_deltas(
    tau_w: float,
    alpha_housing: float = 0.25,
    alpha_shares: float = 0.80,
    alpha_deposits: float = 1.00,
) -> np.ndarray:
    """Compute asset-specific effective tax perturbation delta_i = tau_w*(1-alpha_i).

    Parameters
    ----------
    tau_w : float
        Wealth tax rate.
    alpha_housing : float
        Assessment fraction for housing.
    alpha_shares : float
        Assessment fraction for shares.
    alpha_deposits : float
        Assessment fraction for deposits.

    Returns
    -------
    np.ndarray
        Delta vector of shape (3,) for [housing, shares, deposits].
    """
    alpha_vec = np.array([alpha_housing, alpha_shares, alpha_deposits])
    return norwegian_tax_delta(tau_w, alpha_vec)


def apply_tax_perturbation(
    W_pre: np.ndarray,
    delta: np.ndarray,
    h: float = 1.0,
) -> np.ndarray:
    """Apply an exponential column-wise tax perturbation to the holdings matrix.

    W_post[:, i] = W_pre[:, i] * exp(-h * delta[i])

    This represents the long-horizon equilibrium shift in allocations after
    a permanent tax change with rate h*delta_i per unit time.

    Parameters
    ----------
    W_pre : np.ndarray
        Pre-perturbation holdings matrix (n_households, n_assets).
    delta : np.ndarray
        Per-asset perturbation vector (n_assets,).
    h : float
        Horizon / magnitude scaling.

    Returns
    -------
    np.ndarray
        Post-perturbation holdings matrix of the same shape.
    """
    scale = np.exp(-h * delta)  # shape (n_assets,)
    return W_pre * scale[np.newaxis, :]


def compute_spectral_metrics(W: np.ndarray) -> dict:
    """Compute SVD-based spectral metrics for a holdings matrix.

    Parameters
    ----------
    W : np.ndarray
        Holdings matrix (n_rows, n_assets).

    Returns
    -------
    dict
        Singular values, both effective rank definitions, Frobenius norm.
    """
    U, sigma, Vt = compute_svd(W)
    frob = float(np.linalg.norm(W, "fro"))
    r1 = float(effective_rank_v1(sigma))
    r2 = float(effective_rank_v2(sigma))
    return {
        "sigma": sigma,
        "U": U,
        "Vt": Vt,
        "frobenius": frob,
        "eff_rank_v1": r1,
        "eff_rank_v2": r2,
    }


def compute_perturbation_variance(alpha_vec: np.ndarray) -> dict:
    """Compute both variance metrics noted in the paper.

    The paper reports both Var(1 - alpha_i) and Var(alpha_i) with inconsistent
    stated values. We compute both and document them explicitly.

    Parameters
    ----------
    alpha_vec : np.ndarray
        Assessment fractions for each asset.

    Returns
    -------
    dict
        Both variance metrics and the paper's stated inconsistency note.
    """
    var_one_minus_alpha = float(np.var(1.0 - alpha_vec, ddof=0))
    var_alpha = float(np.var(alpha_vec, ddof=0))
    return {
        "Var(1-alpha_i)": var_one_minus_alpha,
        "Var(alpha_i)": var_alpha,
        "paper_inconsistency_note": (
            "Paper reports Var(1-alpha_i)≈0.10 and Var(alpha_i)≈0.07 separately; "
            f"computed Var(1-alpha_i)={var_one_minus_alpha:.4f}, "
            f"Var(alpha_i)={var_alpha:.4f}."
        ),
    }


def test_neutrality_counterfactual(
    W_pre: np.ndarray,
    k: float = 1.2,
) -> dict:
    """Test isotropic scaling invariance (neutrality counterfactual).

    Under W_post = sqrt(k)*W_pre, the theory predicts:
      - Sigma_post = sqrt(k)*Sigma_pre (exact)
      - Singular vectors unchanged
      - Both effective ranks unchanged
      - Row-normalized weights unchanged

    Parameters
    ----------
    W_pre : np.ndarray
        Baseline holdings matrix.
    k : float
        Isotropic scale factor.

    Returns
    -------
    dict
        Invariance test metrics.
    """
    W_post = np.sqrt(k) * W_pre
    pre_metrics = compute_spectral_metrics(W_pre)
    post_metrics = compute_spectral_metrics(W_post)

    sv_scaling_error = float(np.max(np.abs(
        post_metrics["sigma"] - np.sqrt(k) * pre_metrics["sigma"]
    )))
    rank_v1_change = abs(post_metrics["eff_rank_v1"] - pre_metrics["eff_rank_v1"])
    rank_v2_change = abs(post_metrics["eff_rank_v2"] - pre_metrics["eff_rank_v2"])

    # Row-normalized weight invariance
    w_pre_norm, valid_pre = row_normalize(W_pre)
    w_post_norm, valid_post = row_normalize(W_post)
    common_valid = valid_pre & valid_post
    if common_valid.sum() > 0:
        weight_change = float(np.max(np.abs(
            w_pre_norm[common_valid] - w_post_norm[common_valid]
        )))
    else:
        weight_change = np.nan

    # Principal angles between right singular vector spaces
    n_sv = min(3, len(pre_metrics["sigma"]))
    angles = principal_angles(
        pre_metrics["Vt"][:n_sv].T,
        post_metrics["Vt"][:n_sv].T,
    )
    max_angle = float(np.max(np.degrees(angles)))

    return {
        "k": k,
        "sv_scaling_error": sv_scaling_error,
        "eff_rank_v1_change": rank_v1_change,
        "eff_rank_v2_change": rank_v2_change,
        "max_weight_change": weight_change,
        "max_principal_angle_deg": max_angle,
        "pre_sigma": pre_metrics["sigma"],
        "post_sigma": post_metrics["sigma"],
        "n_valid_rows": int(common_valid.sum()),
    }


def test_anisotropic_tax(
    W_pre: np.ndarray,
    tau_w: float = 0.01,
    h: float = 1.0,
) -> dict:
    """Apply Norwegian assessment fractions and measure anisotropic distortion.

    Parameters
    ----------
    W_pre : np.ndarray
        Baseline holdings matrix (n_households, 3).
    tau_w : float
        Wealth tax rate.
    h : float
        Perturbation horizon.

    Returns
    -------
    dict
        Spectral and weight distortion metrics under Norwegian-style anisotropic tax.
    """
    delta = compute_tax_deltas(tau_w)
    W_post = apply_tax_perturbation(W_pre, delta, h=h)

    pre_metrics = compute_spectral_metrics(W_pre)
    post_metrics = compute_spectral_metrics(W_post)

    # Spectral distortion
    sv_abs_change = float(np.linalg.norm(post_metrics["sigma"] - pre_metrics["sigma"]))
    sv_rel_change = sv_abs_change / (float(np.linalg.norm(pre_metrics["sigma"])) + 1e-12)
    wasserstein_sv = wasserstein_1d(post_metrics["sigma"], pre_metrics["sigma"])

    # Principal angles for top singular vectors
    n_sv = min(3, len(pre_metrics["sigma"]))
    angles = principal_angles(
        pre_metrics["Vt"][:n_sv].T,
        post_metrics["Vt"][:n_sv].T,
    )
    max_angle = float(np.max(np.degrees(angles)))

    # Row-normalized weight changes
    w_pre_norm, valid_pre = row_normalize(W_pre)
    w_post_norm, valid_post = row_normalize(W_post)
    common_valid = valid_pre & valid_post
    if common_valid.sum() > 0:
        weight_changes = w_post_norm[common_valid] - w_pre_norm[common_valid]
        mean_weight_changes = float(np.mean(weight_changes))
        # Check: housing (col 0) should gain share if delta_housing < delta_deposits
        housing_gain = float(np.mean(weight_changes[:, 0]))
        shares_change = float(np.mean(weight_changes[:, 1]))
        deposits_change = float(np.mean(weight_changes[:, 2]))
    else:
        housing_gain = shares_change = deposits_change = mean_weight_changes = np.nan

    # First-order prediction using simple covariance from W columns
    col_cov = np.cov(W_pre.T) + np.eye(3) * 1e-6  # regularize
    gamma = 1.0
    delta_bar = float(np.mean(delta))
    delta_w_star = first_order_weight_distortion(delta, delta_bar, col_cov, gamma)

    return {
        "delta": delta,
        "tau_w": tau_w,
        "sv_abs_change": sv_abs_change,
        "sv_rel_change": sv_rel_change,
        "wasserstein_sv": wasserstein_sv,
        "max_principal_angle_deg": max_angle,
        "housing_weight_gain": housing_gain,
        "shares_weight_change": shares_change,
        "deposits_weight_change": deposits_change,
        "first_order_prediction_delta_w": delta_w_star,
        "pre_sigma": pre_metrics["sigma"],
        "post_sigma": post_metrics["sigma"],
        "pre_eff_rank_v1": pre_metrics["eff_rank_v1"],
        "post_eff_rank_v1": post_metrics["eff_rank_v1"],
        "pre_eff_rank_v2": pre_metrics["eff_rank_v2"],
        "post_eff_rank_v2": post_metrics["eff_rank_v2"],
    }


def run_experiment(seed: int = 42) -> dict:
    """Main experiment runner for Exp6.

    Parameters
    ----------
    seed : int
        Random seed.

    Returns
    -------
    dict
        All experiment results: neutrality counterfactual, anisotropic tax,
        perturbation variance, and pre/post spectral comparison.
    """
    set_seed(seed)
    W_mean, W_all = build_synthetic_holdings_matrix(n_households=200, n_years=5, seed=seed)

    # Perturbation variance diagnostics
    alpha_vec = np.array([ALPHA_NORWEGIAN["housing"],
                          ALPHA_NORWEGIAN["shares"],
                          ALPHA_NORWEGIAN["deposits"]])
    perturb_var = compute_perturbation_variance(alpha_vec)

    # Test 1: Isotropic neutrality counterfactual (all alpha = 0.5)
    neutrality_results = test_neutrality_counterfactual(W_mean, k=1.2)

    # Test 2: Actual Norwegian anisotropic tax (tau_w = 0.01)
    anisotropic_results = test_anisotropic_tax(W_mean, tau_w=0.01, h=1.0)

    # Test 3: Sensitivity to tau_w and h values
    sensitivity_rows = []
    for tau_w in [0.005, 0.01, 0.015, 0.02]:
        res = test_anisotropic_tax(W_mean, tau_w=tau_w, h=1.0)
        sensitivity_rows.append({
            "tau_w": tau_w,
            "delta_housing": float(res["delta"][0]),
            "delta_shares": float(res["delta"][1]),
            "delta_deposits": float(res["delta"][2]),
            "sv_rel_change": res["sv_rel_change"],
            "wasserstein_sv": res["wasserstein_sv"],
            "housing_weight_gain": res["housing_weight_gain"],
        })
    sensitivity_df = pd.DataFrame(sensitivity_rows)

    # Test 4: Confirm housing gains relative weight
    housing_favored = (anisotropic_results["housing_weight_gain"] > 0 and
                       anisotropic_results["housing_weight_gain"] >
                       anisotropic_results["deposits_weight_change"])

    return {
        "perturbation_variance": perturb_var,
        "neutrality_counterfactual": neutrality_results,
        "anisotropic_tax": anisotropic_results,
        "sensitivity_df": sensitivity_df,
        "housing_favored": housing_favored,
        "asset_names": ASSETS,
        "alpha_norwegian": ALPHA_NORWEGIAN,
        "params": {"seed": seed, "n_households": 200, "n_years": 5},
    }


def plot_results(results: dict, save_dir: Path) -> None:
    """Create and save all plots for Exp6.

    Parameters
    ----------
    results : dict
        Output from run_experiment.
    save_dir : Path
        Directory to save plots.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    sns.set_style("whitegrid")

    # Plot 1: Pre vs Post singular values under anisotropic tax
    aniso = results["anisotropic_tax"]
    fig, ax = plt.subplots(figsize=(8, 5))
    k_indices = np.arange(1, len(aniso["pre_sigma"]) + 1)
    ax.plot(k_indices, aniso["pre_sigma"], "o-", label="Pre-tax", color="steelblue")
    ax.plot(k_indices, aniso["post_sigma"], "s--", label="Post-tax (Norwegian)", color="darkorange")
    ax.set_xlabel("Singular value rank k", fontsize=12)
    ax.set_ylabel("Singular value σ_k", fontsize=12)
    ax.set_title("Singular Values: Pre vs Post Norwegian Tax", fontsize=14)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "exp6_sv_pre_post.png", dpi=150)
    plt.close()

    # Plot 2: Asset weight changes under anisotropic vs isotropic
    fig, ax = plt.subplots(figsize=(8, 5))
    assets = results["asset_names"]
    aniso_changes = [
        aniso["housing_weight_gain"],
        aniso["shares_weight_change"],
        aniso["deposits_weight_change"],
    ]
    colors = ["green" if c > 0 else "red" for c in aniso_changes]
    ax.bar(assets, aniso_changes, color=colors, alpha=0.7)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Mean Weight Change", fontsize=12)
    ax.set_title("Portfolio Weight Changes Under Norwegian Anisotropic Tax", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_dir / "exp6_weight_changes.png", dpi=150)
    plt.close()

    # Plot 3: Sensitivity - spectral distortion vs tau_w
    sens = results["sensitivity_df"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sens["tau_w"], sens["sv_rel_change"], "o-", color="steelblue", linewidth=2)
    ax.set_xlabel("Wealth Tax Rate tau_w", fontsize=12)
    ax.set_ylabel("Relative SV Change", fontsize=12)
    ax.set_title("Spectral Distortion vs Tax Rate", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_dir / "exp6_distortion_vs_tauw.png", dpi=150)
    plt.close()

    # Plot 4: Delta values for each asset class
    fig, ax = plt.subplots(figsize=(8, 5))
    delta_vals = aniso["delta"]
    ax.bar(assets, delta_vals, color=["green", "steelblue", "red"], alpha=0.7)
    ax.set_ylabel("delta_i = tau_w*(1-alpha_i)", fontsize=12)
    ax.set_title("Per-Asset Tax Perturbation Delta (Norwegian Fractions)", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_dir / "exp6_delta_per_asset.png", dpi=150)
    plt.close()

    print(f"Exp6 plots saved to {save_dir}")


def main() -> None:
    """Run Experiment 6 and save results."""
    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Running Experiment 6: Norwegian Tax Application...")
    results = run_experiment(seed=42)

    print("\n--- Perturbation Variance ---")
    for k, v in results["perturbation_variance"].items():
        print(f"  {k}: {v}")

    print("\n--- Neutrality Counterfactual (Isotropic k=1.2) ---")
    nc = results["neutrality_counterfactual"]
    print(f"  SV scaling error: {nc['sv_scaling_error']:.2e}")
    print(f"  Eff rank V1 change: {nc['eff_rank_v1_change']:.6f}")
    print(f"  Max weight change: {nc['max_weight_change']:.2e}")
    print(f"  Max principal angle: {nc['max_principal_angle_deg']:.4f} deg")

    print("\n--- Anisotropic Tax (Norwegian fractions) ---")
    at = results["anisotropic_tax"]
    print(f"  Delta: {dict(zip(ASSETS, at['delta'].round(5)))}")
    print(f"  SV relative change: {at['sv_rel_change']:.4f}")
    print(f"  Wasserstein distance (SVs): {at['wasserstein_sv']:.4f}")
    print(f"  Housing weight gain: {at['housing_weight_gain']:.6f}")
    print(f"  Shares weight change: {at['shares_weight_change']:.6f}")
    print(f"  Deposits weight change: {at['deposits_weight_change']:.6f}")
    print(f"  Housing favored: {results['housing_favored']}")

    print("\n--- Sensitivity Table ---")
    print(results["sensitivity_df"].to_string(index=False))

    plot_results(results, results_dir)

    results["sensitivity_df"].to_csv(results_dir / "exp6_sensitivity.csv", index=False)
    print(f"\nResults saved to {results_dir}")

    return results


if __name__ == "__main__":
    main()
