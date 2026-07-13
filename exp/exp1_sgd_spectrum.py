"""Experiment 1: Synthetic Additive-Regime SGD Spectrum and Stationary Singular-Value Law.

Simulates noisy SGD (OU-regime) trajectories on weight matrices, pools singular
values across seeds and time, fits the theoretical stationary SV density (Eq 7),
and validates via KS test, Q-Q plot, effective ranks, and SDE-drift comparison.
"""

import numpy as np
import scipy.stats
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.simulation import (
    noisy_sgd_matrix,
    compute_mle_loss,
    compute_mle_grad,
    generate_trajectories,
    ou_drift,
)
from src.spectrum import (
    compute_svd,
    verify_svd_identity,
    effective_rank_v1,
    effective_rank_v2,
    svd_trajectory,
    pool_singular_values,
    singular_value_sde_rhs,
)
from src.theory import theoretical_sv_density, fit_sv_density, ks_test_sv_density
from src.utils import set_seed, wasserstein_1d


def _make_ou_grad_func(beta1: float):
    """Return a gradient function implementing a quadratic restoring loss.

    The loss is L(W) = (beta1/2) * ||W||_F^2, so grad = beta1 * W.
    This gives a mean-reverting (OU) dynamic for the matrix entries.

    Parameters
    ----------
    beta1 : float
        Mean-reversion (restoring-force) strength.

    Returns
    -------
    Callable
        Gradient function mapping W to grad_L(W).
    """
    def _grad(W: np.ndarray) -> np.ndarray:
        return beta1 * W
    return _grad


def run_experiment(
    m=10,
    n=8,
    eta=0.01,
    D=0.5,
    beta1=1.0,
    n_steps=3000,
    burn_in=500,
    n_seeds=3,
    save_every=10,
):
    """Run Experiment 1: simulate noisy SGD, pool SVs, fit and test stationary density.

    Parameters
    ----------
    m, n : int
        Weight matrix dimensions (m x n).
    eta : float
        SGD learning rate.
    D : float
        Noise diffusion coefficient.
    beta1 : float
        OU mean-reversion strength (proxy restoring force).
    n_steps : int
        Total SGD steps per seed.
    burn_in : int
        Steps discarded before collecting statistics.
    n_seeds : int
        Number of independent random seeds.
    save_every : int
        Interval (in steps) at which W matrices are saved post-burn-in.

    Returns
    -------
    dict
        Results with keys: params, pooled_sigmas, ks_result, eff_rank_v1,
        eff_rank_v2, fit_params, sv_mean, sde_drift_empirical,
        sde_drift_theoretical, sde_drift_rmse, seed_data.
    """
    results = {
        "params": dict(
            m=m, n=n, eta=eta, D=D, beta1=beta1,
            n_steps=n_steps, burn_in=burn_in,
            n_seeds=n_seeds, save_every=save_every,
        ),
        "seed_data": [],
        "svd_trajectories": [],
    }

    grad_func = _make_ou_grad_func(beta1)
    sv_pools = []

    for seed_idx in range(n_seeds):
        rng = np.random.default_rng(seed_idx)
        W0 = rng.standard_normal((m, n)) * 0.1

        # Simulate noisy SGD; save every save_every steps from the start
        W_traj = noisy_sgd_matrix(
            W0=W0,
            grad_func=grad_func,
            eta=eta,
            D=D,
            n_steps=n_steps,
            save_every=save_every,
            seed=seed_idx,
        )

        # Post-burn-in index: n_burn_saved = burn_in // save_every
        n_burn_saved = burn_in // save_every
        W_saved = W_traj[n_burn_saved:]

        # Verify SVD identity on a subset
        svd_identity_ok = all(verify_svd_identity(W) for W in W_saved[:10])

        # Compute SVD trajectory dict
        sv_traj_dict = svd_trajectory(W_saved)

        # Pool singular values from this seed
        sv_pool = pool_singular_values(W_saved)
        sv_pools.append(sv_pool)

        results["seed_data"].append({
            "seed": seed_idx,
            "n_saved_post_burnin": len(W_saved),
            "W_final": W_saved[-1],
            "svd_identity_ok": svd_identity_ok,
        })
        results["svd_trajectories"].append(sv_traj_dict)

    all_svs = np.concatenate(sv_pools)
    results["pooled_sigmas"] = all_svs

    # Descriptive statistics
    sv_desc = scipy.stats.describe(all_svs)
    results["sv_mean"] = float(sv_desc.mean)
    results["sv_variance"] = float(sv_desc.variance)
    results["sv_skewness"] = float(sv_desc.skewness)
    results["sv_kurtosis"] = float(sv_desc.kurtosis)

    # Fit theoretical stationary SV density (Eq 7): fix shape from (m,n), estimate scale
    fit_params = fit_sv_density(all_svs, m=m, n=n)
    results["fit_params"] = fit_params

    # KS test vs theoretical density with estimated beta1_over_etaD
    implied_beta1_over_etaD = fit_params["beta1_over_etaD"]
    implied_beta1 = implied_beta1_over_etaD * eta * D
    ks_result = ks_test_sv_density(all_svs, m=m, n=n, beta1=implied_beta1, eta=eta, D=D)
    results["ks_result"] = ks_result

    # Effective ranks computed on the final representative W matrix
    W_rep = results["seed_data"][-1]["W_final"]
    _, s_rep, _ = compute_svd(W_rep)
    results["eff_rank_v1"] = float(effective_rank_v1(s_rep))
    results["eff_rank_v2"] = float(effective_rank_v2(s_rep))

    # SDE drift test: use svd trajectory of seed 0
    sv_traj_0 = results["svd_trajectories"][0]
    sigmas_0 = np.array(sv_traj_0["sigmas"])  # (T, r)
    r = sigmas_0.shape[1] if sigmas_0.ndim == 2 else min(m, n)

    if sigmas_0.ndim == 2 and sigmas_0.shape[0] > 1:
        empirical_drift = np.mean(np.diff(sigmas_0, axis=0), axis=0)
    else:
        empirical_drift = np.zeros(r)

    # Theoretical drift: use mean singular values and mean U, Vt
    s_mean = np.mean(sigmas_0, axis=0) if sigmas_0.ndim == 2 else sigmas_0
    U_mean = sv_traj_0["U_list"][len(sv_traj_0["U_list"]) // 2]
    Vt_mean = sv_traj_0["Vt_list"][len(sv_traj_0["Vt_list"]) // 2]
    grad_W_mean = grad_func(results["seed_data"][0]["W_final"])

    r_use = len(s_mean)
    theoretical_drift = singular_value_sde_rhs(
        sigma=s_mean,
        U=U_mean,
        Vt=Vt_mean,
        grad_W=grad_W_mean,
        eta=eta,
        D=D,
    )

    results["sde_drift_empirical"] = empirical_drift[:r_use].tolist()
    results["sde_drift_theoretical"] = (
        theoretical_drift.tolist() if hasattr(theoretical_drift, "tolist")
        else list(theoretical_drift)
    )
    results["sde_drift_rmse"] = float(
        np.sqrt(np.mean((empirical_drift[:r_use] - theoretical_drift) ** 2))
    )

    return results


def run_grid_experiment():
    """Run Experiment 1 over a grid of (m, n, eta, D) and return a summary DataFrame.

    Returns
    -------
    pd.DataFrame
        One row per parameter combination with KS statistics and effective ranks.
    """
    grid = [
        (10, 8, 0.01, 0.5),
        (10, 8, 0.05, 0.5),
        (10, 8, 0.01, 1.0),
        (15, 10, 0.01, 0.5),
    ]

    records = []
    for m, n, eta, D in grid:
        print(f"  Grid: m={m}, n={n}, eta={eta}, D={D}")
        res = run_experiment(
            m=m, n=n, eta=eta, D=D,
            n_steps=1500, burn_in=200, n_seeds=2, save_every=10,
        )
        ks = res["ks_result"]
        records.append({
            "m": m,
            "n": n,
            "eta": eta,
            "D": D,
            "ks_stat": ks.get("ks_stat", float("nan")),
            "ks_pvalue": ks.get("p_value", float("nan")),
            "eff_rank_v1": res["eff_rank_v1"],
            "eff_rank_v2": res["eff_rank_v2"],
            "sde_drift_rmse": res["sde_drift_rmse"],
        })

    return pd.DataFrame(records)


def plot_results(results, save_dir):
    """Create and save all plots for Experiment 1.

    Produces:
    - exp1_sv_density.png    : empirical SV histogram overlaid with theoretical density
    - exp1_qq.png            : Q-Q plot of empirical vs theoretical quantiles
    - exp1_sv_trajectory.png : singular value time series (seed 0)
    - exp1_sde_drift.png     : empirical vs theoretical SDE drift per rank

    Parameters
    ----------
    results : dict
        Output of :func:`run_experiment`.
    save_dir : str or Path
        Directory in which figures are saved (created if absent).
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    sns.set_style("whitegrid")

    params = results["params"]
    m, n, eta, D, beta1 = (
        params["m"], params["n"], params["eta"], params["D"], params["beta1"]
    )
    all_svs = results["pooled_sigmas"]
    fit_params = results["fit_params"]
    implied_beta1 = fit_params["beta1_over_etaD"] * eta * D

    # 1. Density comparison
    sigma_grid = np.linspace(max(all_svs.min() * 0.5, 1e-6), all_svs.max() * 1.3, 400)
    theory_vals = theoretical_sv_density(sigma_grid, m=m, n=n, beta1=implied_beta1, eta=eta, D=D)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(all_svs, bins=40, density=True, alpha=0.5, color="steelblue", label="Empirical")
    ax.plot(sigma_grid, theory_vals, color="firebrick", lw=2, label="Theoretical (Eq 7)")
    ax.set_xlabel("Singular Value σ")
    ax.set_ylabel("Density")
    ax.set_title(f"Stationary SV Density  (m={m}, n={n}, η={eta}, D={D})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_dir / "exp1_sv_density.png", dpi=150)
    plt.close(fig)

    # 2. Q-Q plot
    from scipy.special import gammaincinv
    a = (m - n + 1) / 2.0
    b = implied_beta1 / (4.0 * eta * D)
    half_shape = (a + 1) / 2.0
    n_q = len(all_svs)
    probs = (np.arange(1, n_q + 1) - 0.5) / n_q
    # Quantiles of the distribution: sigma^2 ~ Gamma(half_shape, 1/b)
    # so sigma ~ sqrt(Gamma(half_shape)/b)
    gamma_quantiles = gammaincinv(half_shape, probs) / b
    theoretical_q = np.sqrt(np.maximum(gamma_quantiles, 0))
    empirical_q = np.sort(all_svs)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(theoretical_q, empirical_q, s=10, alpha=0.5)
    qlo = min(theoretical_q.min(), empirical_q.min())
    qhi = max(theoretical_q.max(), empirical_q.max())
    ax.plot([qlo, qhi], [qlo, qhi], "r--", lw=1.5, label="y = x")
    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Empirical quantiles")
    ax.set_title(f"Q-Q Plot  (m={m}, n={n})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_dir / "exp1_qq.png", dpi=150)
    plt.close(fig)

    # 3. SV time series for seed 0
    sv_traj_0 = results["svd_trajectories"][0]
    sigmas_0 = np.array(sv_traj_0["sigmas"])  # (T, r)
    if sigmas_0.ndim == 2:
        rank = sigmas_0.shape[1]
        steps = np.arange(sigmas_0.shape[0])
        fig, ax = plt.subplots(figsize=(9, 4))
        for k in range(rank):
            ax.plot(steps, sigmas_0[:, k], alpha=0.75, lw=1.0, label=f"σ_{k+1}")
        ax.set_xlabel("Post-burn-in save index")
        ax.set_ylabel("Singular Value")
        ax.set_title(f"SV Trajectory  (seed 0, m={m}, n={n})")
        ax.legend(ncol=max(1, rank // 3), fontsize=7)
        fig.tight_layout()
        fig.savefig(save_dir / "exp1_sv_trajectory.png", dpi=150)
        plt.close(fig)

    # 4. SDE drift comparison
    emp_drift = np.array(results["sde_drift_empirical"])
    theo_drift = np.array(results["sde_drift_theoretical"])
    x = np.arange(1, len(emp_drift) + 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, emp_drift, width=0.35, label="Empirical", alpha=0.8)
    ax.bar(x + 0.2, theo_drift, width=0.35, label="Theoretical", alpha=0.8)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xlabel("Singular Value Index k")
    ax.set_ylabel("Mean Drift dσ_k/dt")
    ax.set_title(f"SV SDE Drift (RMSE={results['sde_drift_rmse']:.4f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_dir / "exp1_sde_drift.png", dpi=150)
    plt.close(fig)


def main():
    print("=== Experiment 1: SGD Spectrum and Stationary Singular-Value Law ===\n")

    results = run_experiment()

    ks = results["ks_result"]
    print(f"KS statistic      : {ks.get('ks_stat', 'N/A'):.4f}")
    print(f"KS p-value        : {ks.get('p_value', 'N/A'):.4f}")
    print(f"Effective rank v1 : {results['eff_rank_v1']:.4f}")
    print(f"Effective rank v2 : {results['eff_rank_v2']:.4f}")
    print(f"SDE drift RMSE    : {results['sde_drift_rmse']:.6f}")
    print(f"SVD identity OK   : {all(sd['svd_identity_ok'] for sd in results['seed_data'])}")

    save_dir = Path(__file__).parent.parent / "results" / "exp1"
    plot_results(results, save_dir)
    print(f"\nPlots saved to {save_dir}")

    print("\nRunning grid experiment …")
    grid_df = run_grid_experiment()
    print(grid_df.to_string(index=False))
    grid_df.to_csv(save_dir / "exp1_grid_results.csv", index=False)
    print(f"Grid results saved to {save_dir / 'exp1_grid_results.csv'}")


if __name__ == "__main__":
    main()
