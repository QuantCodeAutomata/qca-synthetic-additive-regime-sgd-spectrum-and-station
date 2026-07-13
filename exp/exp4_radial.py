"""Experiment 4: Radial Projection and Pareto Mapping.

Projects the weight-matrix trajectory onto its Frobenius norm (the radial
coordinate x_t = ||W_t||_F), estimates the effective 1-D radial diffusion and
drift, tests the single-factor and large-N theoretical limits, and characterises
the heavy tail of the stationary radial distribution via the Hill estimator.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.simulation import noisy_sgd_matrix
from src.spectrum import compute_svd
from src.utils import set_seed


# ---------------------------------------------------------------------------
# Internal helper: generate noisy-SGD matrix trajectories
# ---------------------------------------------------------------------------

def _run_sgd_seeds(
    m: int,
    n: int,
    eta: float,
    D: float,
    beta1: float,
    n_steps: int,
    n_seeds: int,
    seed: int,
    save_every: int = 10,
) -> list:
    """Generate *n_seeds* independent noisy-SGD matrix trajectories.

    Uses the OU-like quadratic loss gradient grad L(W) = beta1 * W so that the
    additive-regime stationarity conditions are satisfied by construction.

    Returns
    -------
    list of list of np.ndarray
        Outer list has length *n_seeds*; each inner list contains the saved
        weight-matrix snapshots for that seed.
    """
    rng = np.random.default_rng(seed)

    def grad_fn(W: np.ndarray) -> np.ndarray:  # Eq. 2 restoring force
        return beta1 * W

    all_trajs = []
    for s_idx in range(n_seeds):
        W0 = rng.standard_normal((m, n)) * 0.1
        traj = noisy_sgd_matrix(
            W0=W0,
            grad_func=grad_fn,
            eta=eta,
            D=D,
            n_steps=n_steps,
            save_every=save_every,
            seed=int(rng.integers(0, 2**31)),
        )
        all_trajs.append(traj)
    return all_trajs


# ---------------------------------------------------------------------------
# Radial trajectory utilities
# ---------------------------------------------------------------------------

def compute_radial_trajectory(W_list):
    """Compute the Frobenius-norm trajectory x_t = ||W_t||_F.

    Parameters
    ----------
    W_list : list of np.ndarray, each shape (m, n)

    Returns
    -------
    np.ndarray, shape (T,)
        Frobenius norms, one per matrix.
    """
    return np.array([np.linalg.norm(W, "fro") for W in W_list])


def verify_frobenius_identity(W_list, tol=1e-8):
    """Check ||W||_F^2 == sum(sigma_k^2) for every matrix in *W_list*.

    Parameters
    ----------
    W_list : list of np.ndarray
    tol : float
        Absolute tolerance for the identity check.

    Returns
    -------
    bool
        True iff the identity holds (within *tol*) for all matrices.
    """
    for W in W_list:
        frob_sq = float(np.linalg.norm(W, "fro") ** 2)
        _, s, _ = compute_svd(W)
        sv_sq_sum = float(np.sum(s ** 2))
        if abs(frob_sq - sv_sq_sum) > tol * (frob_sq + 1e-12):
            return False
    return True


# ---------------------------------------------------------------------------
# Radial SDE parameter estimation
# ---------------------------------------------------------------------------

def estimate_radial_diffusion(x_traj, dt=1.0):
    """Estimate the effective radial diffusion coefficient.

    Uses the quadratic-variation estimator:

        D_eff = mean[(x_{t+1} - x_t)^2] / (2 * dt)

    Parameters
    ----------
    x_traj : np.ndarray, shape (T,)
        Radial (Frobenius-norm) trajectory.
    dt : float
        Time step between observations.

    Returns
    -------
    float
        Empirical effective radial diffusion coefficient.
    """
    increments = np.diff(x_traj)
    return float(np.mean(increments ** 2) / (2.0 * dt))


def estimate_radial_drift(x_traj, dt=1.0):
    """Estimate the mean conditional radial drift from trajectory increments.

    Fits a linear model E[dx | x] = a + b * x to the observed increments and
    returns the estimated drift evaluated at the time-average of x.

    Parameters
    ----------
    x_traj : np.ndarray, shape (T,)
    dt : float

    Returns
    -------
    float
        Estimated conditional drift at the mean radial value.
    """
    increments = np.diff(x_traj)            # (T-1,)
    x_curr = x_traj[:-1]                    # (T-1,)

    # Linear regression: dx/dt ~ a + b*x
    A = np.column_stack([np.ones(len(x_curr)), x_curr])
    coeffs, _, _, _ = np.linalg.lstsq(A, increments / dt, rcond=None)
    a_hat, b_hat = coeffs

    x_mean = float(np.mean(x_traj))
    drift_at_mean = float(a_hat + b_hat * x_mean)
    return drift_at_mean


# ---------------------------------------------------------------------------
# Hill tail estimator
# ---------------------------------------------------------------------------

def hill_tail_estimate(x_traj, threshold_fractions=None):
    """Estimate the Pareto tail exponent of x_traj using the Hill estimator.

    For each threshold fraction f, the threshold u = quantile(x_traj, f).
    Exceedances {x_i : x_i > u} give the Hill estimate:

        alpha_hat = k / sum_{i=1}^{k} log(x_i / u)

    where k is the number of exceedances and x_i are sorted descending.

    Parameters
    ----------
    x_traj : np.ndarray
        Radial (or singular-value) trajectory values.
    threshold_fractions : list of float, optional
        Quantile levels at which to set the threshold u.
        Defaults to [0.7, 0.8, 0.9].

    Returns
    -------
    dict
        Keyed by threshold fraction; each value contains ``alpha``, ``k``
        (number of exceedances), and ``threshold``.
    """
    if threshold_fractions is None:
        threshold_fractions = [0.7, 0.8, 0.9]

    results = {}
    x = np.asarray(x_traj, dtype=float)

    for frac in threshold_fractions:
        u = float(np.quantile(x, frac))
        exceedances = np.sort(x[x > u])[::-1]   # descending
        k = len(exceedances)

        if k < 2:
            results[frac] = {"alpha": np.nan, "k": k, "threshold": u}
            continue

        log_ratios = np.log(exceedances / u)
        # Guard against log(1) == 0 at the boundary
        log_ratios = log_ratios[log_ratios > 0]
        k_valid = len(log_ratios)
        if k_valid < 1:
            results[frac] = {"alpha": np.nan, "k": k, "threshold": u}
            continue

        alpha_hat = float(k_valid / np.sum(log_ratios))
        results[frac] = {"alpha": alpha_hat, "k": k_valid, "threshold": u}

    return results


# ---------------------------------------------------------------------------
# Theoretical limit tests
# ---------------------------------------------------------------------------

def test_single_factor_limit(
    m=10, n=1, eta=0.01, D=0.5, beta1=1.0,
    n_steps=3000, burn_in=500, n_seeds=3, seed=42,
):
    """Test the single-factor (n=1) radial SDE limit.

    With n=1 the weight matrix W is an m-vector; its only singular value
    sigma_1 = ||W||_2 = ||W||_F is the radial coordinate.  The radial SDE
    is exact rather than an approximation, providing a clean testbed.

    Parameters
    ----------
    m : int
        Number of rows.  n is fixed to 1.
    n : int
        Must be 1 for the single-factor test.
    eta, D, beta1 : float
        SGD / OU parameters.
    n_steps : int
        Total SGD steps per seed.
    burn_in : int
        Burn-in steps discarded.
    n_seeds : int
        Number of independent seeds.
    seed : int
        Master seed.

    Returns
    -------
    dict
        Radial trajectories, estimated diffusion / drift, Frobenius identity
        check, and Hill tail estimates.
    """
    set_seed(seed)
    save_every = 5
    burn_in_saved = burn_in // save_every  # convert step count → snapshot count

    all_trajectories = _run_sgd_seeds(
        m=m, n=n, eta=eta, D=D, beta1=beta1,
        n_steps=n_steps, n_seeds=n_seeds, seed=seed, save_every=save_every,
    )

    seed_results = []
    all_x_stationary = []

    for seed_idx, W_traj in enumerate(all_trajectories):
        W_post_burnin = W_traj[burn_in_saved:]

        # Frobenius-identity check
        frob_ok = verify_frobenius_identity(W_post_burnin[::10])

        # Radial trajectory
        x_traj = compute_radial_trajectory(W_post_burnin)
        all_x_stationary.append(x_traj)

        D_eff = estimate_radial_diffusion(x_traj, dt=1.0)
        drift = estimate_radial_drift(x_traj, dt=1.0)

        seed_results.append({
            "seed": seed_idx,
            "D_eff": D_eff,
            "drift": drift,
            "x_mean": float(np.mean(x_traj)),
            "x_std": float(np.std(x_traj)),
            "frob_identity_ok": frob_ok,
        })

    all_x = np.concatenate(all_x_stationary)
    hill = hill_tail_estimate(all_x)

    return {
        "params": dict(m=m, n=n, eta=eta, D=D, beta1=beta1,
                       n_steps=n_steps, burn_in=burn_in, n_seeds=n_seeds),
        "seed_results": seed_results,
        "radial_trajectories": all_x_stationary,
        "D_eff_mean": float(np.mean([r["D_eff"] for r in seed_results])),
        "D_eff_std": float(np.std([r["D_eff"] for r in seed_results])),
        "drift_mean": float(np.mean([r["drift"] for r in seed_results])),
        "hill_estimates": hill,
    }


def test_large_N_limit(
    m_values=None,
    n_ratio=0.8,
    eta=0.01,
    D=0.5,
    beta1=1.0,
    n_steps=3000,
    burn_in=500,
    seed=42,
):
    """Test the large-N radial-diffusion scaling law.

    Runs the noisy-SGD experiment for increasing matrix sizes m (with
    n = round(m * n_ratio)) and estimates D_eff for each size.  The
    theoretical prediction is that D_eff scales with the number of
    independent parameters m*n.

    Parameters
    ----------
    m_values : list of int, optional
        Sequence of row dimensions.  Defaults to [10, 20, 50].
    n_ratio : float
        Column-to-row ratio: n = round(m * n_ratio).
    eta, D, beta1 : float
        SGD / OU parameters.
    n_steps, burn_in : int
    seed : int

    Returns
    -------
    dict
        Per-size results and a summary DataFrame with D_eff vs m*n.
    """
    if m_values is None:
        m_values = [10, 20, 50]

    set_seed(seed)
    save_every = 5
    burn_in_saved = burn_in // save_every
    records = []

    def _grad_fn_factory(b1):
        return lambda W: b1 * W

    for m in m_values:
        n = max(1, round(m * n_ratio))
        rng_m = np.random.default_rng(seed + m)
        W0 = rng_m.standard_normal((m, n)) * 0.1
        W_traj = noisy_sgd_matrix(
            W0=W0,
            grad_func=_grad_fn_factory(beta1),
            eta=eta,
            D=D,
            n_steps=n_steps,
            save_every=save_every,
            seed=seed,
        )
        W_post = W_traj[burn_in_saved:]
        x_traj = compute_radial_trajectory(W_post)

        D_eff = estimate_radial_diffusion(x_traj, dt=1.0)
        drift = estimate_radial_drift(x_traj, dt=1.0)
        hill = hill_tail_estimate(x_traj)
        alpha_090 = hill[0.9]["alpha"] if 0.9 in hill else np.nan

        records.append({
            "m": m,
            "n": n,
            "mn": m * n,
            "D_eff": D_eff,
            "drift": drift,
            "x_mean": float(np.mean(x_traj)),
            "x_std": float(np.std(x_traj)),
            "hill_alpha_q90": alpha_090,
        })

    df = pd.DataFrame(records)
    return {
        "params": dict(m_values=m_values, n_ratio=n_ratio, eta=eta, D=D,
                       beta1=beta1, n_steps=n_steps, burn_in=burn_in),
        "summary_df": df,
    }


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_experiment(seed=42):
    """Run the full Experiment 4: radial projection and Pareto mapping.

    Combines the single-factor limit test, large-N scaling test, and full
    matrix radial trajectory characterisation for default hyperparameters.

    Parameters
    ----------
    seed : int

    Returns
    -------
    dict
        All sub-experiment results under keys 'single_factor', 'large_N',
        and 'main'.
    """
    set_seed(seed)

    # ---- Main experiment: default m=10, n=8 radial characterisation ------
    m, n = 10, 8
    eta, D, beta1 = 0.01, 0.5, 1.0
    n_steps, burn_in, n_seeds = 3000, 500, 3
    save_every = 5
    burn_in_saved = burn_in // save_every

    all_trajectories = _run_sgd_seeds(
        m=m, n=n, eta=eta, D=D, beta1=beta1,
        n_steps=n_steps, n_seeds=n_seeds, seed=seed, save_every=save_every,
    )

    main_seed_results = []
    all_x_stationary = []

    for seed_idx, W_traj in enumerate(all_trajectories):
        W_post = W_traj[burn_in_saved:]

        frob_ok = verify_frobenius_identity(W_post[::10])
        x_traj = compute_radial_trajectory(W_post)
        all_x_stationary.append(x_traj)

        D_eff = estimate_radial_diffusion(x_traj, dt=1.0)
        drift = estimate_radial_drift(x_traj, dt=1.0)

        main_seed_results.append({
            "seed": seed_idx,
            "x_traj": x_traj,
            "D_eff": D_eff,
            "drift": drift,
            "x_mean": float(np.mean(x_traj)),
            "x_std": float(np.std(x_traj)),
            "frob_identity_ok": frob_ok,
        })

    all_x = np.concatenate(all_x_stationary)
    main_hill = hill_tail_estimate(all_x)
    main_D_eff_mean = float(np.mean([r["D_eff"] for r in main_seed_results]))
    main_drift_mean = float(np.mean([r["drift"] for r in main_seed_results]))

    main_result = {
        "params": dict(m=m, n=n, eta=eta, D=D, beta1=beta1,
                       n_steps=n_steps, burn_in=burn_in, n_seeds=n_seeds),
        "seed_results": main_seed_results,
        "all_x_stationary": all_x,
        "D_eff_mean": main_D_eff_mean,
        "D_eff_std": float(np.std([r["D_eff"] for r in main_seed_results])),
        "drift_mean": main_drift_mean,
        "hill_estimates": main_hill,
    }

    # ---- Single-factor limit test ----------------------------------------
    print("  Running single-factor limit test (n=1)…")
    sf_result = test_single_factor_limit(
        m=m, n=1, eta=eta, D=D, beta1=beta1,
        n_steps=n_steps, burn_in=burn_in, n_seeds=n_seeds, seed=seed,
    )

    # ---- Large-N scaling test -------------------------------------------
    print("  Running large-N scaling test…")
    ln_result = test_large_N_limit(
        m_values=[10, 20, 50],
        n_ratio=0.8,
        eta=eta, D=D, beta1=beta1,
        n_steps=n_steps, burn_in=burn_in, seed=seed,
    )

    return {
        "main": main_result,
        "single_factor": sf_result,
        "large_N": ln_result,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(results, save_dir):
    """Create and save all plots for Experiment 4.

    Produces:
    - exp4_radial_trajectory.png   : x_t = ||W_t||_F over time for each seed
    - exp4_radial_histogram.png    : stationary distribution of x_t with Hill fit
    - exp4_diffusion_vs_mn.png     : D_eff vs m*n (large-N scaling)
    - exp4_hill_vs_threshold.png   : Hill tail exponent vs threshold fraction
    - exp4_single_factor.png       : radial trajectory for n=1 case

    Parameters
    ----------
    results : dict
        Output of :func:`run_experiment`.
    save_dir : str or Path
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    main = results["main"]
    sf = results["single_factor"]
    ln = results["large_N"]["summary_df"]
    params = main["params"]
    m, n = params["m"], params["n"]

    palette = sns.color_palette("tab10")

    # ---- 1. Radial trajectories ------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, sr in enumerate(main["seed_results"]):
        x = sr["x_traj"]
        steps = np.arange(len(x)) + params["burn_in"]
        ax.plot(steps, x, alpha=0.75, lw=1.0, color=palette[i], label=f"seed {i}")
    ax.set_xlabel("SGD Step")
    ax.set_ylabel("||W_t||_F")
    ax.set_title(f"Radial Trajectory  (m={m}, n={n})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_dir / "exp4_radial_trajectory.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 2. Stationary radial distribution with Hill-exponent annotation --
    all_x = main["all_x_stationary"]
    hill_est = main["hill_estimates"]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(all_x, bins=60, density=True, alpha=0.7, color="steelblue", label="Empirical")
    for frac, est in hill_est.items():
        alpha = est["alpha"]
        u = est["threshold"]
        if not np.isnan(alpha) and alpha > 0:
            x_grid = np.linspace(u, all_x.max(), 200)
            # Pareto density: f(x) = alpha * u^alpha / x^(alpha+1)
            density = alpha * (u ** alpha) / (x_grid ** (alpha + 1))
            ax.plot(x_grid, density, lw=1.5,
                    label=f"Hill α={alpha:.2f} (q={frac})")
    ax.set_xlabel("x = ||W||_F")
    ax.set_ylabel("Density")
    ax.set_title("Stationary Radial Distribution")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_dir / "exp4_radial_histogram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 3. D_eff vs m*n (large-N scaling) --------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ln["mn"], ln["D_eff"], "o-", color="C2")
    # Fit a linear trend through origin
    if len(ln) >= 2:
        slope = float(np.polyfit(ln["mn"], ln["D_eff"], 1)[0])
        mn_grid = np.linspace(ln["mn"].min(), ln["mn"].max(), 100)
        ax.plot(mn_grid, slope * mn_grid + 0, "--", color="gray",
                label=f"linear fit (slope={slope:.4f})")
    ax.set_xlabel("m × n")
    ax.set_ylabel("D_eff")
    ax.set_title("Radial Diffusion vs Matrix Size")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_dir / "exp4_diffusion_vs_mn.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 4. Hill exponent vs threshold fraction ---------------------------
    fracs = sorted(hill_est.keys())
    alphas = [hill_est[f]["alpha"] for f in fracs]
    ks = [hill_est[f]["k"] for f in fracs]

    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax2 = ax1.twinx()
    ax1.plot(fracs, alphas, "o-", color="C0", label="Hill α")
    ax2.bar(fracs, ks, width=0.02, alpha=0.3, color="C1", label="# exceedances")
    ax1.set_xlabel("Threshold quantile fraction")
    ax1.set_ylabel("Hill tail exponent α", color="C0")
    ax2.set_ylabel("Number of exceedances k", color="C1")
    ax1.set_title("Hill Estimator vs Threshold")
    fig.tight_layout()
    fig.savefig(save_dir / "exp4_hill_vs_threshold.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 5. Single-factor (n=1) radial trajectory -------------------------
    sf_params = sf["params"]
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, x_traj in enumerate(sf["radial_trajectories"]):
        steps = np.arange(len(x_traj)) + sf_params["burn_in"]
        ax.plot(steps, x_traj, alpha=0.75, lw=1.0, color=palette[i],
                label=f"seed {i}")
    ax.set_xlabel("SGD Step")
    ax.set_ylabel("||W_t||_F = σ_1")
    ax.set_title(
        f"Single-Factor Radial Trajectory  (m={sf_params['m']}, n={sf_params['n']})\n"
        f"D_eff={sf['D_eff_mean']:.4f} ± {sf['D_eff_std']:.4f}"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_dir / "exp4_single_factor.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    print("=== Experiment 4: Radial Projection and Pareto Mapping ===\n")

    results = run_experiment()

    main_res = results["main"]
    sf_res = results["single_factor"]
    ln_df = results["large_N"]["summary_df"]

    print("Main experiment:")
    print(f"  D_eff (mean ± std) = {main_res['D_eff_mean']:.4f} ± {main_res['D_eff_std']:.4f}")
    print(f"  Drift at mean x    = {main_res['drift_mean']:.6f}")
    print(f"  Frobenius identity = {all(r['frob_identity_ok'] for r in main_res['seed_results'])}")
    print("\nHill tail estimates:")
    for frac, est in main_res["hill_estimates"].items():
        print(f"  q={frac:.2f}: α={est['alpha']:.3f}  (k={est['k']})")

    print("\nSingle-factor limit (n=1):")
    print(f"  D_eff = {sf_res['D_eff_mean']:.4f} ± {sf_res['D_eff_std']:.4f}")

    print("\nLarge-N scaling:")
    print(ln_df[["m", "n", "mn", "D_eff", "hill_alpha_q90"]].to_string(index=False))

    save_dir = Path(__file__).parent.parent / "results" / "exp4"
    plot_results(results, save_dir)

    ln_df.to_csv(save_dir / "exp4_large_N.csv", index=False)
    print(f"\nResults saved to {save_dir}")


if __name__ == "__main__":
    main()
