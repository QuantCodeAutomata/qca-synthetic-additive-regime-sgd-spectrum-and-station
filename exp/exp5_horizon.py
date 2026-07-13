"""Experiment 5: Horizon Crossover from Additive to Multiplicative Spectral Universality.

Tests the paper's claim that short-horizon portfolio dynamics belong to an additive
spectral universality class while long-horizon dynamics belong to a multiplicative class,
with crossover indexed by q(T) = -s(T) / (3*sigma(T)).
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.theory import crossover_index_q
from src.utils import compute_skewness, set_seed

matplotlib = plt.matplotlib


def simulate_return_panel(
    n_assets: int = 50,
    n_periods: int = 1000,
    sigma_base: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate a daily return panel with factor structure.

    Returns are generated as: r_t = B*f_t + eps_t where B is a factor loading
    matrix, f_t is a K-factor process, and eps_t is idiosyncratic noise.

    Parameters
    ----------
    n_assets : int
        Number of assets (columns).
    n_periods : int
        Number of time periods (rows).
    sigma_base : float
        Base volatility scale.
    seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Return panel of shape (n_periods, n_assets).
    """
    rng = np.random.default_rng(seed)
    n_factors = max(3, n_assets // 10)
    B = rng.standard_normal((n_assets, n_factors)) * sigma_base
    f = rng.standard_normal((n_periods, n_factors)) * sigma_base
    eps = rng.standard_normal((n_periods, n_assets)) * sigma_base * 0.5
    R = f @ B.T + eps
    cols = [f"A{i:03d}" for i in range(n_assets)]
    return pd.DataFrame(R, columns=cols)


def aggregate_returns(
    returns_df: pd.DataFrame,
    horizon: int,
    overlapping: bool = False,
) -> pd.DataFrame:
    """Aggregate daily returns to a given horizon using non-overlapping windows.

    For arithmetic returns, horizon aggregation is: R_T = sum over window.
    For non-overlapping windows this preserves cross-sectional independence.

    Parameters
    ----------
    returns_df : pd.DataFrame
        Daily return panel (n_days, n_assets).
    horizon : int
        Aggregation horizon in periods.
    overlapping : bool
        If True, use rolling sum (overlapping windows).

    Returns
    -------
    pd.DataFrame
        Aggregated returns of shape (n_days - horizon + 1, n_assets) if overlapping,
        or (n_days // horizon, n_assets) if non-overlapping.
    """
    if overlapping:
        return returns_df.rolling(horizon).sum().dropna()
    else:
        n = len(returns_df) // horizon
        indices = np.arange(n) * horizon
        agg = np.array([
            returns_df.iloc[i:i + horizon].values.sum(axis=0)
            for i in indices
        ])
        return pd.DataFrame(agg, columns=returns_df.columns)


def compute_horizon_stats(
    returns_df: pd.DataFrame,
    horizons: list = None,
) -> pd.DataFrame:
    """Compute crossover statistics s(T), sigma(T), q(T) at each horizon.

    Uses cross-sectional pooled skewness and volatility across assets.

    Parameters
    ----------
    returns_df : pd.DataFrame
        Daily return panel.
    horizons : list
        List of horizon lengths (in periods).

    Returns
    -------
    pd.DataFrame
        Table with columns ['horizon', 'skewness', 'volatility', 'q_T'].
    """
    if horizons is None:
        horizons = [1, 5, 21, 63, 252]

    rows = []
    for h in horizons:
        agg = aggregate_returns(returns_df, h, overlapping=False)
        if len(agg) < 10:
            continue
        # Pool all asset returns at this horizon
        pooled = agg.values.flatten()
        # Cross-sectional mean volatility (std of each asset, then average)
        asset_stds = agg.std(axis=0).values
        sigma_T = float(np.mean(asset_stds))
        # Pooled skewness
        s_T = float(scipy.stats.skew(pooled, bias=False))
        # Guard against near-zero sigma
        if sigma_T < 1e-12:
            q_T = np.nan
        else:
            q_T = crossover_index_q(s_T, sigma_T)
        rows.append({"horizon": h, "skewness": s_T, "volatility": sigma_T, "q_T": q_T})

    return pd.DataFrame(rows)


def compute_spectrum(returns_df: pd.DataFrame) -> np.ndarray:
    """Compute singular values of a centered return matrix.

    Parameters
    ----------
    returns_df : pd.DataFrame
        Return panel (n_obs, n_assets).

    Returns
    -------
    np.ndarray
        Singular values in descending order.
    """
    X = returns_df.values.copy()
    X -= X.mean(axis=0)
    _, sigma, _ = np.linalg.svd(X, full_matrices=False)
    return sigma


def marchenko_pastur_support(q: float, sigma2: float = 1.0) -> tuple:
    """Compute the Marchenko-Pastur spectral support edges.

    Parameters
    ----------
    q : float
        Aspect ratio n_assets / n_obs (must be <= 1 or handle > 1 case).
    sigma2 : float
        Variance of the underlying distribution.

    Returns
    -------
    tuple
        (lambda_minus, lambda_plus) - bulk support edges.
    """
    lambda_plus = sigma2 * (1.0 + np.sqrt(q)) ** 2
    lambda_minus = sigma2 * (1.0 - np.sqrt(q)) ** 2
    return lambda_minus, lambda_plus


def compare_to_marchenko_pastur(
    sigma_vals: np.ndarray,
    n_assets: int,
    n_obs: int,
) -> dict:
    """Compare empirical spectrum to Marchenko-Pastur distribution.

    Parameters
    ----------
    sigma_vals : np.ndarray
        Singular values (will be squared to get eigenvalues).
    n_assets : int
        Number of assets (columns).
    n_obs : int
        Number of observations (rows).

    Returns
    -------
    dict
        MP support edges, fraction within bulk, and count of spikes above bulk.
    """
    # Convert singular values to eigenvalues of (1/n_obs)*X^T X
    eig_vals = sigma_vals ** 2 / n_obs
    q = n_assets / n_obs
    sigma2_emp = float(np.mean(eig_vals))
    lam_minus, lam_plus = marchenko_pastur_support(q, sigma2=sigma2_emp)
    within_bulk = float(np.mean((eig_vals >= lam_minus) & (eig_vals <= lam_plus)))
    n_spikes = int(np.sum(eig_vals > lam_plus))
    return {
        "q_ratio": q,
        "lambda_minus": lam_minus,
        "lambda_plus": lam_plus,
        "fraction_in_bulk": within_bulk,
        "n_spikes": n_spikes,
    }


def fit_multiplicative_benchmark(sigma_vals: np.ndarray) -> dict:
    """Fit a log-normal distribution to singular values as multiplicative benchmark.

    Parameters
    ----------
    sigma_vals : np.ndarray
        Singular values.

    Returns
    -------
    dict
        Log-normal fit parameters and KS statistic.
    """
    log_sigma = np.log(sigma_vals + 1e-12)
    mu_ln = float(np.mean(log_sigma))
    std_ln = float(np.std(log_sigma, ddof=1))
    # KS test against log-normal with fitted params
    ks_stat, ks_p = scipy.stats.kstest(
        sigma_vals,
        "lognorm",
        args=(std_ln, 0, np.exp(mu_ln)),
    )
    return {
        "lognorm_mu": mu_ln,
        "lognorm_std": std_ln,
        "ks_stat_lognorm": ks_stat,
        "ks_p_lognorm": ks_p,
    }


def run_experiment(
    n_assets: int = 30,
    n_periods: int = 2000,
    seed: int = 42,
) -> dict:
    """Main experiment runner for Exp5.

    Parameters
    ----------
    n_assets : int
        Number of assets.
    n_periods : int
        Number of daily periods.
    seed : int
        Random seed.

    Returns
    -------
    dict
        Horizon stats, spectrum comparisons, crossover T_c, skewness consistency check.
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)

    # Simulate return panel
    returns_df = simulate_return_panel(n_assets=n_assets, n_periods=n_periods, seed=seed)

    # Compute crossover statistics across horizons
    horizons = [1, 5, 21, 63, 252]
    horizon_stats = compute_horizon_stats(returns_df, horizons=horizons)

    # Find crossover T_c where q(T) ~ 0.5
    q_vals = horizon_stats["q_T"].values
    h_vals = horizon_stats["horizon"].values
    T_c = None
    for i in range(len(q_vals) - 1):
        if not np.isnan(q_vals[i]) and not np.isnan(q_vals[i + 1]):
            if (q_vals[i] - 0.5) * (q_vals[i + 1] - 0.5) <= 0:
                # Linear interpolation
                frac = (0.5 - q_vals[i]) / (q_vals[i + 1] - q_vals[i] + 1e-12)
                T_c = float(h_vals[i] + frac * (h_vals[i + 1] - h_vals[i]))
                break

    # Spectral analysis at each horizon
    spectral_results = {}
    for h in horizons:
        agg = aggregate_returns(returns_df, h, overlapping=False)
        if len(agg) < max(n_assets // 2, 5):
            spectral_results[h] = None
            continue
        sigma_vals = compute_spectrum(agg)
        mp_result = compare_to_marchenko_pastur(sigma_vals, n_assets=agg.shape[1], n_obs=len(agg))
        mult_result = fit_multiplicative_benchmark(sigma_vals)
        spectral_results[h] = {
            "sigma_vals": sigma_vals,
            "n_obs": len(agg),
            **mp_result,
            **mult_result,
        }

    # Test skewness consistency: s(T) should equal -3*q(T)*sigma(T)
    skew_implied = []
    skew_observed = []
    for _, row in horizon_stats.iterrows():
        if not np.isnan(row["q_T"]):
            implied = -3.0 * row["q_T"] * row["volatility"]
            skew_implied.append(implied)
            skew_observed.append(row["skewness"])

    skew_consistency = {
        "max_abs_error": float(np.max(np.abs(np.array(skew_implied) - np.array(skew_observed)))),
        "mean_abs_error": float(np.mean(np.abs(np.array(skew_implied) - np.array(skew_observed)))),
    } if skew_implied else {}

    return {
        "horizon_stats": horizon_stats,
        "spectral_results": spectral_results,
        "crossover_T_c": T_c,
        "skew_consistency": skew_consistency,
        "params": {
            "n_assets": n_assets,
            "n_periods": n_periods,
            "seed": seed,
        },
    }


def plot_results(results: dict, save_dir: Path) -> None:
    """Create and save all plots for Exp5.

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

    horizon_stats = results["horizon_stats"]

    # Plot 1: q(T) vs horizon
    fig, ax = plt.subplots(figsize=(8, 5))
    valid = horizon_stats.dropna(subset=["q_T"])
    ax.plot(valid["horizon"], valid["q_T"], "o-", color="steelblue", linewidth=2)
    ax.axhline(0.5, linestyle="--", color="red", alpha=0.7, label="q=0.5 crossover")
    ax.axhline(1.0, linestyle=":", color="green", alpha=0.5, label="q=1 (additive)")
    ax.axhline(0.0, linestyle=":", color="purple", alpha=0.5, label="q=0 (multiplicative)")
    ax.set_xlabel("Horizon (periods)", fontsize=12)
    ax.set_ylabel("q(T)", fontsize=12)
    ax.set_title("Crossover Index q(T) vs Horizon", fontsize=14)
    ax.legend()
    if results["crossover_T_c"] is not None:
        ax.axvline(results["crossover_T_c"], linestyle="--", color="orange",
                   alpha=0.8, label=f"T_c={results['crossover_T_c']:.1f}")
        ax.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "exp5_q_vs_horizon.png", dpi=150)
    plt.close()

    # Plot 2: Fraction in MP bulk vs horizon
    horizons_with_data = [h for h, v in results["spectral_results"].items() if v is not None]
    fracs = [results["spectral_results"][h]["fraction_in_bulk"] for h in horizons_with_data]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(range(len(horizons_with_data)), fracs, color="steelblue", alpha=0.7)
    ax.set_xticks(range(len(horizons_with_data)))
    ax.set_xticklabels([f"h={h}" for h in horizons_with_data])
    ax.set_ylabel("Fraction in MP Bulk", fontsize=12)
    ax.set_title("Marchenko-Pastur Bulk Fraction by Horizon", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_dir / "exp5_mp_bulk_fraction.png", dpi=150)
    plt.close()

    # Plot 3: Skewness vs horizon
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(horizon_stats["horizon"], horizon_stats["skewness"], "s-", color="darkorange")
    ax.axhline(0, linestyle="--", color="gray", alpha=0.5)
    ax.set_xlabel("Horizon (periods)", fontsize=12)
    ax.set_ylabel("Skewness", fontsize=12)
    ax.set_title("Cross-sectional Skewness vs Horizon", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_dir / "exp5_skewness_vs_horizon.png", dpi=150)
    plt.close()

    # Plot 4: Log-normal fit KS statistic vs horizon (multiplicative benchmark quality)
    ks_vals = [
        results["spectral_results"][h]["ks_stat_lognorm"]
        for h in horizons_with_data
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(horizons_with_data, ks_vals, "^-", color="green", linewidth=2)
    ax.set_xlabel("Horizon (periods)", fontsize=12)
    ax.set_ylabel("KS Statistic (log-normal fit)", fontsize=12)
    ax.set_title("Multiplicative Benchmark Fit Quality vs Horizon", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_dir / "exp5_lognorm_fit_vs_horizon.png", dpi=150)
    plt.close()

    print(f"Exp5 plots saved to {save_dir}")


def main() -> None:
    """Run Experiment 5 and save results."""
    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Running Experiment 5: Horizon Crossover Universality Classes...")
    results = run_experiment(n_assets=30, n_periods=2000, seed=42)

    print("\n--- Horizon Statistics ---")
    print(results["horizon_stats"].to_string(index=False))

    if results["crossover_T_c"] is not None:
        print(f"\nCrossover T_c ≈ {results['crossover_T_c']:.1f} periods")
    else:
        print("\nNo crossover at q=0.5 found within the tested horizons.")

    print("\n--- Skewness Consistency ---")
    print(results["skew_consistency"])

    plot_results(results, results_dir)

    # Save horizon stats CSV
    results["horizon_stats"].to_csv(results_dir / "exp5_horizon_stats.csv", index=False)
    print(f"\nResults saved to {results_dir}")

    return results


if __name__ == "__main__":
    main()
