"""Experiment 2: Isotropic Perturbation Invariance.

Verifies that a uniform (isotropic) rescaling W_post = sqrt(k)*W_pre preserves
singular-vector geometry and effective-rank statistics while rescaling singular
values by exactly sqrt(k), consistent with Eq 29-30 of the theory.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.simulation import noisy_sgd_matrix
from src.spectrum import compute_svd, effective_rank_v1, effective_rank_v2
from src.utils import set_seed, wasserstein_1d


def _ou_grad(beta1: float):
    """Quadratic restoring-force gradient: grad L = beta1 * W."""
    def _g(W):
        return beta1 * W
    return _g


# ---------------------------------------------------------------------------
# Core invariance test
# ---------------------------------------------------------------------------

def test_isotropic_invariance(W_pre, k_grid=None):
    """Test all isotropic-perturbation invariance properties for a single matrix.

    For each scale factor k in *k_grid*, forms W_post = sqrt(k)*W_pre and
    verifies the following properties:

    1. **SV scaling (exact)**:  sigma_i(W_post) == sqrt(k) * sigma_i(W_pre).
    2. **Singular-vector invariance**: principal angles between column spaces of
       U_pre and U_post are zero.
    3. **Effective-rank invariance**: both definitions are unchanged by isotropic
       scaling (the normalised spectrum is scale-free).
    4. **Row-normalised weight invariance (Eq 30)**: w_i / ||w_i|| is identical
       before and after scaling.
    5. **Density rescaling law (Eq 29)**: p_post(sigma) = p_pre(sigma/sqrt(k)) /
       sqrt(k), validated via Wasserstein distance between sigma_post and
       sqrt(k)*sigma_pre (should be ~0).

    Parameters
    ----------
    W_pre : np.ndarray, shape (m, n)
        Baseline weight matrix.
    k_grid : list of float, optional
        Scale factors to test.  Defaults to [0.5, 0.8, 1.2, 2.0].

    Returns
    -------
    dict
        Keyed by k; each value is a dict of numeric error / comparison metrics.
    """
    if k_grid is None:
        k_grid = [0.5, 0.8, 1.2, 2.0]

    U_pre, s_pre, Vt_pre = compute_svd(W_pre)
    er1_pre = effective_rank_v1(s_pre)
    er2_pre = effective_rank_v2(s_pre)

    # Row-norm directions of the baseline matrix
    row_norms_pre = np.linalg.norm(W_pre, axis=1, keepdims=True)
    row_dirs_pre = W_pre / np.maximum(row_norms_pre, 1e-12)

    results = {}
    for k in k_grid:
        W_post = np.sqrt(k) * W_pre
        U_post, s_post, Vt_post = compute_svd(W_post)

        # ---- 1. SV scaling error ----------------------------------------
        s_expected = np.sqrt(k) * s_pre
        sv_max_err = float(np.max(np.abs(s_post - s_expected)))
        sv_rel_err = float(sv_max_err / (np.mean(s_expected) + 1e-12))

        # ---- 2. Principal angles between left-singular-vector spaces -----
        # cos(theta_i) = singular values of U_pre.T @ U_post
        cross = U_pre.T @ U_post  # (r, r), r = rank
        cos_angles = np.linalg.svd(cross, compute_uv=False)
        cos_angles = np.clip(cos_angles, -1.0, 1.0)
        principal_angles = np.degrees(np.arccos(cos_angles))
        max_principal_angle_deg = float(np.max(np.abs(principal_angles)))

        # Principal angles between right-singular-vector spaces
        cross_v = Vt_pre @ Vt_post.T  # (r, r)
        cos_v = np.linalg.svd(cross_v, compute_uv=False)
        cos_v = np.clip(cos_v, -1.0, 1.0)
        max_right_angle_deg = float(np.max(np.degrees(np.arccos(cos_v))))

        # ---- 3. Effective rank invariance --------------------------------
        er1_post = float(effective_rank_v1(s_post))
        er2_post = float(effective_rank_v2(s_post))
        er1_err = float(abs(er1_post - er1_pre))
        er2_err = float(abs(er2_post - er2_pre))

        # ---- 4. Row-normalised weight invariance (Eq 30) ----------------
        row_norms_post = np.linalg.norm(W_post, axis=1, keepdims=True)
        row_dirs_post = W_post / np.maximum(row_norms_post, 1e-12)
        row_norm_max_err = float(np.max(np.abs(row_dirs_post - row_dirs_pre)))

        # ---- 5. Density rescaling law (Eq 29) ---------------------------
        # W_post = sqrt(k)*W_pre  =>  s_post = sqrt(k)*s_pre exactly.
        # Wasserstein distance between empirical s_post and sqrt(k)*s_pre is 0.
        density_wasserstein = float(wasserstein_1d(s_post, s_expected))

        # Additional: Wasserstein distance after rescaling s_post back
        s_post_rescaled = s_post / np.sqrt(k)
        rescaled_wasserstein = float(wasserstein_1d(s_post_rescaled, s_pre))

        # Row-normalised portfolio weight invariance (Eq 30):
        # w_i = W_ti / sum_j W_tj  (row sum normalisation, not L2)
        row_sums_pre = W_pre.sum(axis=1)
        row_sums_post = W_post.sum(axis=1)
        valid_rows = (np.abs(row_sums_pre) > 1e-12) & (np.abs(row_sums_post) > 1e-12)
        if valid_rows.any():
            w_pre_norm = W_pre[valid_rows] / row_sums_pre[valid_rows, np.newaxis]
            w_post_norm = W_post[valid_rows] / row_sums_post[valid_rows, np.newaxis]
            max_weight_change = float(np.max(np.abs(w_post_norm - w_pre_norm)))
        else:
            max_weight_change = float("nan")

        per_k_entry = {
            "k": k,
            # SV scaling error (key expected by tests)
            "sv_scaling_error": sv_max_err,
            "sv_rel_err": sv_rel_err,
            # Singular vector invariance
            "max_left_principal_angle_deg": max_principal_angle_deg,
            "max_right_principal_angle_deg": max_right_angle_deg,
            # Effective ranks
            "effective_rank_v1_pre": er1_pre,
            "effective_rank_v1_post": er1_post,
            "effective_rank_v1_err": er1_err,
            "effective_rank_v2_pre": er2_pre,
            "effective_rank_v2_post": er2_post,
            "effective_rank_v2_err": er2_err,
            # Row-normalised weight invariance (key expected by tests)
            "max_weight_change": max_weight_change,
            "row_norm_direction_max_err": row_norm_max_err,
            # Density rescaling
            "density_wasserstein_err": density_wasserstein,
            "rescaled_back_wasserstein": rescaled_wasserstein,
        }
        results[k] = per_k_entry

    # Return with "per_k" list (expected by tests) and k-keyed dict
    per_k_list = [results[k] for k in k_grid]
    return {"per_k": per_k_list, "by_k": results}


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment(n_matrices=20, m=12, n=10, seed=42):
    """Generate baseline weight matrices and run isotropic invariance tests.

    Baseline matrices are drawn from the stationary distribution of noisy SGD
    (post burn-in).  Each matrix is tested for every scale factor in the
    default k_grid.

    Parameters
    ----------
    n_matrices : int
        Number of independent baseline matrices to test.
    m, n : int
        Matrix dimensions.
    seed : int
        Master random seed.

    Returns
    -------
    dict
        Contains per-matrix test results, aggregated error statistics across
        matrices (key ``aggregated``), a flat ``per_k_summary`` list for
        downstream reporting, and the list of baseline matrices.
    """
    set_seed(seed)
    k_grid = [0.5, 0.8, 1.2, 2.0]
    grad_func = _ou_grad(beta1=1.0)

    # Collect stationary W matrices from independent SGD runs
    W_baselines = []
    for mat_idx in range(n_matrices):
        rng = np.random.default_rng(seed + mat_idx)
        W0 = rng.standard_normal((m, n)) * 0.1
        W_traj = noisy_sgd_matrix(
            W0=W0,
            grad_func=grad_func,
            eta=0.01,
            D=0.5,
            n_steps=1500,
            save_every=50,
            seed=seed + mat_idx,
        )
        W_baselines.append(W_traj[-1])  # take the final (stationary) matrix

    # Run invariance tests for each baseline matrix
    all_test_results = []
    for W_pre in W_baselines:
        test_res = test_isotropic_invariance(W_pre, k_grid=k_grid)
        all_test_results.append(test_res)

    # Aggregate errors across matrices for each k using per_k list
    aggregated = {}
    for k in k_grid:
        per_mat_entries = [r["by_k"][k] for r in all_test_results]
        metric_keys = [key for key in per_mat_entries[0].keys() if key != "k"]
        aggregated[k] = {}
        for key in metric_keys:
            vals = [e[key] for e in per_mat_entries if not np.isnan(e.get(key, float("nan")))]
            if vals:
                aggregated[k][key + "_mean"] = float(np.mean(vals))
                aggregated[k][key + "_std"] = float(np.std(vals))
                aggregated[k][key + "_max"] = float(np.max(vals))
            else:
                aggregated[k][key + "_mean"] = float("nan")
                aggregated[k][key + "_std"] = float("nan")
                aggregated[k][key + "_max"] = float("nan")

    # Flat per_k_summary: one row per k, averaged across matrices
    per_k_summary = []
    for k in k_grid:
        entry = {"k": k}
        entry.update(aggregated[k])
        per_k_summary.append(entry)

    return {
        "params": dict(n_matrices=n_matrices, m=m, n=n, seed=seed, k_grid=k_grid),
        "W_baselines": W_baselines,
        "per_matrix_results": all_test_results,
        "aggregated": aggregated,
        "per_k_summary": per_k_summary,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(results, save_dir):
    """Create and save plots for Experiment 2.

    Produces:
    - exp2_sv_density_overlay.png : SV density for each k overlaid on pre-density
    - exp2_sv_error_vs_k.png      : SV scaling error vs k
    - exp2_angle_vs_k.png         : principal angles between singular spaces vs k
    - exp2_eff_rank_vs_k.png      : effective-rank deviations vs k

    Parameters
    ----------
    results : dict
        Output of :func:`run_experiment`.
    save_dir : str or Path
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    params = results["params"]
    k_grid = params["k_grid"]
    m, n = params["m"], params["n"]
    agg = results["aggregated"]

    # Use a single representative baseline matrix for density plots
    W_pre = results["W_baselines"][0]
    _, s_pre, _ = compute_svd(W_pre)

    palette = sns.color_palette("tab10", len(k_grid) + 1)

    # ---- 1. SV density overlay ------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(s_pre, bins=20, density=True, alpha=0.55, color=palette[0], label="k=1 (pre)")
    for i, k in enumerate(k_grid):
        s_post = np.sqrt(k) * s_pre
        ax.hist(s_post, bins=20, density=True, alpha=0.45, color=palette[i + 1],
                label=f"k={k}")
    ax.set_xlabel("Singular Value σ")
    ax.set_ylabel("Density")
    ax.set_title(f"Isotropic SV Density Overlay  (m={m}, n={n})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_dir / "exp2_sv_density_overlay.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 2. SV scaling error vs k ---------------------------------------
    sv_errs_mean = [agg[k].get("sv_scaling_error_mean", agg[k].get("sv_max_abs_err_mean", 0)) for k in k_grid]
    sv_errs_std = [agg[k].get("sv_scaling_error_std", agg[k].get("sv_max_abs_err_std", 0)) for k in k_grid]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(k_grid, sv_errs_mean, yerr=sv_errs_std, fmt="o-", capsize=4)
    ax.set_xlabel("Scale factor k")
    ax.set_ylabel("max |σ_post − √k · σ_pre|")
    ax.set_title("SV Scaling Error (should be ≈ 0)")
    ax.set_yscale("log") if min(sv_errs_mean) > 0 else None
    fig.tight_layout()
    fig.savefig(save_dir / "exp2_sv_error_vs_k.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 3. Principal angles vs k ----------------------------------------
    angles_mean = [agg[k]["max_left_principal_angle_deg_mean"] for k in k_grid]
    angles_std = [agg[k]["max_left_principal_angle_deg_std"] for k in k_grid]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(k_grid, angles_mean, yerr=angles_std, fmt="s-", capsize=4, color="C1")
    ax.set_xlabel("Scale factor k")
    ax.set_ylabel("Max principal angle (°)")
    ax.set_title("Left SV-Space Angle vs k  (should be ≈ 0)")
    fig.tight_layout()
    fig.savefig(save_dir / "exp2_angle_vs_k.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 4. Effective-rank deviations vs k --------------------------------
    er1_errs = [agg[k]["effective_rank_v1_err_mean"] for k in k_grid]
    er2_errs = [agg[k]["effective_rank_v2_err_mean"] for k in k_grid]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(k_grid, er1_errs, "o-", label="Eff. rank v1 error")
    ax.plot(k_grid, er2_errs, "s--", label="Eff. rank v2 error")
    ax.axhline(0, color="k", lw=0.7, ls=":")
    ax.set_xlabel("Scale factor k")
    ax.set_ylabel("|EffRank_post − EffRank_pre|")
    ax.set_title("Effective Rank Invariance vs k  (should be ≈ 0)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_dir / "exp2_eff_rank_vs_k.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    print("=== Experiment 2: Isotropic Perturbation Invariance ===\n")

    results = run_experiment()
    k_grid = results["params"]["k_grid"]
    agg = results["aggregated"]

    for k in k_grid:
        sv_err = agg[k]["sv_scaling_error_mean"]
        angle = agg[k]["max_left_principal_angle_deg_mean"]
        er1_err = agg[k]["effective_rank_v1_err_mean"]
        w1 = agg[k]["density_wasserstein_err_mean"]
        print(
            f"k={k:4.1f} | SV err={sv_err:.2e} | "
            f"angle={angle:.2e}° | ER1 err={er1_err:.2e} | "
            f"W1={w1:.2e}"
        )

    save_dir = Path(__file__).parent.parent / "results" / "exp2"
    plot_results(results, save_dir)
    print(f"\nPlots saved to {save_dir}")


if __name__ == "__main__":
    main()
