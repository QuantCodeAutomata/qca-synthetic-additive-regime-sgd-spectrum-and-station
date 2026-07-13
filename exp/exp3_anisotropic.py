"""Experiment 3: Anisotropic Perturbation Distortion.

Studies how non-uniform (anisotropic) column-wise scaling of a weight matrix
distorts the singular-value spectrum and weight geometry, and validates the
first-order weight-change prediction Delta_w* = -(1/gamma)*V_cov^{-1}*(delta - delta_bar*1).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.simulation import noisy_sgd_matrix
from src.spectrum import compute_svd, effective_rank_v1, effective_rank_v2
from src.utils import set_seed, wasserstein_1d


# ---------------------------------------------------------------------------
# Perturbation application
# ---------------------------------------------------------------------------

def apply_anisotropic_perturbation(W_pre, delta, h=0.1):
    """Apply column-wise anisotropic scaling to a weight matrix.

    Each column (asset) i of W_pre is scaled by (1 - h*delta[i]):

        W_post[:, i] = W_pre[:, i] * (1 - h*delta[i])

    Parameters
    ----------
    W_pre : np.ndarray, shape (m, n)
        Baseline weight matrix.
    delta : np.ndarray, shape (n,)
        Per-asset perturbation signal.
    h : float
        Perturbation step size.

    Returns
    -------
    np.ndarray, shape (m, n)
        Perturbed weight matrix.
    """
    scale = 1.0 - h * np.asarray(delta)  # (n,)
    return W_pre * scale[np.newaxis, :]   # broadcast over rows


# ---------------------------------------------------------------------------
# Distortion metrics
# ---------------------------------------------------------------------------

def compute_distortion_metrics(W_pre, W_post, sigma_pre, U_pre, Vt_pre):
    """Compute spectral and weight-geometry distortion between pre and post matrices.

    Parameters
    ----------
    W_pre : np.ndarray, shape (m, n)
    W_post : np.ndarray, shape (m, n)
    sigma_pre : np.ndarray, shape (r,)
        Pre-perturbation singular values (descending).
    U_pre : np.ndarray, shape (m, r)
        Pre-perturbation left singular vectors.
    Vt_pre : np.ndarray, shape (r, n)
        Pre-perturbation right singular vectors (rows).

    Returns
    -------
    dict
        Spectral distances, Frobenius norms, principal angles, per-column weight
        changes, and effective-rank shifts.
    """
    U_post, sigma_post, Vt_post = compute_svd(W_post)
    r = len(sigma_pre)

    # Frobenius-norm distortion
    diff_frob = float(np.linalg.norm(W_post - W_pre, "fro"))
    pre_frob = float(np.linalg.norm(W_pre, "fro"))
    rel_frob = diff_frob / (pre_frob + 1e-12)

    # Spectral (SV-vector) distortion
    # Align lengths in case r differs between pre and post
    r_min = min(len(sigma_pre), len(sigma_post))
    sv_l2_dist = float(np.linalg.norm(sigma_post[:r_min] - sigma_pre[:r_min]))
    sv_linf_dist = float(np.max(np.abs(sigma_post[:r_min] - sigma_pre[:r_min])))
    sv_wasserstein = float(wasserstein_1d(sigma_post[:r_min], sigma_pre[:r_min]))

    # Principal angles between left singular spaces
    cross_U = U_pre.T @ U_post          # (r, r_post)
    min_r = min(cross_U.shape)
    cos_U = np.linalg.svd(cross_U[:min_r, :min_r], compute_uv=False)
    cos_U = np.clip(cos_U, -1.0, 1.0)
    angles_U_deg = np.degrees(np.arccos(cos_U))
    max_left_angle_deg = float(np.max(angles_U_deg))
    mean_left_angle_deg = float(np.mean(angles_U_deg))

    # Principal angles between right singular spaces
    cross_V = Vt_pre @ Vt_post.T        # (r, r_post)
    cos_V = np.linalg.svd(cross_V[:min_r, :min_r], compute_uv=False)
    cos_V = np.clip(cos_V, -1.0, 1.0)
    max_right_angle_deg = float(np.max(np.degrees(np.arccos(cos_V))))

    # Per-column (per-asset) weight changes
    col_diff_norms = np.linalg.norm(W_post - W_pre, axis=0)   # (n,)
    col_pre_norms = np.linalg.norm(W_pre, axis=0)             # (n,)
    col_rel_changes = col_diff_norms / (col_pre_norms + 1e-12)

    # Effective rank shifts
    er1_pre = float(effective_rank_v1(sigma_pre))
    er1_post = float(effective_rank_v1(sigma_post))
    er2_pre = float(effective_rank_v2(sigma_pre))
    er2_post = float(effective_rank_v2(sigma_post))

    return {
        "frobenius_diff": diff_frob,
        "frobenius_rel": rel_frob,
        "sv_l2_dist": sv_l2_dist,
        "sv_linf_dist": sv_linf_dist,
        # sv_abs_change: L∞ norm of SV vector difference (Eq 3 distortion metric)
        "sv_abs_change": sv_linf_dist,
        "sv_wasserstein": sv_wasserstein,
        "max_left_principal_angle_deg": max_left_angle_deg,
        "mean_left_principal_angle_deg": mean_left_angle_deg,
        "max_right_principal_angle_deg": max_right_angle_deg,
        "col_rel_change_mean": float(np.mean(col_rel_changes)),
        "col_rel_change_max": float(np.max(col_rel_changes)),
        "col_rel_changes": col_rel_changes.tolist(),
        "effective_rank_v1_pre": er1_pre,
        "effective_rank_v1_post": er1_post,
        "effective_rank_v1_shift": float(er1_post - er1_pre),
        "effective_rank_v2_pre": er2_pre,
        "effective_rank_v2_post": er2_post,
        "effective_rank_v2_shift": float(er2_post - er2_pre),
    }


# ---------------------------------------------------------------------------
# First-order prediction test
# ---------------------------------------------------------------------------

def test_first_order_prediction(W_pre, delta, V_cov, gamma=1.0):
    """Validate the first-order portfolio weight-change prediction.

    The theory predicts the optimal aggregate weight change (Eq in theory):

        Delta_w* = -(1/gamma) * V_cov^{-1} * (delta - delta_bar * 1)

    We compare the direction of this prediction to the actual per-asset
    fractional weight change induced by the anisotropic perturbation, and
    compute alignment (cosine similarity) and relative RMSE.

    Parameters
    ----------
    W_pre : np.ndarray, shape (m, n)
    delta : np.ndarray, shape (n,)
        Per-asset perturbation signal.
    V_cov : np.ndarray, shape (n, n)
        Asset weight covariance matrix (e.g., (1/m)*W_pre.T @ W_pre).
    gamma : float
        Risk-aversion coefficient.

    Returns
    -------
    dict
        Theoretical and actual weight-change vectors with comparison metrics.
    """
    n = len(delta)
    delta_bar = float(np.mean(delta))
    centered_delta = delta - delta_bar

    # Theoretical first-order prediction via V_cov^{-1}
    try:
        Delta_w_pred = -(1.0 / gamma) * np.linalg.solve(V_cov, centered_delta)
    except np.linalg.LinAlgError:
        Delta_w_pred = -(1.0 / gamma) * np.linalg.lstsq(V_cov, centered_delta, rcond=None)[0]

    # Actual per-column (per-asset) weight change from the perturbation
    # The perturbation scales column i by (1 - h*delta[i]), so the fractional
    # change for column i (averaged across rows) equals -h*delta[i].
    # We use -delta (up to the step size h) as the empirical signal.
    actual_col_changes = -delta  # proportional fractional change per asset

    # Normalise both vectors to compare directions
    pred_norm = np.linalg.norm(Delta_w_pred)
    actual_norm = np.linalg.norm(actual_col_changes)

    if pred_norm > 1e-12 and actual_norm > 1e-12:
        cosine_sim = float(
            np.dot(Delta_w_pred, actual_col_changes) / (pred_norm * actual_norm)
        )
    else:
        cosine_sim = 0.0

    # Scale prediction to same magnitude as actual for RMSE
    if pred_norm > 1e-12:
        scale = actual_norm / pred_norm
        Delta_w_pred_scaled = Delta_w_pred * scale
    else:
        Delta_w_pred_scaled = Delta_w_pred

    rmse = float(np.sqrt(np.mean((Delta_w_pred_scaled - actual_col_changes) ** 2)))
    rel_rmse = rmse / (actual_norm / np.sqrt(n) + 1e-12)

    return {
        "delta_bar": delta_bar,
        "Delta_w_predicted": Delta_w_pred.tolist(),
        "actual_col_changes": actual_col_changes.tolist(),
        "cosine_similarity": cosine_sim,
        "rmse": rmse,
        "rel_rmse": rel_rmse,
        "pred_norm": float(pred_norm),
        "actual_norm": float(actual_norm),
    }


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment(m=15, n=10, n_matrices=10, seed=42):
    """Run Experiment 3: anisotropic perturbation distortion.

    Workflow:
    1. Generate baseline W matrices from the stationary distribution of noisy SGD.
    2. Design perturbation scenarios with varying Var(delta).
    3. Apply anisotropic perturbations and measure spectral/weight distortion.
    4. Test first-order weight-change prediction against empirical changes.
    5. Summarise distortion vs Var(delta).

    Parameters
    ----------
    m, n : int
        Weight matrix dimensions.
    n_matrices : int
        Number of independent baseline matrices.
    seed : int
        Master random seed.

    Returns
    -------
    dict
        Per-matrix and aggregated distortion metrics, first-order prediction
        scores, and a summary DataFrame.
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)

    variance_levels = [0.01, 0.05, 0.10, 0.20, 0.50]
    h = 0.1  # perturbation step size

    # Generate baseline weight matrices from SGD stationary distribution
    def _ou_grad_fn(W, beta1=1.0):
        return beta1 * W

    W_baselines = []
    for mat_idx in range(n_matrices):
        W0 = rng.standard_normal((m, n)) * 0.1
        W_traj = noisy_sgd_matrix(
            W0=W0,
            grad_func=lambda W: _ou_grad_fn(W),
            eta=0.01,
            D=0.5,
            n_steps=2000,
            save_every=100,
            seed=seed + mat_idx,
        )
        W_baselines.append(W_traj[-1])

    all_records = []
    per_matrix_results = []

    for mat_idx, W_pre in enumerate(W_baselines):
        U_pre, sigma_pre, Vt_pre = compute_svd(W_pre)

        # Asset weight covariance: (n, n) Gram matrix of column weight vectors
        V_cov = (W_pre.T @ W_pre) / m

        mat_results = {"mat_idx": mat_idx, "scenarios": []}

        for var_delta in variance_levels:
            # Sample several delta vectors for this variance level
            n_trials = 5
            for trial in range(n_trials):
                delta = rng.normal(0.0, np.sqrt(var_delta), size=n)

                W_post = apply_anisotropic_perturbation(W_pre, delta, h=h)

                # Distortion metrics
                dist = compute_distortion_metrics(
                    W_pre, W_post, sigma_pre, U_pre, Vt_pre
                )

                # First-order prediction test
                fo = test_first_order_prediction(W_pre, delta, V_cov, gamma=1.0)

                record = {
                    "mat_idx": mat_idx,
                    "var_delta": var_delta,
                    "trial": trial,
                    "delta_std": float(np.std(delta)),
                    "frobenius_rel": dist["frobenius_rel"],
                    "sv_wasserstein": dist["sv_wasserstein"],
                    "sv_linf_dist": dist["sv_linf_dist"],
                    "max_left_angle_deg": dist["max_left_principal_angle_deg"],
                    "er1_shift": dist["effective_rank_v1_shift"],
                    "er2_shift": dist["effective_rank_v2_shift"],
                    "col_rel_change_mean": dist["col_rel_change_mean"],
                    "cosine_similarity": fo["cosine_similarity"],
                    "prediction_rel_rmse": fo["rel_rmse"],
                }
                all_records.append(record)
                mat_results["scenarios"].append({"var_delta": var_delta, "dist": dist, "fo": fo})

        per_matrix_results.append(mat_results)

    summary_df = pd.DataFrame(all_records)

    # Aggregate over matrices and trials per variance level
    agg_df = (
        summary_df.groupby("var_delta")
        .agg(
            frobenius_rel_mean=("frobenius_rel", "mean"),
            frobenius_rel_std=("frobenius_rel", "std"),
            sv_wasserstein_mean=("sv_wasserstein", "mean"),
            sv_wasserstein_std=("sv_wasserstein", "std"),
            max_left_angle_mean=("max_left_angle_deg", "mean"),
            er1_shift_mean=("er1_shift", "mean"),
            er2_shift_mean=("er2_shift", "mean"),
            cosine_sim_mean=("cosine_similarity", "mean"),
            cosine_sim_std=("cosine_similarity", "std"),
            pred_rel_rmse_mean=("prediction_rel_rmse", "mean"),
        )
        .reset_index()
    )

    return {
        "params": dict(m=m, n=n, n_matrices=n_matrices, seed=seed,
                       variance_levels=variance_levels, h=h),
        "W_baselines": W_baselines,
        "scenarios": all_records,           # flat list of all scenario records
        "per_matrix_results": per_matrix_results,
        "sensitivity_df": summary_df,       # alias expected by tests
        "summary_df": summary_df,
        "aggregated_df": agg_df,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(results, save_dir):
    """Create and save plots for Experiment 3.

    Produces:
    - exp3_distortion_vs_vardelta.png : spectral distortion metrics vs Var(delta)
    - exp3_angle_vs_vardelta.png      : principal angle vs Var(delta)
    - exp3_prediction_accuracy.png   : cosine similarity & RMSE of first-order prediction
    - exp3_col_weight_changes.png    : per-column weight change distribution

    Parameters
    ----------
    results : dict
        Output of :func:`run_experiment`.
    save_dir : str or Path
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    agg = results["aggregated_df"]
    summary = results["summary_df"]
    params = results["params"]
    m, n = params["m"], params["n"]

    var_levels = agg["var_delta"].values

    # ---- 1. Distortion metrics vs Var(delta) ----------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ax = axes[0]
    ax.errorbar(
        var_levels, agg["frobenius_rel_mean"], yerr=agg["frobenius_rel_std"],
        fmt="o-", capsize=4, label="Rel. Frobenius dist."
    )
    ax.set_xlabel("Var(δ)")
    ax.set_ylabel("||ΔW||_F / ||W_pre||_F")
    ax.set_title("Frobenius Distortion vs Var(δ)")
    ax.set_xscale("log")
    ax.legend()

    ax = axes[1]
    ax.errorbar(
        var_levels, agg["sv_wasserstein_mean"], yerr=agg["sv_wasserstein_std"],
        fmt="s-", capsize=4, color="C1", label="SV Wasserstein dist."
    )
    ax.set_xlabel("Var(δ)")
    ax.set_ylabel("W₁(σ_post, σ_pre)")
    ax.set_title("SV Wasserstein Distortion vs Var(δ)")
    ax.set_xscale("log")
    ax.legend()

    fig.suptitle(f"Anisotropic Perturbation Distortion  (m={m}, n={n})")
    fig.tight_layout()
    fig.savefig(save_dir / "exp3_distortion_vs_vardelta.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 2. Principal angle vs Var(delta) --------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(var_levels, agg["max_left_angle_mean"], "o-", color="C2")
    ax.set_xlabel("Var(δ)")
    ax.set_ylabel("Max left principal angle (°)")
    ax.set_title("Left SV-Space Rotation vs Var(δ)")
    ax.set_xscale("log")
    fig.tight_layout()
    fig.savefig(save_dir / "exp3_angle_vs_vardelta.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 3. First-order prediction accuracy -------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ax = axes[0]
    ax.errorbar(
        var_levels, agg["cosine_sim_mean"], yerr=agg["cosine_sim_std"],
        fmt="o-", capsize=4, color="C3"
    )
    ax.axhline(1.0, color="k", ls=":", lw=0.8, label="Perfect alignment")
    ax.set_xlabel("Var(δ)")
    ax.set_ylabel("Cosine similarity")
    ax.set_title("Prediction Direction Alignment")
    ax.set_xscale("log")
    ax.legend()

    ax = axes[1]
    ax.plot(var_levels, agg["pred_rel_rmse_mean"], "s-", color="C4")
    ax.set_xlabel("Var(δ)")
    ax.set_ylabel("Relative RMSE")
    ax.set_title("First-Order Prediction Error")
    ax.set_xscale("log")

    fig.suptitle("First-Order Weight-Change Prediction")
    fig.tight_layout()
    fig.savefig(save_dir / "exp3_prediction_accuracy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 4. Per-column weight change distribution (largest Var) ----------
    large_var = summary[summary["var_delta"] == summary["var_delta"].max()]
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.violinplot(data=summary, x="var_delta", y="col_rel_change_mean",
                   ax=ax, palette="muted")
    ax.set_xlabel("Var(δ)")
    ax.set_ylabel("Mean col. rel. weight change")
    ax.set_title("Per-Asset Weight Change Distribution")
    fig.tight_layout()
    fig.savefig(save_dir / "exp3_col_weight_changes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    print("=== Experiment 3: Anisotropic Perturbation Distortion ===\n")

    results = run_experiment()
    agg = results["aggregated_df"]

    print(agg[[
        "var_delta", "frobenius_rel_mean", "sv_wasserstein_mean",
        "max_left_angle_mean", "cosine_sim_mean", "pred_rel_rmse_mean"
    ]].to_string(index=False))

    save_dir = Path(__file__).parent.parent / "results" / "exp3"
    plot_results(results, save_dir)
    results["aggregated_df"].to_csv(save_dir / "exp3_aggregated.csv", index=False)
    results["summary_df"].to_csv(save_dir / "exp3_summary.csv", index=False)
    print(f"\nResults saved to {save_dir}")


if __name__ == "__main__":
    main()
