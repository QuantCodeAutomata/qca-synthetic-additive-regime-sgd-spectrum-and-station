"""Experiment 7: Neural Training Objective Comparison - MLE vs Score Matching vs DSM.

Tests whether DSM-trained linear models produce cleaner spectral structure than
MLE-trained models, as the paper predicts. Uses pure numpy/scipy for training to
avoid PyTorch dependency; implements exact gradient-descent with Gaussian noise
injected post-step to mimic noisy SGD.

# Custom — Context7 found no library equivalent for objective-specific spectral comparison.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.simulation import euler_maruyama, ou_drift
from src.spectrum import compute_svd, effective_rank_v1, effective_rank_v2
from src.theory import theoretical_sv_density, fit_sv_density, ks_test_sv_density
from src.utils import set_seed, wasserstein_1d


def simulate_ou_dataset(
    T: float = 5.0,
    dt: float = 0.01,
    D: float = 0.5,
    kappa: float = 1.0,
    n_traj: int = 200,
    seed: int = 42,
) -> tuple:
    """Simulate OU dataset and split into train/val/test.

    Parameters
    ----------
    T : float
        Total simulation time per trajectory.
    dt : float
        Time step.
    D : float
        Diffusion coefficient.
    kappa : float
        Mean reversion rate.
    n_traj : int
        Number of trajectories.
    seed : int
        Random seed.

    Returns
    -------
    tuple
        (X_train, X_val, X_test) each of shape (n_steps, n_traj_split).
    """
    rng = np.random.default_rng(seed)
    v_func = lambda x: ou_drift(x, kappa=kappa)  # noqa: E731
    all_trajs = []
    for i in range(n_traj):
        x0 = rng.uniform(-2.0, 2.0, size=(1,))
        traj = euler_maruyama(v_func, x0, T, dt, D, seed=int(rng.integers(0, 2**31)))
        all_trajs.append(traj[:, 0])  # 1D trajectories

    # Stack as columns: shape (n_steps, n_traj)
    X = np.stack(all_trajs, axis=1)

    # Split into train (60%), val (20%), test (20%)
    n_t = n_traj
    n_train = int(n_t * 0.6)
    n_val = int(n_t * 0.2)
    X_train = X[:, :n_train]
    X_val = X[:, n_train:n_train + n_val]
    X_test = X[:, n_train + n_val:]

    return X_train, X_val, X_test


def mle_loss(W: np.ndarray, X: np.ndarray, dt: float, D: float) -> float:
    """MLE loss for linear drift model: L = (1/(4*D*T*dt))*sum(x_{t+1}-x_t-W@x_t*dt)^2.

    Parameters
    ----------
    W : np.ndarray
        Weight matrix (dim, dim) for linear model v_hat(x) = W@x.
    X : np.ndarray
        Trajectory matrix (n_steps, n_traj).
    dt : float
        Time step.
    D : float
        Diffusion coefficient.

    Returns
    -------
    float
        Scalar loss value.
    """
    n_steps, n_traj = X.shape
    x_t = X[:-1, :]     # (n_steps-1, n_traj)
    x_next = X[1:, :]   # (n_steps-1, n_traj)
    # For 1D: W is (1,1); each state x_t[s,j] is a scalar.
    # v_hat[s,j] = W[0,0] * x_t[s,j] — element-wise across all trajectories.
    w_scalar = float(W.flat[0])
    v_hat = x_t * w_scalar  # (n_steps-1, n_traj)
    residuals = x_next - x_t - v_hat * dt
    T_total = (n_steps - 1) * dt
    return float(np.sum(residuals ** 2) / (4.0 * D * T_total * dt))


def mle_grad(W: np.ndarray, X: np.ndarray, dt: float, D: float) -> np.ndarray:
    """Gradient of MLE loss w.r.t. W.

    Parameters
    ----------
    W : np.ndarray
        Weight matrix (dim, dim).
    X : np.ndarray
        Trajectory (n_steps, n_traj).
    dt : float
        Time step.
    D : float
        Diffusion coefficient.

    Returns
    -------
    np.ndarray
        Gradient of same shape as W.
    """
    n_steps, n_traj = X.shape
    x_t = X[:-1, :]     # (n_steps-1, n_traj)
    x_next = X[1:, :]
    w_scalar = float(W.flat[0])
    v_hat = x_t * w_scalar  # element-wise; same fix as mle_loss
    residuals = x_next - x_t - v_hat * dt  # (n_steps-1, n_traj)
    T_total = (n_steps - 1) * dt
    # dL/dW[0,0] = -(dt/(2*D*T_total)) * sum_{s,j} residuals[s,j]*x_t[s,j]
    grad_scalar = -float(np.sum(residuals * x_t)) * dt / (2.0 * D * T_total)
    return np.array([[grad_scalar]])


def score_matching_loss(W: np.ndarray, X: np.ndarray, dt: float, D: float) -> float:
    """Score matching loss using finite-difference approximation of the score.

    For a 1D OU process with drift v(x) = W*x, the score at x is:
    s(x) = (v(x) - 0) / (2D) approximately = W*x / (2D).
    We implement the Hyvarinen score matching objective:
    L_SM = E[||score_model(x)||^2 + 2*div(score_model(x))]
    For linear model score_model(x) = W*x/(2D):
      = E[(W*x/(2D))^2 + 2*W/(2D)]
    Simplified for 1D scalar W: L_SM = E[W^2*x^2/(4D^2)] + W/D

    Parameters
    ----------
    W : np.ndarray
        Weight matrix (1,1).
    X : np.ndarray
        Trajectory (n_steps, n_traj).
    dt : float
        Time step (unused in SM loss, kept for API consistency).
    D : float
        Diffusion coefficient.

    Returns
    -------
    float
        Scalar SM loss value.
    """
    w_scalar = float(W.flat[0])
    x_vals = X.flatten()
    # Hyvarinen SM for Gaussian model with score s(x) = w*x / (2D)
    # L_SM = E[(w*x/(2D))^2] + 2*E[d/dx (w*x/(2D))]
    #      = w^2/(4D^2)*mean(x^2) + 2*w/(2D)
    #      = w^2/(4D^2)*mean(x^2) + w/D
    loss_sm = float((w_scalar ** 2) / (4.0 * D ** 2) * np.mean(x_vals ** 2)
                    + w_scalar / D)
    return loss_sm


def score_matching_grad(W: np.ndarray, X: np.ndarray, dt: float, D: float) -> np.ndarray:
    """Gradient of score matching loss w.r.t. W.

    Parameters
    ----------
    W : np.ndarray
        Weight matrix (1,1).
    X : np.ndarray
        Trajectory (n_steps, n_traj).
    dt : float
        Time step.
    D : float
        Diffusion coefficient.

    Returns
    -------
    np.ndarray
        Gradient of same shape as W.
    """
    w_scalar = float(W.flat[0])
    x_vals = X.flatten()
    grad_w = (w_scalar / (2.0 * D ** 2) * np.mean(x_vals ** 2) + 1.0 / D)
    return np.array([[grad_w]])


def dsm_loss(W: np.ndarray, X: np.ndarray, sigma_noise: float = 0.1) -> float:
    """Denoising Score Matching loss.

    Corrupts data with isotropic Gaussian noise and trains the model to predict
    the denoising direction:
    L_DSM = E_x E_eps [||W*(x+eps) - (-eps/sigma_noise^2)||^2]
    where eps ~ N(0, sigma_noise^2 * I).

    Parameters
    ----------
    W : np.ndarray
        Weight matrix (1,1).
    X : np.ndarray
        Trajectory (n_steps, n_traj).
    sigma_noise : float
        Isotropic noise level for corruption.

    Returns
    -------
    float
        Scalar DSM loss value.
    """
    rng = np.random.default_rng(12345)
    x_vals = X.flatten()
    eps = rng.normal(0, sigma_noise, size=x_vals.shape)
    x_noisy = x_vals + eps
    w_scalar = float(W.flat[0])
    # Model score: W*(x+eps) = w*(x+eps)
    # Target score: -eps/sigma_noise^2
    score_model = w_scalar * x_noisy
    score_target = -eps / (sigma_noise ** 2)
    return float(np.mean((score_model - score_target) ** 2))


def dsm_grad(W: np.ndarray, X: np.ndarray, sigma_noise: float = 0.1) -> np.ndarray:
    """Gradient of DSM loss w.r.t. W.

    Parameters
    ----------
    W : np.ndarray
        Weight matrix (1,1).
    X : np.ndarray
        Trajectory (n_steps, n_traj).
    sigma_noise : float
        Noise level.

    Returns
    -------
    np.ndarray
        Gradient of same shape as W.
    """
    rng = np.random.default_rng(12345)
    x_vals = X.flatten()
    eps = rng.normal(0, sigma_noise, size=x_vals.shape)
    x_noisy = x_vals + eps
    w_scalar = float(W.flat[0])
    score_model = w_scalar * x_noisy
    score_target = -eps / (sigma_noise ** 2)
    grad_w = float(2.0 * np.mean((score_model - score_target) * x_noisy))
    return np.array([[grad_w]])


def train_model(
    W0: np.ndarray,
    loss_fn: Callable,
    grad_fn: Callable,
    X_train: np.ndarray,
    n_epochs: int = 200,
    lr: float = 0.001,
    eta_noise: float = 0.001,
    D_noise: float = 0.1,
    save_every: int = 20,
    seed: int = 42,
    loss_kwargs: Optional[dict] = None,
) -> tuple:
    """Train a weight matrix W using gradient descent with optional Gaussian noise.

    Implements noisy gradient descent:
    W_{t+1} = W_t - lr*grad_L(W_t) + sqrt(2*eta_noise*D_noise)*Xi_t

    Parameters
    ----------
    W0 : np.ndarray
        Initial weight matrix.
    loss_fn : Callable
        Loss function(W, X, **kwargs).
    grad_fn : Callable
        Gradient function(W, X, **kwargs).
    X_train : np.ndarray
        Training data.
    n_epochs : int
        Number of training steps.
    lr : float
        Learning rate.
    eta_noise : float
        Noise level eta for SGD noise.
    D_noise : float
        Diffusion coefficient D for SGD noise.
    save_every : int
        Checkpoint interval.
    seed : int
        Random seed.
    loss_kwargs : dict
        Extra kwargs for loss_fn and grad_fn.

    Returns
    -------
    tuple
        (checkpoints_W, loss_history) where checkpoints_W is list of W arrays.
    """
    if loss_kwargs is None:
        loss_kwargs = {}
    rng = np.random.default_rng(seed)
    W = W0.copy()
    checkpoints_W = []
    loss_history = []
    noise_scale = float(np.sqrt(2.0 * eta_noise * D_noise))

    for epoch in range(n_epochs):
        loss_val = loss_fn(W, X_train, **loss_kwargs)
        grad = grad_fn(W, X_train, **loss_kwargs)
        noise = rng.standard_normal(W.shape) * noise_scale
        W = W - lr * grad + noise

        loss_history.append(loss_val)
        if epoch % save_every == 0:
            checkpoints_W.append(W.copy())

    checkpoints_W.append(W.copy())
    return checkpoints_W, loss_history


def extract_weight_matrix(W: np.ndarray) -> np.ndarray:
    """Return the weight matrix as-is (already a numpy array).

    Parameters
    ----------
    W : np.ndarray
        Weight matrix.

    Returns
    -------
    np.ndarray
        The weight matrix.
    """
    return W.copy()


def compute_spectral_metrics_list(
    W_list: list,
    m: int,
    n: int,
    beta1: float = 1.0,
    eta: float = 0.001,
    D: float = 0.1,
) -> dict:
    """Compute spectral metrics for a list of checkpointed weight matrices.

    Parameters
    ----------
    W_list : list
        List of weight matrices (one per checkpoint).
    m, n : int
        Matrix dimensions (for theory comparison).
    beta1, eta, D : float
        Theory parameters for Eq. 7 comparison.

    Returns
    -------
    dict
        Aggregated spectral metrics.
    """
    sigmas_all = []
    rank_v1_list = []
    rank_v2_list = []
    frob_list = []

    for W in W_list:
        if W.ndim < 2 or min(W.shape) < 1:
            continue
        U, sigma, Vt = compute_svd(W)
        sigmas_all.append(sigma)
        rank_v1_list.append(effective_rank_v1(sigma))
        rank_v2_list.append(effective_rank_v2(sigma))
        frob_list.append(float(np.linalg.norm(W, "fro")))

    if not sigmas_all:
        return {}

    pooled_sigmas = np.concatenate(sigmas_all)
    pooled_sigmas = pooled_sigmas[pooled_sigmas > 1e-12]

    result = {
        "mean_eff_rank_v1": float(np.mean(rank_v1_list)),
        "mean_eff_rank_v2": float(np.mean(rank_v2_list)),
        "mean_frobenius": float(np.mean(frob_list)),
        "pooled_sigmas": pooled_sigmas,
    }

    # Goodness-of-fit to Eq. 7 if enough singular values
    if len(pooled_sigmas) >= 5 and min(m, n) > 1:
        try:
            ks_result = ks_test_sv_density(pooled_sigmas, m, n, beta1, eta, D)
            result["ks_stat_theory"] = ks_result.get("ks_stat", np.nan)
            result["ks_p_theory"] = ks_result.get("p_value", np.nan)
        except Exception:
            result["ks_stat_theory"] = np.nan
            result["ks_p_theory"] = np.nan

    return result


def compare_objectives(
    mle_results: dict,
    sm_results: dict,
    dsm_results: dict,
) -> dict:
    """Compare spectral cleanliness across objectives.

    Lower KS statistic = better fit to theoretical stationary form.
    Higher effective rank = more diffuse spectrum (less structured).

    Parameters
    ----------
    mle_results, sm_results, dsm_results : dict
        Output from compute_spectral_metrics_list for each objective.

    Returns
    -------
    dict
        Comparative metrics and ordering.
    """
    objectives = ["MLE", "SM", "DSM"]
    results_list = [mle_results, sm_results, dsm_results]

    comparison = {}
    for name, res in zip(objectives, results_list):
        comparison[name] = {
            "mean_eff_rank_v1": res.get("mean_eff_rank_v1", np.nan),
            "mean_eff_rank_v2": res.get("mean_eff_rank_v2", np.nan),
            "ks_stat_theory": res.get("ks_stat_theory", np.nan),
            "mean_frobenius": res.get("mean_frobenius", np.nan),
        }

    # Determine if DSM has lower KS stat (better theory fit)
    ks_stats = {n: comparison[n]["ks_stat_theory"] for n in objectives}
    valid_ks = {k: v for k, v in ks_stats.items() if not np.isnan(v)}
    if valid_ks:
        best_fit = min(valid_ks, key=valid_ks.get)
        comparison["best_fit_objective"] = best_fit
        comparison["dsm_has_better_fit_than_mle"] = (
            ks_stats.get("DSM", np.inf) < ks_stats.get("MLE", np.inf)
        )

    return comparison


def run_experiment(seed: int = 42) -> dict:
    """Main experiment runner for Exp7.

    Parameters
    ----------
    seed : int
        Random seed.

    Returns
    -------
    dict
        Spectral comparison across MLE, SM, and DSM objectives.
    """
    set_seed(seed)

    # Simulate OU dataset
    X_train, X_val, X_test = simulate_ou_dataset(
        T=5.0, dt=0.01, D=0.5, kappa=1.0, n_traj=100, seed=seed,
    )
    n_steps, n_traj_train = X_train.shape
    dim = 1  # 1D problem
    m, n = dim, dim  # Weight matrix is (1,1)

    # Initial weight matrix (slight random perturbation from 0)
    rng = np.random.default_rng(seed)
    W0_mle = rng.normal(0, 0.1, (dim, dim))
    W0_sm = W0_mle.copy()  # Matched initialization
    W0_dsm = W0_mle.copy()

    train_kwargs = dict(
        n_epochs=300,
        lr=0.001,
        eta_noise=0.001,
        D_noise=0.5,
        save_every=30,
        seed=seed,
    )

    # Train under MLE
    dt = 0.01
    D_sim = 0.5
    mle_checkpoints, mle_losses = train_model(
        W0_mle, mle_loss, mle_grad, X_train,
        loss_kwargs={"dt": dt, "D": D_sim},
        **train_kwargs,
    )

    # Train under Score Matching
    sm_checkpoints, sm_losses = train_model(
        W0_sm, score_matching_loss, score_matching_grad, X_train,
        loss_kwargs={"dt": dt, "D": D_sim},
        **train_kwargs,
    )

    # Train under DSM
    sigma_noise_dsm = 0.1
    dsm_checkpoints, dsm_losses = train_model(
        W0_dsm,
        lambda W, X, **kw: dsm_loss(W, X, kw.get("sigma_noise", 0.1)),
        lambda W, X, **kw: dsm_grad(W, X, kw.get("sigma_noise", 0.1)),
        X_train,
        loss_kwargs={"sigma_noise": sigma_noise_dsm},
        **train_kwargs,
    )

    # For 1D (scalar) case, compute simple spectral metrics
    # Note: 1x1 matrices have trivial SVD - sigma = |W|
    # Extend to higher-dimensional setting for a more meaningful comparison
    # Use the trajectory-based weight matrices as proxies
    d_ext = 5  # Extended dimension for richer spectral comparison
    W0_ext = rng.normal(0, 0.1, (d_ext, d_ext))

    def _mle_loss_ext(W, X, **kw):
        # Treat each column of X as an independent 1D signal
        total = 0.0
        for j in range(min(d_ext, X.shape[1])):
            x_j = X[:, j:j+1]
            # Linear model: use first row of W as effective weight
            w_eff = np.array([[np.mean(W[0])]])
            total += mle_loss(w_eff, x_j, kw.get("dt", 0.01), kw.get("D", 0.5))
        return total / max(1, min(d_ext, X.shape[1]))

    def _noisy_sgd_ext(W, loss_fn, grad_fn_1d, X, n_steps_ext=300, lr=0.001,
                       eta_n=0.001, D_n=0.5, seed_=seed, loss_kw=None):
        """Evolve an extended matrix under noisy SGD with 1D gradient broadcasts."""
        rng_ = np.random.default_rng(seed_)
        noise_scale = float(np.sqrt(2.0 * eta_n * D_n))
        checkpoints = []
        kws = loss_kw if loss_kw is not None else {}
        for step in range(n_steps_ext):
            # Use 1D gradient projected to full matrix
            g1d = grad_fn_1d(np.array([[W[0, 0]]]), X, **kws)
            G = np.outer(np.ones(d_ext), np.ones(d_ext)) * g1d.flat[0] / d_ext
            noise = rng_.standard_normal(W.shape) * noise_scale
            W = W - lr * G + noise
            if step % 30 == 0:
                checkpoints.append(W.copy())
        checkpoints.append(W.copy())
        return checkpoints

    mle_ext = _noisy_sgd_ext(
        W0_ext.copy(), _mle_loss_ext, mle_grad, X_train,
        loss_kw={"dt": dt, "D": D_sim},
    )
    sm_ext = _noisy_sgd_ext(
        W0_ext.copy(), _mle_loss_ext, score_matching_grad, X_train,
        loss_kw={"dt": dt, "D": D_sim},
    )
    dsm_ext = _noisy_sgd_ext(
        W0_ext.copy(), _mle_loss_ext, dsm_grad, X_train,
        loss_kw={"sigma_noise": sigma_noise_dsm},
    )

    # Compute spectral metrics on extended matrices
    beta1, eta, D_theory = 1.0, train_kwargs["eta_noise"], D_sim
    mle_metrics = compute_spectral_metrics_list(mle_ext, d_ext, d_ext, beta1, eta, D_theory)
    sm_metrics = compute_spectral_metrics_list(sm_ext, d_ext, d_ext, beta1, eta, D_theory)
    dsm_metrics = compute_spectral_metrics_list(dsm_ext, d_ext, d_ext, beta1, eta, D_theory)

    comparison = compare_objectives(mle_metrics, sm_metrics, dsm_metrics)

    return {
        "mle_metrics": mle_metrics,
        "sm_metrics": sm_metrics,
        "dsm_metrics": dsm_metrics,
        "comparison": comparison,
        "mle_losses": mle_losses[:50],  # first 50 steps for logging
        "sm_losses": sm_losses[:50],
        "dsm_losses": dsm_losses[:50],
        "params": {
            "seed": seed,
            "dim_ext": d_ext,
            "n_epochs": train_kwargs["n_epochs"],
            "lr": train_kwargs["lr"],
        },
    }


def plot_results(results: dict, save_dir: Path) -> None:
    """Create and save all plots for Exp7.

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

    # Plot 1: Loss curves for each objective
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(results["mle_losses"], label="MLE", color="steelblue")
    ax.plot(results["sm_losses"], label="SM", color="darkorange")
    ax.plot(results["dsm_losses"], label="DSM", color="green")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title("Training Loss: MLE vs SM vs DSM", fontsize=14)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "exp7_loss_curves.png", dpi=150)
    plt.close()

    # Plot 2: Pooled singular value distributions per objective
    objectives = ["MLE", "SM", "DSM"]
    metric_keys = ["mle_metrics", "sm_metrics", "dsm_metrics"]
    colors = ["steelblue", "darkorange", "green"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, obj, key, color in zip(axes, objectives, metric_keys, colors):
        metrics = results.get(key, {})
        pooled = metrics.get("pooled_sigmas", np.array([]))
        if len(pooled) > 0:
            ax.hist(pooled, bins=20, density=True, alpha=0.7, color=color, label=obj)
        ax.set_title(f"{obj} Singular Values", fontsize=12)
        ax.set_xlabel("σ", fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
    plt.suptitle("Pooled Singular Value Distributions by Objective", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_dir / "exp7_sv_distributions.png", dpi=150)
    plt.close()

    # Plot 3: Comparative bar chart of KS statistics
    comp = results["comparison"]
    ks_vals = [comp.get(obj, {}).get("ks_stat_theory", np.nan) for obj in objectives]
    fig, ax = plt.subplots(figsize=(7, 5))
    valid_ks = [v if not np.isnan(v) else 0.0 for v in ks_vals]
    ax.bar(objectives, valid_ks, color=colors, alpha=0.7)
    ax.set_ylabel("KS Statistic vs Theory (Eq. 7)", fontsize=12)
    ax.set_title("Spectral Theory Fit by Objective (lower = better)", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_dir / "exp7_ks_stats.png", dpi=150)
    plt.close()

    # Plot 4: Effective rank comparison
    rank_v1 = [comp.get(obj, {}).get("mean_eff_rank_v1", np.nan) for obj in objectives]
    rank_v2 = [comp.get(obj, {}).get("mean_eff_rank_v2", np.nan) for obj in objectives]
    x = np.arange(len(objectives))
    fig, ax = plt.subplots(figsize=(8, 5))
    w = 0.35
    ax.bar(x - w/2, [v if not np.isnan(v) else 0 for v in rank_v1],
           w, label="Eff. Rank V1", color="steelblue", alpha=0.7)
    ax.bar(x + w/2, [v if not np.isnan(v) else 0 for v in rank_v2],
           w, label="Eff. Rank V2", color="darkorange", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(objectives)
    ax.set_ylabel("Effective Spectral Rank", fontsize=12)
    ax.set_title("Effective Spectral Rank by Objective", fontsize=14)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "exp7_effective_rank.png", dpi=150)
    plt.close()

    print(f"Exp7 plots saved to {save_dir}")


def main() -> None:
    """Run Experiment 7 and save results."""
    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Running Experiment 7: Neural Training Objective Comparison (MLE vs SM vs DSM)...")
    results = run_experiment(seed=42)

    print("\n--- Comparison Summary ---")
    for obj in ["MLE", "SM", "DSM"]:
        m_res = results["comparison"].get(obj, {})
        print(f"  {obj}: eff_rank_v1={m_res.get('mean_eff_rank_v1', 'N/A'):.3f}, "
              f"eff_rank_v2={m_res.get('mean_eff_rank_v2', 'N/A'):.3f}, "
              f"KS={m_res.get('ks_stat_theory', 'N/A')}")

    if "best_fit_objective" in results["comparison"]:
        print(f"\n  Best theory fit: {results['comparison']['best_fit_objective']}")
        print(f"  DSM fits theory better than MLE: "
              f"{results['comparison'].get('dsm_has_better_fit_than_mle', 'N/A')}")

    plot_results(results, results_dir)
    print(f"\nResults saved to {results_dir}")

    return results


if __name__ == "__main__":
    main()
