# Project: SDE / Noisy-SGD Spectral Analysis

## Layout

```
src/               Python package (importable as `src.*`)
  __init__.py      empty
  simulation.py    Euler-Maruyama SDE, OU drift, noisy-SGD, MLE loss/grad
  spectrum.py      SVD helpers, effective rank, singular-value SDE RHS
  theory.py        Theoretical density (Eq.7), KS test, Pareto exponents,
                   weight distortion, Norwegian tax delta
  utils.py         Sign alignment, subspace angles, Wasserstein, plotting,
                   skewness/kurtosis
data/
  __init__.py      empty
  generate.py      Synthetic OU CSV + noisy-SGD .npy matrix generators;
                   run with `python data/generate.py`
  ou_trajectories.csv         generated on first run
  weight_matrices/W_*.npy     generated on first run
```

## Key conventions

- `euler_maruyama` returns shape **(n_steps, dim)** where `n_steps = int(T/dt)`.
  The initial state `x0` is the first row; the trajectory does NOT include a
  final "step+1" row.
- `compute_mle_loss` / `compute_mle_grad` expect `x_traj` shape **(n, dim)** and
  use `x_traj[:-1]` (x_t) and `x_traj[1:]` (x_{t+1}).  Total time is
  `T_total = (n-1)*dt`.
- `compute_svd` calls `scipy.linalg.svd(full_matrices=True)` and enforces
  descending sigma order; the reconstruction `W ≈ U[:,:r]@diag(sigma)@Vt[:r,:]`
  is asserted within 1e-10.
- `theoretical_sv_density` / `ks_test_sv_density`: the theoretical CDF is
  `scipy.special.gammainc((a+1)/2, b*s**2)` with `a=(m-n+1)/2`,
  `b=beta1/(4*eta*D)`.  The KS CDF function must accept arrays (not just scalars).
- `fit_sv_density` uses the analytical MLE solution:
  `b_hat = N*(a+1) / (2*sum(sigma^2))`.
- `generate_weight_matrix_dataset` uses a Frobenius-regularisation gradient
  `grad_L(W) = (beta1/2)*W` so the stationary chain explores a matrix-variate
  Gaussian; `beta1` controls the curvature.
- Matplotlib backend is forced to `Agg` in `utils.py` for headless environments;
  all plot functions accept an optional `save_path`.

## Dependencies

numpy, scipy, pandas, matplotlib — all standard; no extra installs required.

## Experiment scripts (`exp/`)

All experiments use synthetic data only (no external data files required).
Each file is self-contained and runnable as `python exp/expN_*.py`.

| File | Experiment |
|------|------------|
| `exp/__init__.py` | Empty package marker |
| `exp/exp1_sgd_spectrum.py` | Stationary SV density: pool SVs from noisy-SGD trajectories, fit Eq 7 via `fit_sv_density`, validate with KS test and Q-Q plot |
| `exp/exp2_isotropic.py` | Isotropic invariance: verify `W_post = √k·W_pre` preserves singular vectors, effective rank, row-directions (Eq 29-30) |
| `exp/exp3_anisotropic.py` | Anisotropic distortion: column-wise scaling `W[:,i] *= (1−h·δ[i])`, measure spectral/weight distortion vs Var(δ), test first-order prediction Δw* = −(1/γ)·V_cov⁻¹·(δ−δ̄·1) |
| `exp/exp4_radial.py` | Radial projection: track x_t = ‖W_t‖_F, estimate radial diffusion D_eff and drift, Hill tail-exponent estimates, single-factor (n=1) and large-N scaling tests |

### Key calling conventions for experiment scripts

- `generate_trajectories(m, n, eta, D, beta1, n_steps, n_seeds, seed)` → list of
  `n_seeds` trajectories; each trajectory is a list / array of `(m, n)` W matrices.
- `noisy_sgd_matrix(m, n, eta, D, beta1, n_steps, seed)` → list/array of `n_steps`
  W matrices (indexable, 0-based; index 0 = initial state per euler_maruyama convention).
- `compute_mle_loss(x_traj)` / `compute_mle_grad(x_traj)`: pass shape `(n_steps, m*n)`
  (flattened W matrices), **not** a single matrix.  Use a window slice around the
  evaluation point (at least 2 consecutive steps).
- `svd_trajectory(W_list)` → list of 1-D SV arrays, one per matrix.
- `pool_singular_values(sv_traj)` → 1-D concatenated array of all SVs.
- Results of each `run_experiment()` are plain dicts; `plot_results(results, save_dir)`
  saves figures to `results/expN/`.

## Running

```bash
cd /workspace/project
python data/generate.py          # produces CSV and .npy files
python -c "from src.simulation import *; print('OK')"
python exp/exp1_sgd_spectrum.py
python exp/exp2_isotropic.py
python exp/exp3_anisotropic.py
python exp/exp4_radial.py
```
