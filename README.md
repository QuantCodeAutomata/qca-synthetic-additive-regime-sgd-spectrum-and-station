# Synthetic Additive-Regime SGD Spectrum & Stationary Singular-Value Law

A Python research repository implementing seven experiments that reproduce and test
the spectral theory of noisy-SGD weight matrices described in an academic paper on
allocation matrices, singular-value SDEs, and Pareto wealth dynamics.

---

## Repository Structure

```
repo/
├── data/                  # Synthetic data generation
│   ├── generate.py        # Euler-Maruyama OU trajectories + noisy-SGD matrices
│   └── weight_matrices/   # Saved .npy checkpoints
├── src/                   # Core implementation
│   ├── simulation.py      # SDE simulation, OU drift, noisy-SGD, MLE loss/grad
│   ├── spectrum.py        # SVD helpers, effective rank, SV-SDE RHS
│   ├── theory.py          # Theoretical density (Eq.7), KS test, tax deltas
│   └── utils.py           # Sign alignment, subspace angles, plotting utilities
├── exp/                   # Experiment scripts
│   ├── exp1_sgd_spectrum.py    # Exp 1: Stationary SV law
│   ├── exp2_isotropic.py       # Exp 2: Isotropic perturbation invariance
│   ├── exp3_anisotropic.py     # Exp 3: Anisotropic distortion
│   ├── exp4_radial.py          # Exp 4: Frobenius-norm radial projection
│   ├── exp5_horizon.py         # Exp 5: Additive→multiplicative crossover
│   ├── exp6_norway_tax.py      # Exp 6: Norwegian tax application
│   └── exp7_objectives.py      # Exp 7: MLE vs SM vs DSM objectives
├── tests/                 # pytest test suite (88 tests)
│   ├── test_simulation.py
│   ├── test_spectrum.py
│   ├── test_theory.py
│   └── test_experiments.py
├── results/               # Saved plots, CSVs, and RESULTS.md
│   └── RESULTS.md
├── .gitignore
└── README.md
```

---

## Experiments

| ID  | Title                                                        |
|-----|--------------------------------------------------------------|
| 1   | Synthetic SGD Spectrum & Stationary Singular-Value Law        |
| 2   | Isotropic Perturbation Invariance                            |
| 3   | Anisotropic Perturbation Distortion                          |
| 4   | Radial Projection & Pareto Mapping                           |
| 5   | Horizon Crossover: Additive → Multiplicative Universality    |
| 6   | Norwegian Tax Application                                    |
| 7   | Neural Objective Comparison: MLE vs SM vs DSM                |

---

## Quick Start

```bash
# Install dependencies (all available in the specified environment)
pip install numpy scipy pandas matplotlib seaborn statsmodels scikit-learn

# Generate synthetic data
python data/generate.py

# Run a single experiment
python -m exp.exp1_sgd_spectrum
python -m exp.exp2_isotropic
python -m exp.exp3_anisotropic
python -m exp.exp4_radial
python -m exp.exp5_horizon
python -m exp.exp6_norway_tax
python -m exp.exp7_objectives

# Run all tests
pytest tests/ -q
```

Results and plots are saved to `results/`. See `results/RESULTS.md` for a full summary.

---

## Key Findings

- **Isotropic invariance** (Exp 2): exact to machine precision (~10⁻¹⁵).
- **Anisotropic distortion** (Exp 3): monotone in Var(δ), consistent with the paper.
- **D_eff ≈ 2ηD** (Exp 4): empirically 0.020–0.026 vs theoretical 0.020.
- **Crossover T_c** (Exp 5): ≈ 12 periods (weeks scale for daily data).
- **DSM > MLE** (Exp 7): DSM achieves marginally lower KS distance to the theoretical density.
- **Documented paper inconsistencies**: two effective-rank definitions, two variance values
  for the Norwegian tax example, and incompatibility between exponential SV damping and
  Pareto radial behavior.

---

## Data

No external financial data is required. All datasets are generated synthetically from
Ornstein–Uhlenbeck stochastic differential equations and noisy-SGD matrix dynamics.
For experiment 6, synthetic holdings matrices are used to approximate the Norwegian
wealth-register application; real microdata are not included.
