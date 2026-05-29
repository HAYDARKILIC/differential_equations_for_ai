# Differential Equations for AI

A research-grade masterclass on the mathematics of differential equations and their
role in modern machine learning, built from first principles. No high-level black-box
solvers are taken on faith: every numerical integrator, adjoint sensitivity routine,
and physics-informed loss is derived on paper and then reconstructed in code, first in
pure NumPy and later in JAX where automatic differentiation is essential.

The course is the connective tissue between classical applied mathematics and
contemporary deep learning. It treats residual networks as discretized dynamical
systems, diffusion generative models as stochastic differential equations, and
backpropagation as an instance of the adjoint method from optimal control. By the end,
a reader who has worked through the notebooks should be able to read a Neural ODE or
PINN paper and reproduce its central experiment from scratch.

## Prerequisites

The material assumes mathematical maturity at the level of a strong upper-undergraduate
or early-graduate student: multivariable calculus, linear algebra (eigendecomposition,
matrix exponentials), and a working knowledge of Python and NumPy. Exposure to neural
network training (the forward/backward pass, gradient descent) is helpful for the second
half but is reintroduced from the dynamical-systems viewpoint where needed.

## Course structure

The course spans eight weeks, organized into three parts.

**Part I — Classical foundations (Weeks 1–3).** Ordinary differential equations, phase-space
geometry, numerical integration from Euler to adaptive Runge–Kutta, stiffness, and the
stability theory (eigenvalues, matrix exponentials, Lyapunov functions) that governs both
physical systems and the training dynamics of learning algorithms.

**Part II — The ML/DE intersection (Weeks 4–6).** Neural ordinary differential equations and
the adjoint method, physics-informed neural networks, and the stochastic differential
equation formulation underlying score-based and diffusion generative models.

**Part III — Advanced topics (Weeks 7–8).** Optimal control, the Pontryagin maximum principle
and the Hamilton–Jacobi–Bellman equation as a lens on backpropagation, and neural operators
(FNO, DeepONet) that learn maps between function spaces, culminating in an end-to-end project.

## Notebooks

| Week | Notebook | Topic |
|------|----------|-------|
| 1 | `01_intro_odes_phase_portraits.ipynb` | ODEs, existence/uniqueness, phase portraits, Euler from scratch |
| 2 | `02_numerical_solvers_rk_adaptive.ipynb` | Runge–Kutta family, error control, stiffness, implicit methods |
| 3 | `03_linear_systems_stability_lyapunov.ipynb` | Eigen-analysis, matrix exponential, Lyapunov stability, linearization |
| 4 | `04_neural_odes_adjoint.ipynb` | ResNet → Neural ODE, the adjoint method, training continuous-depth models |
| 5 | `05_physics_informed_neural_networks.ipynb` | PINNs, PDE residual losses, heat and Burgers equations |
| 6 | `06_sdes_diffusion_generative_models.ipynb` | SDEs, Fokker–Planck, score matching, the mathematics behind DDPM |
| 7 | `07_optimal_control_pontryagin.ipynb` | HJB equation, Pontryagin's principle, backprop as adjoint control |
| 8 | `08_neural_operators_capstone.ipynb` | Fourier Neural Operators, DeepONet, end-to-end capstone project |

Each notebook is self-contained: it states the theory with full derivations, implements
the method from scratch, validates the implementation against analytical solutions or a
reference solver, and closes with graded exercises (solutions provided separately in
collapsed cells or as guided prompts).

## Tooling

Parts I and the validation portions of Part II use **NumPy** and **Matplotlib** only, so the
reader sees every floating-point operation. Where reverse-mode automatic differentiation is
genuinely required — the adjoint method, PINN residuals, score networks — the course switches
to **JAX**, which exposes `grad`, `jacobian`, and `vjp` directly and integrates cleanly with
`diffrax` for differentiable ODE/SDE solvers.

## Getting started

```bash
git clone <repository-url>
cd differential_equations_for_ai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Open the notebooks in order; later weeks build on utilities and intuitions established earlier.

## License

Released for educational use. See repository settings for the applicable license.
