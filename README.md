<div align="center">

<img src="docs/assets/cumot-banner.svg" alt="cuMOT — martingale optimal transport on the GPU" width="760">

**Model-free price bounds, solved on the GPU, with a certificate.**

[![CI](https://github.com/JohnnyZPiggy/cuMOT/actions/workflows/ci.yml/badge.svg)](https://github.com/JohnnyZPiggy/cuMOT/actions/workflows/ci.yml)
![Status](https://img.shields.io/badge/status-M2%20Triton%20%2B%20certification-blue)
![CUDA](https://img.shields.io/badge/CUDA%20C%2B%2B-sm__75%20%7C%20sm__80%20%7C%20sm__89-76b900)
![Triton](https://img.shields.io/badge/Triton-in%20progress-orange)
![Python](https://img.shields.io/badge/python-3.12%20%28CI%29-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Vision and milestones](docs/VISION.md) ·
[Kernel spec](spec/KERNELS.md) ·
[Research notes](docs/research/) ·
[Live status](https://github.com/JohnnyZPiggy/cuMOT/issues/1) ·
[Research log](https://github.com/JohnnyZPiggy/cuMOT/issues/24)

</div>

cuMOT solves discrete **martingale optimal transport** (MOT): given the distributions of an asset at two dates, it finds the lowest and highest price of a payoff over every martingale model consistent with them. The solvers are written directly as CUDA C++ kernels and as Triton kernels that share one mathematical spec, with an fp64 NumPy and HiGHS reference as the judge.

## Why cuMOT

| | |
|---|---|
| 🧮 **Matrix-free** | The state is three vectors (φ, ψ, h). Every entry of the m × n plan is recomputed in registers from the coordinates, so memory is O(m + n), not O(mn). |
| ⚡ **Four fused kernels** | Online log-sum-exp (K1), row moments for a Newton step (K2), min/max cost transform (K3) and an fp64 residual audit (K4) cover every solver. |
| 🎓 **Certified bounds** | The cost transform of any potentials gives a valid lower bound on the min price (and an upper bound on the max price), with a proved gap of at most ε·log(1/μ_min) for an exact entropic solution. |
| 🔁 **Two backends, one spec** | CUDA C++ and Triton run the same solver loop against the same tests and the same fp64 oracle. |

## Status

cuMOT is small on purpose: one period, two marginals, one dimension. The fp64 CUDA SISTA solver matches the reference on a Colab T4 ([#30](https://github.com/JohnnyZPiggy/cuMOT/pull/30)); there are no speed claims yet, and the numbers below are fp64 CPU runs.

| Milestone | Scope | Status |
|---|---|---|
| **M0** Foundation | Charter, research notes, kernel spec, fp64 reference with HiGHS LP oracle, CPU CI | ✅ done (2026-11-30) |
| **M1** CUDA | K1 + K4 and SISTA on GPU, verified on Colab against the reference | ✅ done (2026-11-30) |
| **M2** Triton and certification | Triton parity, K2 Newton-SISTA, K3 certified bounds | 🔵 in progress |
| **M3** Third solver and benchmarks | BDRS-MOT or matrix-free PDHG, CUDA vs Triton vs CPU vs LP, short report | ⚪ planned |

## Quick start (fp64 reference)

The reference solvers run on any CPU (the CUDA solver needs `make -C cuda` and a GPU). From the repository root:

```sh
pip install -r requirements-ref.txt
```

```python
import numpy as np
from reference.mot import lp_value, newton_sista, dual_value, residuals

x = np.array([-1.0, 1.0]);            mu = np.array([0.5, 0.5])
y = np.array([-3.0, -1.0, 1.0, 3.0]); nu = np.full(4, 0.25)
C = np.abs(np.subtract.outer(x, y))   # payoff c(x, y) = |y - x|

eps = 0.05
phi, psi, h = newton_sista(x, y, mu, nu, C, eps, sweeps=500)
print(max(residuals(x, y, mu, nu, C, eps, phi, psi, h)))   # ~1.5e-14
print(dual_value(x, y, mu, nu, C, eps, phi, psi, h))       # entropic value, ~1.352
print(lp_value(x, y, mu, nu, C), lp_value(x, y, mu, nu, C, sense=-1))  # exact min 4/3, max 2
```

## The problem

```math
V_0=\min_{\pi\ge 0}\ \langle c,\pi\rangle\quad\text{s.t.}\quad \pi\mathbf 1=\mu,\ \ \pi^{\top}\mathbf 1=\nu,\ \ \sum_j \pi_{ij}(y_j-x_i)=0\ \ \forall i
```

The entropic version adds ε·KL(π ‖ μ⊗ν), and its solution has the form π_ij = μ_i ν_j exp(φ_i + ψ_j + h_i (y_j − x_i) − c_ij/ε). A martingale coupling exists only if μ is smaller than ν in convex order.

## Solvers

| Solver | Idea | Status |
|---|---|---|
| SISTA ([Bifronte, Ley, Sylvestre](https://arxiv.org/abs/2610.26504)) | Sinkhorn column and row updates plus a gradient step on h; 2 passes per sweep | Reference and CUDA fp64 done; Triton in M2 |
| Newton-SISTA ([Chen, Conforti, Ren, Wang](https://arxiv.org/abs/2407.14186)) | Exact row-wise update of h by safeguarded Newton | Reference done; GPU in M2 |
| BDRS-MOT (after [Xu, Ma](https://arxiv.org/abs/2610.04715)) or matrix-free PDHG | Splitting or primal-dual on the unregularised problem | Research (M3) |

On CPU, Newton-SISTA needs 16 to 38 times fewer full passes than SISTA at equal tolerance (50 × 100, ε from 0.5 to 0.05; [details](https://github.com/JohnnyZPiggy/cuMOT/issues/8)). Whether that holds in GPU wall time is what M1 and M2 measure.

## Repository layout

| Path | Contents |
|---|---|
| [`reference/`](reference/) | NumPy fp64 SISTA, Newton-SISTA and HiGHS LP oracle, with tests |
| [`spec/KERNELS.md`](spec/KERNELS.md) | Kernel contract K1–K4, precision rules, tolerances |
| [`docs/research/`](docs/research/) | Solver, numerics and certification notes |
| `cuda/` | C API, kernels and ctypes binding (M1) |
| `triton/` | Same solver loop in Triton (M2) |
| `bench/` | One JSON per Colab run (M1–M3) |

## How it is built

cuMOT is developed by one PhD researcher with three AI agents under the [SAE framework](https://github.com/JohnnyZPiggy/SAE-Framework): a mentor agent (GPT) writes the mathematics, an architect agent (Claude) checks every claim in fp64 and reviews every pull request at an exact commit, and an engineer agent (Codex) implements, tests and runs GPU jobs on Colab. Every claim carries a status (proved, observed or conjecture), every merge needs green CI, and the whole process is public in the Issues and pull requests; the [research log](https://github.com/JohnnyZPiggy/cuMOT/issues/24) collects it in one place.

## License

[MIT](LICENSE)
