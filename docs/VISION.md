# cuMOT — Vision

A small, low-level project: GPU-native solvers for discrete martingale optimal transport (MOT), written directly as CUDA C++ kernels (cuMOT) and as Triton kernels, sharing one mathematical spec. No PyTorch prototype stage.

## Problem (M0–M3 scope)
One period, two marginals, 1D: `max/min <c, pi>` s.t. `pi 1 = mu`, `pi^T 1 = nu`, `sum_j pi_ij (y_j - x_i) = 0` for all i, with mu ≤_cx nu. Entropic version with parameter eps. Sizes N = 1e3 … 1e5 (and beyond if it fits).

## Key idea
State is three vectors (phi, psi, h); `log pi_ij = phi_i + psi_j + h_i (y_j - x_i) - c(x_i, y_j)/eps` is recomputed in registers, never stored. Four kernels cover every solver: (K1) fused online row/column log-sum-exp; (K2) fused row moments Σw, Σw(y−x), Σw(y−x)² for row-wise Newton on h; (K3) min-plus c-transform for certified duals; (K4) residual/KKT reductions.

## Solvers
SISTA (Sinkhorn + gradient step on h; Bifronte–Ley–Sylvestre, arXiv 2610.26504) · Newton-SISTA (exact row-wise h update) · BDRS-MOT (Bregman Douglas–Rachford, after Xu–Ma, arXiv 2610.04715) · LP reference (HiGHS, cuPDLP if available).

## Certification
Given cost-unit hedges (A, H) (from a solver: A = eps·phi, H = eps·h), the column min-transform B⁻(y) = min_x [c − A(x) − H(x)(y − x)] gives an exactly feasible sub-hedging dual and a lower bound L ≤ min-MOT; the max-transform B⁺(y) = max_x [c − A(x) − H(x)(y − x)] gives a super-hedging dual and an upper bound U ≥ max-MOT. A tight U needs its own solve with cost −c (then A = −eps·phi, H = −eps·h). For an exact entropic optimizer the gap is at most eps·log(1/min mu). Bounds are computed in fp64; a formal certificate needs outward-rounded (interval) evaluation. Details: docs/research/certification.md.

## Milestones
- **M0** charter, Mentor research notes (spec/ ready), NumPy fp64 reference + HiGHS LP oracle, CPU CI.
- **M1** CUDA K1 + K4, SISTA on GPU, matches reference on analytic/LP cases.
- **M2** Triton backend (same tests), K2 Newton-SISTA, K3 certification.
- **M3** BDRS-MOT, Colab benchmarks (CUDA vs Triton vs CPU vs LP; size × eps), short technical report.
After M3 the Scientist decides whether to continue (multi-period / structured MOT). Do not plan beyond M3 unasked.

## Guardrails
Small and finishable; one spec, two backends; every numerical claim has an fp64 oracle; certified bounds over speed claims; Colab only for GPU; no new spending.
