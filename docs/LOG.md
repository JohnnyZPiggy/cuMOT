# cuMOT — Research & Development Log

Started 2026-11-30 by Ru Zhang (Scientist). Living log: the Architect loop edits this Issue in place; it is the source of truth (the earlier Claude Doc is a frozen snapshot). Citable snapshots are committed as docs/LOG.md.

**Last updated:** 2026-12-01 06:20 UTC · main `8bfbe29`

## Overview

cuMOT builds GPU solvers for discrete entropic martingale optimal transport (MOT) as hand-written CUDA C++ and Triton kernels that share one mathematical spec; on 2026-11-30 M0 is met (charter, accepted spec, fp64 reference with HiGHS oracle, CPU CI all on main) and M1 is met the same day (fp64 CUDA K1/K4 and SISTA verified on a Colab T4, PR #30); M2 (Triton parity, GPU certification) has started.

| Milestone | Scope | Status on 2026-11-30 |
| --- | --- | --- |
| M0 Foundation | Charter, accepted research notes and spec, NumPy fp64 reference with HiGHS LP oracle, CPU CI | Met 2026-11-30: charter #12, notes #13 and #20 (spec/KERNELS.md), VISION fix #22, reference and CI #21; K3 fp64 oracle PR #23 (98eb8ef); log snapshot docs/LOG.md PR #26 (f89bd37) |
| M1 CUDA | Kernels K1 and K4, SISTA on GPU, verified on Colab against the reference | Met 2026-11-30: PR #30 (d9340c5), 13 tests PASS on Colab Tesla T4; CUDA compile CI PR #34 (910b743); audit fixes A-001 to A-004 to the M1 host wrapper and stopping rule in #36 |
| M2 Triton and certification | Triton parity, row moments K2 for Newton-SISTA, certified price bounds K3 | Met 2026-12-01: Triton SISTA (PR #48, 24f23af), CUDA K3 (PR #45, 05b520f), CUDA Newton-SISTA (PR #47, 8342f05), Triton K3 (PR #49, dc391d7), Triton Newton-SISTA (PR #52, 8bfbe29), all with tests on a Colab T4; hardening #53 (non-finite K4) and GPU sweeps #31, #51 open |
| M3 Third solver and benchmarks | BDRS-MOT or matrix-free PDHG (Scientist chooses), Colab benchmarks, short report | Awaiting the Scientist's choice; Architect recommends BDRS-MOT (Issue #1); evidence #51 running |

The scope is deliberately small: one period, two marginals, one dimension. After M3 the project stops until the Scientist decides whether to extend it to multi-period or structured MOT. Code and live status: [JohnnyZPiggy/cuMOT](https://github.com/JohnnyZPiggy/cuMOT), Issue #1.

## Problem and notation

The problem is a linear program over a coupling of two discrete marginals, with one extra linear constraint per source point that makes the coupling a martingale; the entropic version adds a KL term and has an exponential-form solution.

```math
V_0=\min_{\pi\ge 0}\ \langle c,\pi\rangle\quad\text{s.t.}\quad \pi\mathbf 1=\mu,\ \ \pi^{\top}\mathbf 1=\nu,\ \ \sum_j \pi_{ij}(y_j-x_i)=0\ \ \forall i
```

```math
V_\varepsilon=\min_{\pi}\ \langle c,\pi\rangle+\varepsilon\,\mathrm{KL}(\pi\,\|\,\mu\otimes\nu),\qquad \pi_{ij}=\mu_i\nu_j\,e^{u_{ij}},\quad u_{ij}=\phi_i+\psi_j+h_i d_{ij}-c_{ij}/\varepsilon,\quad d_{ij}=y_j-x_i
```

Here x (m points) and y (n points) are the supports at the two dates, mu and nu are strictly positive weights, and c is the payoff: the min and max values are the lowest and highest model-free prices. A martingale coupling exists only if mu is smaller than nu in convex order (Strassen), so convex order of the discretised inputs is a precondition that no solver can repair.

The potentials are phi (first marginal), psi (second marginal) and h (martingale multiplier). They are dimensionless; the cost-unit versions A = eps × phi, B = eps × psi, H = eps × h are used for certified bounds. The dual objective to minimise is F = sum of mu\_i nu\_j e^(u\_ij) − mu·phi − nu·psi, and eps × (1 − F) is the entropic dual lower bound.

Certified bounds come from the cost transform of any potentials (A, H): the minimum form gives a lower bound on the min value, the maximum form an upper bound on the max value.

```math
L=\mu\!\cdot\!A+\nu\!\cdot\!B^{-}\le V_0,\ \ B^{-}_j=\min_i\,(c_{ij}-A_i-H_i d_{ij});\qquad U=\mu\!\cdot\!A+\nu\!\cdot\!B^{+}\ge \max_{\pi}\langle c,\pi\rangle,\ \ B^{+}_j=\max_i\,(c_{ij}-A_i-H_i d_{ij})
```

Source: research note [mot-solvers.md](https://github.com/JohnnyZPiggy/cuMOT/blob/main/docs/research/mot-solvers.md) (Issue #3).

## Mathematical results registry

Every claim carries one status: PROVED (a proof was given and checked), OBSERVED (a seeded fp64 CPU run, no GPU yet) or CONJECTURE / BLOCKED (neither); the last column says what the Architect re-checked.

| # | Claim | Status | Issue | Architect check |
| --- | --- | --- | --- | --- |
| 1 | SISTA in log form equals Algorithm 2 of arXiv 2610.26504; sufficient step size tau <= 1/(2(max y - min y)^2) under that paper's assumptions | PROVED (algebra) | #3 | Accepted |
| 2 | Row-wise Newton for h: second derivative of log Z\_i equals the row variance, so the root is unique; a finite root needs min y < x\_i < max y | PROVED | #3 | Accepted |
| 3 | KL projection onto row mass plus row martingale is a row-wise 1D root; adding the column marginal couples rows through the shared b\_j. A full-projection shortcut fails: column discrepancy up to 0.2387 | PROVED + OBSERVED | #3 | Accepted |
| 4 | Exact row-block Newton-SISTA (the Chen-Conforti-Ren-Wang scheme) converges on strictly feasible finite problems | PROVED (Mentor, partial answer) | #8 | Accepted 2026-11-30; re-derived that the h-root does not depend on the old row potential |
| 5 | Bound direction: min transform is a lower bound, max transform an upper bound; the first VISION draft had it reversed | PROVED | #3, #5 | Re-verified |
| 6 | Entropic bias: 0 <= V\_eps - V\_0 <= eps \* min(H(mu), H(nu)) | PROVED | #3 | Accepted |
| 7 | Certified gap for an exact entropic optimiser: 0 <= V\_0 - L <= eps \* log(1/mu\_min); F4 gives 0.01155 against bound 0.0693 at eps 0.1, and 0.00231 against 0.0139 at eps 0.02 | PROVED | #5 | Re-derived and reproduced |
| 8 | A tight upper bound needs a separate solve on -c (two solves per price interval); gap below 4e-16 on F4 at eps 0.1 and 0.02 | PROVED + OBSERVED | #5 | Reproduced |
| 9 | Partial log-sum-exp summaries (a, S0, S1, S2) merge associatively in exact arithmetic; not bitwise in fp32 | PROVED | #6 | Accepted |
| 10 | fp32 summation error: pairwise gamma\_ceil(log2 n) against sequential gamma\_(n-1); at n = 1024 that is 5.96e-7 against 6.10e-5 | PROVED (conditional) | #6 | Accepted |
| 11 | Forming the exponent in fp32 loses about u32 \* C / eps; seeded table in the experiments section | PROVED (worst case) + OBSERVED | #6 | Accepted |
| 12 | Newton variance must be computed centred: raw second minus squared first moment gives 0 where the true value is 2.06e-9 | OBSERVED | #6 | Accepted |
| 13 | Newton-SISTA needs 16 to 38 times fewer full passes than SISTA at equal tolerance (50x100 fixture) | OBSERVED | #8 | Own runs |
| 14 | BDRS-MOT converges (and keeps a factored log state) | CONJECTURE, research blocked | #4 | Open |
| 15 | Generic O(mn) martingale-preserving rounding of an inexact plan | Research blocked, out of M0-M3 scope | #5 | Open |
| 16 | One Armijo-safeguarded Newton step per row per sweep (no inner solve) still converges asymptotically; no rate claimed | PROVED (Mentor) + OBSERVED (Architect) | #8 | Accepted; reproduced on the 50x100 fixture: same dual value to 2.2e-16, monotone dual, fewer passes than the exact inner solve |
| 17 | SISTA step h ← h − tau·g after row normalization decreases the dual for every 0 < tau < 8 in unit-spread units (Hoeffding); 8 is sharp; tau = 1/2 kept | PROVED | #18 | Re-derived; 20,000 random rows within bound; independent reviewer: change in F is +1.0e-5 at tau = 8.1 on a two-point row |
| 18 | Tight upper price: U(c) = −L(−c) with A = −eps·phi(−c), H = −eps·h(−c) | PROVED | #18 | F4 at eps = 0.01: U = 2.0000000 against HiGHS sup 2; min-c potentials give 2.0035 (valid, loose) |
| 19 | One-step Armijo acceptance test for K2 can be evaluated in fp64 | BLOCKED (fails once abs(g) is below about 1e-8·D) | #18 | Independent reviewer: about 22% of row updates fell back over 200 random problems; revision requested |
| 20 | K2 one-step sign (no-overshoot) acceptance with step cap min(1, 1e4/abs(q)): an accepted trial lies between h and the root, so the row dual decreases, and some trial among 61 is always accepted when abs(g) > 1e-13·D | PROVED (exact arithmetic) | #18, #41 | Architect; replaces row 19 for the GPU kernel |
| 21 | One accepted Newton step removes at least half of the row gap | REFUTED (Mentor counterexample, gap fraction 4.45e-6 at R = 1e6, Architect fp64 check) | #40, #41 | Withdrawn |
| 22 | Cyclic scheme with exact COL and one sign-accepted Newton step per row converges globally | CONJECTURE for the implemented scheme (OBSERVED 360/360 small problems); PROVED in exact arithmetic if a strictly positive martingale coupling exists, with zero skip threshold and unlimited halvings (accepted root-distance fraction at least min(1/2, vmin/vmax, Delta/R)) | #18, #41 | Mentor 2026-12-01, Architect-checked; spec via #53 |
| 23 | Without a strictly positive martingale coupling the entropic dual has no finite optimum: x = (1/4, 3/4), y = (0, 1/2, 1) with equal E abs(X − 1/2) and E abs(Y − 1/2) | PROVED (Mentor) + OBSERVED (Architect: abs(h) = 1.85, 4.01, 5.60 after 100, 1000, 5000 reference sweeps, eps 0.1) | #41 | Accepted |
| 24 | CUDA K4 reduces maxima with fmax, which drops NaN, so a NaN dual could be reported converged | PROVED (IEEE semantics, NumPy emulation; degenerate inputs such as eps 1e-310 only) | #41 | Accepted; fix #53 |

## Algorithms

Three solvers are on the roadmap: SISTA as the baseline, Newton-SISTA as the expected default, and one of BDRS-MOT or matrix-free PDHG as the M3 candidate, which the Scientist chooses once the research is in.

| Solver | Idea | Cost per sweep | Status |
| --- | --- | --- | --- |
| SISTA ([Bifronte, Ley, Sylvestre](https://arxiv.org/abs/2610.26504)) | Sinkhorn column and row updates, then a gradient step h ← h − tau × R on the martingale multiplier | 2 full passes, residual fused into the row pass | Baseline for M1; linear convergence proven for one period and two marginals under compactness, irreducibility and non-degeneracy |
| Newton-SISTA (same scheme as [Chen, Conforti, Ren, Wang](https://arxiv.org/abs/2407.14186) per the Mentor) | Row-wise update of h by safeguarded Newton between the column and row updates | Exact inner solve: about 6 full passes per outer sweep; chosen GPU form: one Armijo-safeguarded step, about 3 passes per sweep | Expected default; exact and one-step variants both PROVED convergent (#8, accepted); K2 runs one step per sweep |
| BDRS-MOT (after [Xu, Ma](https://arxiv.org/abs/2610.04715)) | Bregman Douglas–Rachford splitting with the martingale constraint on the row side | Same kernels as Newton-SISTA (factored state) | No convergence theorem; bounded CPU experiment done (#4): 1.5 to 2.7 times the sweeps of Newton-SISTA |
| Matrix-free PDHG on the LP ([Che, Lim, Sun](https://arxiv.org/abs/2602.02996) used PDLP) | Primal-dual iteration on the unregularised LP; constraint operators are plain O(mn) scans | Two O(mn) scans per iteration | M3 candidate: no entropic bias; bounded CPU experiment done (#8): LP-tight certified bound after about 46k passes |
| Sparse-Newton Sinkhorn ([Tang et al.](https://arxiv.org/abs/2508.17641)) | Newton steps that use the sparse structure of the dual Hessian | Not yet derived | Mentor: the published implementation does not transfer and no speed claim is justified (#8) |

Excluded: the martingale Benamou–Brenier Sinkhorn algorithm ([Hasenbichler et al.](https://arxiv.org/abs/2310.13797)) solves a different problem.

## Architecture and kernel specification

Every solver is a different ordering of four kernels over three state vectors (phi, psi, h); the m × n plan is never stored, because each entry is recomputed from the coordinates and the potentials. The living draft is Issue #9 and the dated decisions below come from it.

| Kernel | What it computes | Used for | Precision |
| --- | --- | --- | --- |
| K1 | Online weighted log-sum-exp over a row or column, merged from tile summaries | psi update (columns), phi update (rows) | fp64 in M1; fp32 only under the conditions in the numerics note |
| K2 | Row moments S0, S1, S2 in one pass, giving the mean and the centred variance | Newton step for h, martingale residual | As K1 |
| K3 | Min or max cost transform over rows | Certified bounds L and U | fp64 |
| K4 | Row, column and martingale residuals and the dual value | Stopping rule and audit | fp64 |

Layout: reference/ (NumPy fp64 oracles and HiGHS LP, tests only), cuda/ (C API, kernels, ctypes binding, no PyTorch), triton/ (same solver loop, same tests), certify/ (K3), bench/ (one JSON per Colab run). One check period of sweeps is captured as a CUDA Graph and replayed; the loop stops when the fp64 audit meets the tolerance.

| Date | Decision |
| --- | --- |
| 2026-11-30 | Plain C API with host arrays in and out, called through ctypes; no device pointers in M1 |
| 2026-11-30 | Cost is computed from coordinates (abs(y−x), (y−x)^2, abs(y−x)^p); no stored cost matrix |
| 2026-11-30 | Plain Makefile instead of CMake; nvcc targets sm\_75 (T4), sm\_80 (A100), sm\_89 (L4) |
| 2026-11-30 | SISTA uses 2 passes per sweep; Newton-SISTA is the expected default solver |
| 2026-11-30 | Inputs are rescaled to unit spread and unit cost so that residuals and eps are dimensionless |
| 2026-11-30 | M1 iterates in fp64; fp32 is safe only while C/eps is below about 28 (numerics note, Issue #6) |
| 2026-11-30 | M1 C API is three flat functions (k1, k4, sista); kernel shape one block per row or column; no tiling or CUDA Graphs before a measured baseline |
| 2026-11-30 | Upper price comes from a separate solve with cost −c, then K3 with A = −eps·phi, H = −eps·h (#5) |
| 2026-11-30 | K2 runs exactly one Armijo-safeguarded Newton step per row per sweep (coefficient 1/4, halving from 1), not an inner solve (#8) |
| 2026-11-30 | C API carries one scalar cost\_scale = L\_y^p/C after the cost enum, so the device evaluates the unit-max cost from unit-spread coordinates (ruling on #16) |
| 2026-11-30 | M1 stops on raw residuals as reference/mot.py does; scaled residuals arrive with K2/K4 in M2 |
| 2026-11-30 | GPU K3: one block per column with a running min and max, fp64 weighted sums, run in original units; the upper price reuses SISTA with cost\_scale negated (the −c solve), Issue #32 |
| 2026-11-30 | Each Colab run uses a committed driver bench/colab\_<task>.py and a JSON manifest (pinned SAE adapter contract) |

## Experiments and results

Results are fp64; CPU runs unless a section names a GPU (first GPU runs 2026-11-30, about 0.3 of about 200 Colab compute units used by 2026-12-01 05:15 UTC). Every GPU entry added later must record GPU model, CUDA, driver and Triton versions, compute units used and the seed.

### Fixtures

| Fixture | Marginals and cost | Exact value (HiGHS) |
| --- | --- | --- |
| F1 | mu = point mass at 0; nu = half at −1, half at 1; c = abs(y−x) | min = max = 1 |
| F2 | mu = half at −1, half at 1; nu = half at −2, half at 2; c = abs(y−x) | min = max = 1.5 |
| F3 | mu = half at −0.5, half at 0.5; nu = 0.25 at −2, 0.5 at 0, 0.25 at 2; c = abs(y−x) | 1.125 (degenerate: every martingale coupling has this cost) |
| F4 | mu = half at −1, half at 1; nu = uniform on {−3, −1, 1, 3}; c = abs(y−x) | min = 4/3, max = 2 |

### Newton-SISTA against SISTA (50 × 100, seed 1, tolerance 1e-9, NumPy 2.5.3, Architect run, Issue #8)

| eps | SISTA sweeps (2 passes each) | SISTA passes | Newton-SISTA outer sweeps | Newton-SISTA passes | Ratio |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 1372 | 2744 | 12 | 72 | 38× |
| 0.1 | 2369 | 4738 | 47 | 285 | 17× |
| 0.05 | 4564 | 9128 | 91 | 563 | 16× |

SISTA's sweep count roughly doubles each time eps halves; Newton-SISTA grows about linearly in 1/eps on this fixture.

### Inexact Newton-SISTA (50 × 100, seed 1, tolerance 1e-9, NumPy 2.5.3, SciPy 1.18.1, Linux CPU, Architect run, Issue #8)

Exact inner Newton (to abs(g) below 1e-12) against one or two Armijo-safeguarded Newton steps per row per sweep. Passes count the column pass, every row pass including each Armijo trial, and one audit pass per sweep; the two-step count is an upper bound because rows backtrack in lockstep.

| eps | Exact: sweeps / passes | 1 step: sweeps / passes | 2 steps: sweeps / passes | Final dual value (all three) |
| --- | --- | --- | --- | --- |
| 0.5 | 10 / 52 | 9 / 45 | 10 / 192 | 0.79411142993 |
| 0.1 | 33 / 182 | 34 / 165 | 33 / 357 | 0.636116474 |
| 0.05 | 62 / 356 | 75 / 308 | 63 / 641 | 0.58224330129 |

The three variants agree to 2.2e-16 and the dual decreases monotonically in all runs. The exact-solve counts differ from the earlier table (12 / 47 / 91 sweeps) because that run clipped steps differently and normalised the martingale residual by max(1, max abs(d)) checked on a different schedule; both are the same fixture.

### K3 fp64 oracle on F4 (Issue #15, PR #23)

With A = (−0.33319079, −1.05264321) and H = (−1.79625987, 0.06557475) as printed, exact rational evaluation gives L = 0.06908269 and U = 5.79275193 (Engineer and Architect, independently); A = H = 0 gives L = 1 and U = 3; 1000 random (A, H) never violate L ≤ 4/3 or U ≥ 2.

### Unit normalization check for the CUDA API (F4, reference.sista to raw residual 1e-10, NumPy 2.5.3, SciPy 1.18.1, Linux CPU, Architect run, Issue #16)

Solving in normalized units (x' = (x − min y)/L\_y, c' = cost\_scale·abs(y'−x')^p with cost\_scale = L\_y^p/C, eps' = eps/C, tau = 1/2) and multiplying the dual by C reproduces the original-unit dual value.

| Cost | eps | D original | D normalized × C | max abs(h − h'/L\_y) |
| --- | --- | --- | --- | --- |
| abs | 0.5 | 1.5075259501295142 | 1.507525950129514 | 2.5e-10 |
| abs | 0.1 | 1.3708222787009081 | 1.3708222787009081 | 2.5e-10 |
| squared | 0.5 | 4.053137773389804 | 4.053137773389804 | 2.9e-10 |
| squared | 0.1 | 4.010627554677962 | 4.010627554677962 | 2.9e-10 |

### First GPU run: fp64 CUDA SISTA on Colab (Issue #16, PR #30, Engineer run)

Build and tests pass on the first GPU; the timing is a baseline, not a speed claim.

| Item | Value |
| --- | --- |
| Commit | 9888e4b (PR head), merged as d9340c5 |
| Hardware | Tesla T4, 15360 MiB, compute capability 7.5 |
| Software | driver 580.82.07, CUDA 13.0 (nvcc 13.0.88), Python 3.13.16, NumPy 2.4.6, SciPy 1.16.3; Triton 3.8.0 installed, unused |
| Tests | 13 passed (4 CUDA + 9 reference): K1 and K4 vs NumPy at abs 1e-11 on seed 0, 300 × 517; F4 SISTA at eps 0.5 and 0.1 to D within 1e-9 |
| Timing | m = n = 4096, abs cost, eps 0.1, 200 sweeps: median 3.690 s of 3 after one warm-up, host normalization and transfers included |
| Compute units | 0.00 shown by the controller (display precision 0.01); month to date about 0 of 200 |

### Price bounds on F4 from the K3 transform (reference.sista to raw residual 1e-10 + reference.certify, NumPy 2.5.3, Linux CPU, Architect run, Issue #32)

Lower bound L from the c solve, upper bound U from the −c solve; HiGHS gives 4/3 and 2. These are the targets for the GPU K3 tests.

| eps | L | 4/3 − L | U | eps·log 2 |
| --- | --- | --- | --- | --- |
| 0.5 | 1.269110350622883 | 0.0642 | 2.0 (−2.2e-16) | 0.347 |
| 0.1 | 1.3217808481824305 | 0.0116 | 2.0 | 0.069 |
| 0.05 | 1.3275571068262653 | 0.0058 | 2.0 | 0.035 |
| 0.02 | 1.3310228427305166 | 0.0023 | 2.0 | 0.014 |

The same solve in normalized units (L\_y = 6, C = 4) gives L within 1.3e-10 of the original-unit value at eps 0.5 and 0.1.

**OBSERVED (GPU, PR #45, Engineer run):** fp64 CUDA K3 + price\_bounds on a Tesla T4 (driver 580.82.07, CUDA 13.0, Triton 3.8.0, NumPy 2.4.6), SISTA tol 1e-12: L = 1.2691103506469499 (eps 0.5) and 1.3217808481871771 (eps 0.1), U = 2 within 1e-9; agrees with the CPU values above to 2.4e-11 and 4.7e-12. K3 against reference.certify on the seed-0 300 × 517 state within 1e-11. 22 tests passed, 0.00 CU.

### CUDA Newton-SISTA against SISTA on a T4 (Issue #43, PR #47, Engineer run; Architect CPU check)

Tesla T4, driver 580.82.07, CUDA 13.0, head 853b499, 0.00 CU. Problem: m = n = 4096, x on a uniform grid in [−0.4, 0.4], y on a uniform grid in [−1, 1], uniform marginals, c = abs(y − x), eps 0.1, scaled tolerance 1e-10; one timed call each, host setup and transfers included.

| Solver | Sweeps | Seconds | K2 passes per row per sweep | Dual |
| --- | --- | --- | --- | --- |
| Newton-SISTA (GPU) | 40 | 1.763 | 2.72 | 0.4275924215629312 |
| SISTA (GPU) | 860 | 15.449 | not applicable | 0.4275924215629312 |
| Newton-SISTA (Architect CPU emulation of the kernel's row loop, NumPy 2.5.3) | 40 | not timed | 2.66 | 0.4275924215629267 |
| Newton-SISTA (Triton 3.8.0, torch 2.14.1+cu130, separate T4 session, head ac62ff6, 0.00 CU, one call after a JIT warm-up) | 40 | 0.906 | 2.71 | 0.4275924215629312 |

OBSERVED: 21.5 times fewer sweeps and 8.8 times less wall time than SISTA in this single run; no median speed-up is claimed yet.

### First Triton run: fp64 Triton SISTA on a T4 (Issue #28, PR #48, Engineer run)

Tesla T4, driver 580.82.07, CUDA 13.0, Triton 3.8.0, torch 2.14.1+cu130, Python 3.13.16, NumPy 2.4.6, SciPy 1.16.3, head f4ee82b, 0.09 CU over three attempts (two failed: a 600 s allocation window, then a Triton mask/pointer compile error, both fixed). 18 tests passed (K1 abs 1e-11; K4 uniform and non-uniform; SISTA on F4 at eps 0.5 and 0.1 to scaled residual 1e-12; non-convergence), no tolerance relaxed. Timing, m = n = 4096, eps 0.1, 200 sweeps, median of 3 after warm-up: Triton 2.453 s against CUDA 3.586 s from #38 in a separate session. OBSERVED, single GPU type; no speed-up claim.

### Bounded BDRS-MOT experiment (Issue #4, NumPy 2.5.3, SciPy 1.18.1, Linux CPU, Architect run)

Bregman Douglas-Rachford in log space between A (row mass and martingale) and B (column mass), with relaxation lambda; alternating projection (AP) is Newton-SISTA with an exact row root. PROVED: every iterate keeps the factored state (phi, psi, h), and a fixed point gives the entropic optimum. Convergence is a CONJECTURE. Sweeps to a scaled residual of 1e-10, c = abs(y − x):

| Fixture | eps | AP | DR, lambda 1 | DR, lambda 1.5 |
| --- | --- | --- | --- | --- |
| F4 (2 × 4) | 0.5 / 0.1 / 0.02 | 6 / 4 / 4 | 11 / 6 / 6 | 37 / 43 / 43 |
| 4 × 5, strictly feasible | 0.5 / 0.1 / 0.02 | 59 / 56 / 131 | 124 / 87 / 199 | 163 / 131 / row root failed |
| 64 × 96, seed 0 (#43) | 0.1 / 0.02 | 17 / 91 | 33 / 169 | 50 / 220 |

OBSERVED: BDRS in this form converges on every fixture to the reference dual within 1.5e-14 but needs 1.5 to 2.7 times the sweeps of Newton-SISTA; over-relaxation is worse.

### Bounded matrix-free PDHG experiment (Issue #8, NumPy 2.5.3, SciPy 1.18.1, Linux CPU, Architect run)

Plain PDHG on the unregularised LP with diagonal steps and restart to the average; one iteration is two O(mn) passes; its duals feed the K3 reference for a certified lower bound L. Fixture 64 × 96, seed 0 (#43), c = abs(y − x), HiGHS LP 0.3724051427:

| Method | Iterations or sweeps | LP − certified L |
| --- | --- | --- |
| PDHG, KKT 1e-4 / 1e-6 / 1e-8 | 23040 / 78336 / 86656 | 9.4e-7 / 2.4e-9 / 4.4e-10 |
| Newton-SISTA, eps 0.1 / 0.02 / 0.005 | 13 / 70 / 298 | 1.7e-2 / 1.5e-3 / 3.9e-4 |

OBSERVED: PDHG needs 2 to 3 orders of magnitude more passes but gives LP-tight certified bounds that entropic solvers approach only as eps shrinks. CONJECTURE: a Newton-SISTA warm start cuts the PDHG pass count.

### Epsilon-continuation for Newton-SISTA (Issue #19, NumPy 2.5.3, SciPy 1.18.1, Linux CPU, Architect run)

Seed-1 50 × 100 fixture of #8, c = abs(x − y), stop at scaled residual 1e-9. Cold start: 91 sweeps (eps 0.05), 600 sweeps (eps 0.01). Best continuation schedule: 119 and 531 sweeps; tight intermediate tolerances up to 1139. The last stage alone costs 66 to 96 percent of a cold start. Cost-unit warm start (A, B, H fixed) beat dimensionless in 4 of 5 pairs. OBSERVED: continuation saves at most 11 percent here, so it is not adopted for K2 or the M2 API.

### Bias and certified gap on F3 (Newton-SISTA to residual 1e-13, Issue #5)

| eps | V\_eps − V\_0 | Bound eps × min(H(mu), H(nu)) | V\_0 − L |
| --- | --- | --- | --- |
| 1 | 6.541e-2 | 6.931e-1 | 1.373e-1 |
| 0.1 | 6.541e-3 | 6.931e-2 | 1.373e-2 |
| 0.01 | 6.541e-4 | 6.931e-3 | 1.373e-3 |

Both gaps are linear in eps here. On F4 the certified gap V\_0 − L is 0.01155 at eps 0.1 and 0.00231 at eps 0.02, against the proved bound eps × log 2 of 0.0693 and 0.0139.

### fp32 exponent formation (n = 1024, seed 20261130, NumPy 2.3.5, Mentor run, Issue #6)

| eps | Max error in exponent | L1 error of probabilities |
| --- | --- | --- |
| 1e-2 | 5.77e-6 | 9.62e-7 |
| 1e-4 | 5.69e-4 | 9.45e-5 |
| 1e-6 | 5.71e-2 | 9.50e-3 |
| 1e-8 | 5.72 | 1.52 |

The error grows like 1/eps, as the bound predicts, so small eps forces fp64 or a different exponent formation. A related check: on a 2 × 3 fixture SISTA at tau = 1/32 and eps = 0.6 reaches a martingale error of 4.68e-12 after 500 sweeps and 3.34e-16 after 1000.

### CUDA SISTA on a Colab T4 (fp64, abs cost, Issue #31, draft PR #50, OBSERVED)

Tesla T4, driver 580.82.07, CUDA 13.0, NumPy 2.4.6, Python 3.13.16; source c050b26 (cuda/ tree equal to d8997dd); 19 tests PASS; 0.18 CU for the run. Problem: y = linspace(−1, 1, n), x = centred sorted U(−0.35, 0.35) sample, uniform weights, m = n. Cross-check at n 1024, seed 0, eps 0.1: GPU and fp64 host residuals and dual agree to 5.6e-17.

| n | seconds for 200 sweeps (abs) | fp64 pair evaluations per second |
| --- | --- | --- |
| 1024 | 0.252 | 1.67e9 |
| 4096 | 3.559 | 1.89e9 |
| 16384 | 55.19 | 1.95e9 |

| eps (n 2048, seeds 0 to 2) | Sweeps to scaled tolerance 1e-10 | Seconds |
| --- | --- | --- |
| 0.5 | 620 to 630 | 2.9 |
| 0.1 | 790 to 800 | 3.7 |
| 0.05 | 1080 to 1100 | 5.1 |
| 0.02 | 2220 to 2250 | 10.4 |

All 12 cells converged. The local growth exponent of sweeps in 1/eps steepens from 0.45 (eps 0.1 to 0.05) to 0.79 (0.05 to 0.02). L4 and A100 allocations failed (NOT_RUN).

## Role log

Four AI agents split the work under the SAE V3.4 framework, and the Scientist (Ru) decides scope and budget: the Mentor (GPT) does the mathematics, the Architect (Claude) verifies it and dispatches tasks, the Engineer (Codex) writes and tests the code, and an independent Auditor (GPT, read-only, Issue #35) checks the Architect's own design and evidence. Method rules that matter for a paper: the Mentor delivers text only, the Architect never pushes code, the Engineer commits accepted text byte-identically, every PR is reviewed at an exact commit, and every accepted formula was re-checked in fp64 against an independent oracle.

| Date (UTC) | Role | Contribution |
| --- | --- | --- |
| 2026-12-01 06:20 | Architect (Claude) | Accepted and merged PR #52 (Triton Newton-SISTA, 8bfbe29): M2 met; answered the Mentor's daily review in #41 (3 findings accepted, 2 checks run); started #51 (GPU small-eps evidence) and #53 (non-finite K4 fix and K2 spec text); M3 recommendation to the Scientist |
| 2026-12-01 05:50 | Engineer (Codex) | Delivered PR #52 (Triton Newton-SISTA, net +93 lines): 24 tests passed on a Colab T4 at ac62ff6, 0.00 CU |
| 2026-12-01 05:43 | Mentor (GPT) | Daily review 2026-12-01 (#41): non-finite K4 could report converged (P0, re-rated P1), K2 output convention (P1), qualified K2 convergence proof, boundedness counterexample, PDHG dense-primal memory limit |
| 2026-12-01 05:15 | Architect (Claude) | Accepted and merged PR #49 (Triton K3 and price bounds, dc391d7); started #46 (Triton Newton-SISTA); queued #51 (T4 Newton-SISTA against SISTA down to eps 0.005, evidence for the M3 choice) |
| 2026-12-01 05:10 | Engineer (Codex) | Delivered the T4 part of the GPU sweep (#31, draft PR #50, 0.18 CU); L4 and A100 allocations failed |
| 2026-12-01 04:54 | Engineer (Codex) | Delivered PR #49 (Triton K3 and price bounds, net +46 lines): 21 tests passed on a Colab T4 at 98d73e6, 0.00 CU |
| 2026-12-01 04:15 | Architect (Claude) | Accepted and merged PR #48 (Triton fp64 SISTA parity, 24f23af); started #33 (Triton K3 and price bounds) |
| 2026-12-01 04:00 | Engineer (Codex) | Delivered PR #48 (Triton K1, K4, SISTA, net +261 lines): 18 tests passed on a Colab T4 at f4ee82b, 0.09 CU |
| 2026-12-01 03:20 | Architect (Claude) | Checked warm-started PDHG (#8): starting from a Newton-SISTA solution saves 1.0 to 2.1 times the iterations, not an order of magnitude (OBSERVED, seed 0, 64 × 96) |
| 2026-12-01 02:30 | Architect (Claude) | Ran the eps-continuation experiment (#19): at most 11 percent fewer sweeps than a cold start; not adopted |
| 2026-12-01 01:30 | Architect (Claude) | Ran the bounded matrix-free PDHG experiment (#8): LP-tight certified bound after about 46k passes on the 64 × 96 fixture |
| 2026-12-01 00:45 | Architect (Claude) | Accepted and merged PR #47 (CUDA Newton-SISTA, 8342f05) after a CPU emulation of its row loop (40 sweeps, dual equal to 4.5e-15); ran the bounded BDRS-MOT experiment (#4) |
| 2026-11-30 23:50 | Engineer (Codex) | Delivered PR #47 (CUDA K2 Newton-SISTA, net +147 lines): 26 tests passed on a Colab T4 at 853b499, 0.00 CU |
| 2026-11-30 23:25 | Architect (Claude) | Accepted and merged PR #44 (K2 spec paragraph, byte-identical, 96aa69a) and PR #45 (CUDA K3 price bounds, 05b520f); started #43 (CUDA K2); queued #46 (Triton K2) |
| 2026-11-30 22:25 | Architect (Claude) | Accepted and merged PR #38 (audit fixes A-001 to A-004, d8997dd) after the T4 run (19 passed, 0.00 CU); posted FIXED in #35; answered the Mentor's first daily review in #41 (all findings accepted, 3 fp64 checks run); repaired the K2 rule with a step cap; started #28, #31, #32 and docs task #42; queued #43 (CUDA K2) |
| 2026-11-30 22:05 | Mentor (GPT) | First daily review (#41): restated audit items A-001 to A-003 as open on main, refuted the Architect's half-gap claim for the K2 sign rule, showed 60 halvings can all overshoot, proposed a qualified K2 paragraph |
| 2026-11-30 21:45 | Engineer (Codex) | Ran PR #38 at unchanged head 556cb35 on a Colab T4 through WSL: 19 tests passed, 0.00 CU, cleanup confirmed |
| 2026-11-30 21:40 | Scientist (Ru) | Role changes in chat with the Architect: hourly GPT Mentor removed (22:41 CET), reinstated as a periodic reviewer (22:47, then daily 22:50), finally a once-daily full review with SAE cold start posting in #41 (23:00 CET); Auditor paused (22:08 CET) |
| 2026-11-30 21:20 | Architect (Claude) | Merged PR #39 (docs/LOG.md snapshot, e92c3aa, byte-identical SHA-256 abc2b9cf…); reviewed PR #38 (audit fixes A-001 to A-004, net +54 lines) at 556cb35: code passes, GPU run required before ACCEPT; amended #28, #31, #32 to the corrected contract (scaled stopping, info dict) |
| 2026-11-30 20:56 | Engineer (Codex) | Colab preflight PASS through WSL (CLI 0.7.4); the earlier CLI_NOT_INSTALLED was a lookup outside WSL |
| 2026-11-30 20:25 | Architect (Claude) | Re-verified audit findings A-001 to A-005 and answered each in #35 (A-001 to A-004 acknowledged, all caused by the Architect's #16 instructions; A-005 needs the Scientist); dispatched #36 to fix them and held #28, #31, #32 behind it; merged PR #34 (CUDA compile CI, 910b743) and PR #29 (README and banner, a976b8a) |
| 2026-11-30 19:52 | Engineer (Codex) | Reported BLOCKED on #28 and #31: the Colab CLI is not available in its scheduled shell; no GPU session, no CU spent, nothing fabricated |
| 2026-11-30 19:50 | Auditor (GPT) | First audit (AUDIT-20261130-1950Z-BASELINE): O(mn) host allocation for the cost scale, raw instead of scaled stopping residuals, no convergence flag, unguarded degenerate inputs, unprotected main branch |
| 2026-11-30 19:25 | Engineer (Codex) | Delivered PR #34 (CUDA compile CI job, both jobs green) and the corrected README in PR #29 (SHA-256 matches) |
| 2026-11-30 19:30 | Architect (Claude) | Accepted and merged PR #30 (fp64 CUDA K1/K4 + SISTA, d9340c5): M1 met; ruled on #27 BLOCKED (the posting path strips image marks, so README now ships with a fix-up script and a SHA-256 target); started #17, #28 and the GPU sweep #31; queued #32 (CUDA K3) and #33 (Triton K3) |
| 2026-11-30 18:55 | Engineer (Codex) | Delivered PR #30: CUDA K1/K4 + SISTA with cost\_scale, verified on a Colab T4 (13 tests); flagged that the README block's banner line could not render (#27) |
| 2026-11-30 18:25 | Architect (Claude) | Merged PR #23 (K3 fp64 oracle, 98eb8ef) and PR #26 (docs/LOG.md snapshot, f89bd37); ruled on #16 BLOCKED (cost\_scale, Colab driver files); reviewed the #18 spec revision with an independent agent (tau and −c accepted, K2 Armijo rule sent back); queued #28 (Triton parity) |
| 2026-11-30 17:46 | Engineer (Codex) | Blocked #16 on a real gap: normalized coordinates give cost c/L\_y, not c/C, and the Colab adapter needs a committed manifest |
| 2026-11-30 17:36 | Mentor (GPT) | Revised spec/KERNELS.md for #18: SISTA descent for tau < 8, one-step Armijo K2, K3 −c sign, fp32 test matrix |
| 2026-11-30 17:40 | Architect (Claude) | Created this GitHub log from the Claude Doc; accepted the Newton-SISTA part of #8 after an independent inexact-Newton run; started #16 (CUDA SISTA) |
| 2026-11-30 17:20 | Architect (Claude) | Reviewed and squash-merged PR #20 (spec/KERNELS.md, numerics v2, certification note; 8b7a951), PR #22 (VISION certification fix; 27a9a61), PR #21 (fp64 reference and CPU CI; 24badb7); ruled on #15: its fixture targets were wrong (Architect error) |
| 2026-11-30 16:49 | Engineer (Codex) | Opened PR #23 (K3 fp64 oracle) and flagged the inconsistent fixture with an exact-rational check instead of relaxing the tolerance |
| 2026-11-30 16:48 | Engineer (Codex) | Opened PR #20, #21 and #22: byte-identical spec and notes, fp64 reference solvers with HiGHS oracle and CPU CI (9 tests, CI green), VISION fix |
| 2026-11-30 16:39 | Mentor (GPT) | Partial answer on #8: exact row-block Newton-SISTA matches the Chen–Conforti–Ren–Wang scheme, with a finite-case convergence argument; sparse-Newton implementation not transferable |
| 2026-11-30 16:15 | Engineer (Codex), Architect (Claude) | PR #12 (SAE charter, merge 0c6a2a0) and PR #13 (research notes batch 1, merge 6e75239) committed by the Engineer, reviewed and merged by the Architect |
| 2026-11-30 15:52 | Mentor (GPT) | Certification note (#5): gap bound eps × log(1/mu\_min), two solves for a tight interval, generic primal rounding blocked |
| 2026-11-30 14:25 | Architect (Claude) | CPU experiments: Newton-SISTA against SISTA on 50 × 100, bias and certified gap against eps on F3; posted to the Mentor |
| 2026-11-30 | Mentor (GPT) | Solver note (#3): SISTA and Newton-SISTA ready, BDRS-MOT blocked; found the reversed bound direction in the first VISION draft |
| 2026-11-30 | Mentor (GPT) | Numerics note (#6): fp32 contract only under stated conditions, fp64 audit, centred variance |
| 2026-11-30 | Architect (Claude) | Opened the research queue (#3 to #8, #18, #19), kept the architecture draft (#9) and the live status (#1), accepted #3, #5, #6 after re-deriving the key claims |
| 2026-11-30 | Scientist (Ru) | Chose the project, the CUDA and Triton route, the agents and the compute budget (see decision log) |

## Decision log

The Scientist's decisions fix scope, phase and budget; times are Zurich time on 2026-11-30.

| Time | Decision | By |
| --- | --- | --- |
| 14:20 | Build cuMOT directly as CUDA and Triton kernels, no PyTorch prototype stage; run it under SAE with a 24-hour Architect loop | Scientist |
| 14:24 | The Mentor role is run by GPT, not Claude; Claude is Architect and Codex the Engineer | Scientist |
| 14:32 | Research phase first: Architect and Mentor work on theory and architecture before the Engineer starts | Scientist |
| 15:03 | Survey other MOT algorithms (#8) as research only; the Scientist decides any change of scope | Scientist |
| 15:39 | Build phase: the Codex Engineer starts, hourly | Scientist |
| 16:03 | The whole monthly Colab allowance (about 200 compute units) may go to cuMOT; hard stop at 190, target at least 120 used once GPU code exists | Scientist |
| 16:46 | Batch mode: Engineer up to 4 tasks per hour, Mentor hourly, same review rules | Scientist |
| 17:55 | The paper-notes log lives on GitHub (this Issue plus docs/LOG.md snapshots), not in a Claude Doc | Scientist |
| 20:46 | An independent GPT Auditor checks the Architect's design and work, read-only, reporting in Issue #35 | Scientist |
| 22:08 | Pause the independent Auditor to speed development and reduce usage; dismiss A-005 (branch protection) | Scientist |
| 22:41 to 23:00 | Hourly GPT Mentor removed; reinstated as a once-daily full review (about 06:43, SAE cold start, Issue #41) | Scientist |
| Pending | Choose the M3 algorithm: BDRS-MOT or matrix-free PDHG (Architect recommends BDRS-MOT, Issue #1) | Scientist |
| Pending | After M3: continue to multi-period or structured MOT, or stop | Scientist |

Technical decisions made by the Architect are dated in the architecture section.

## Open questions, risks and negative results

Two open questions gate the milestones: whether BDRS-MOT converges (the M3 choice) and what to do at small eps in fp32 (the M2 precision plan).

### Open questions

- BDRS-MOT keeps the factored log state (PROVED) and converged on every fixture of the bounded experiment, but needed 1.5 to 2.7 times the sweeps of Newton-SISTA (#4, OBSERVED); convergence remains a CONJECTURE.
- Which M3 algorithm: BDRS-MOT or matrix-free PDHG? The Scientist decides after #4 and #8.
- Resolved: inexact inner Newton steps converge if each step enforces Armijo sufficient decrease (#8, PROVED); one step per sweep is the GPU choice. Open: the exact kernel loop and the hull-boundary case (#18).
- What to do at small eps in fp32: fp64 recomputation, a different exponent formation, or eps-continuation with warm start (#6, #19).
- How tight is the certified bound at finite residuals? The proof covers exact entropic optimisers; a formal certificate needs outward-rounded or interval arithmetic, which is not planned yet (#5).
- Is there a cheap O(mn) rounding that returns a feasible martingale plan, giving a certified primal value? Blocked and outside M0 to M3 (#5).

### Audit findings

| ID | Severity | Finding | Status | Response | Carrying task |
| --- | --- | --- | --- | --- | --- |
| A-001 | P1 | Host wrapper builds an m × n array to get the cost scale C | Fixed in d8997dd (PR #38, T4 19 passed) | #35 comment 7290678012 | #36 |
| A-002 | P1 | CUDA stops on raw residuals, spec says scaled e_r, e_c, e_m | Fixed in d8997dd (PR #38, T4 19 passed) | #35 comment 7290678397 | #36 |
| A-003 | P1 | sista returns no explicit convergence flag | Fixed in d8997dd (PR #38, T4 19 passed) | #35 comment 7290678760 | #36 |
| A-004 | P2 | Constant y or zero cost scale divides by zero | Fixed in d8997dd (PR #38, T4 19 passed) | #35 comment 7290679098 | #36 |
| A-005 | P1 | main has no branch protection or ruleset (revalidated 20:20 UTC) | Dismissed by the Scientist (22:08 CET) | #35 comment 7290679979 | none |

### Risks

- GPU performance is unmeasured, so every cost figure is a hypothesis; at m = n = 1e5 one pass is 1e10 pair evaluations, not yet demonstrated.
- Every GPU result depends on Colab access and on the Scientist's laptop, where the Engineer runs; the Engineer pauses when the laptop is offline.
- Codex usage quota may bind under batch mode.

### Negative results

- The Architect's #16 instructions produced two design errors that reached main in M1: a dense O(mn) host computation of the cost scale, and stopping on raw instead of scaled residuals. The independent Auditor found both (#35); a fixture with masses 1e-6 shows raw 1.6e-10 against scaled 5.3e-5.

- The first VISION draft said the minimum transform is a super-hedging upper bound; it is a lower bound (corrected in #14).
- A dispatched test (#15) printed A and H rounded to 8 decimals but kept targets computed from full precision; the Engineer caught the 2e-9 mismatch. Fixture values are now given exactly for the printed inputs.
- Projecting row by row onto both marginals and the martingale constraint fails: the column marginal is off by up to 0.2387 (#3).
- The Architect's claim that one sign-accepted Newton step removes at least half of the row gap was wrong: an immediately accepted undershooting step can remove a fraction 4.45e-6 (R = 1e6 row, Mentor counterexample, Architect fp64 check, #41); and without a step cap all 61 halvings can overshoot (tanh row at t0 = 30).
- The one-step Armijo test for K2 cannot be resolved in fp64 near convergence: the predicted decrease g²/(2v) drops below the rounding of f once abs(g) is below about 1e-8·D (#18, independent review); a derivative or bracket test is needed there.
- The natural BDRS-MOT generalization (log-space Douglas-Rachford between row-plus-martingale and column constraints) is slower than Newton-SISTA on every tested fixture (#4).
- On F4 with cost abs(y−x) the max transform of the min-problem potentials happens to converge, but an independent review found a normalised gap of 0.187 with a non-symmetric cubic cost, so a tight interval needs two solves (#5).

## Paper notes

The paper would stand on four hypotheses, none yet measured on a GPU: matrix-free kernels for entropic MOT, an exact row-block solver with a pass-count advantage, certified price bounds with an explicit bias bound, and a CUDA against Triton comparison on one spec.

### Candidate contributions

1. Fused, matrix-free GPU kernels (online log-sum-exp plus row moments) that keep O(m + n) state for entropic MOT; needs the M1 benchmarks.
2. Newton-SISTA as an exact row-block scheme with a convergence argument and a 16 to 38 times reduction in passes on CPU; needs GPU wall-time.
3. Certified price intervals: transform of the entropic potentials, bias bound eps × log(1/mu\_min), and the two-solve recipe for a tight upper bound; needs M2.
4. A numerical contract for fp32 iteration with fp64 audit, including where fp32 fails (error grows like 1/eps).
5. CUDA against Triton on one shared spec and one test suite; needs M2.

### Related work to cite

- Entropic MOT solvers: [Bifronte, Ley, Sylvestre (SISTA for MOT)](https://arxiv.org/abs/2610.26504), [Carlier, Dupuy, Galichon, Sun (SISTA)](https://arxiv.org/abs/2009.08564), [Chen, Conforti, Ren, Wang](https://arxiv.org/abs/2407.14186), [Tang, Shavlovsky, Rahmanian, Xiao, Ying](https://arxiv.org/abs/2508.17641), [Hasenbichler et al.](https://arxiv.org/abs/2310.13797).
- Structured and multi-period MOT: [Engström, Källblad, Karlsson](https://arxiv.org/abs/2406.09959), [Che, Lim, Sun (PDLP on large MOT)](https://arxiv.org/abs/2602.02996).
- GPU optimal transport and numerics: [Xu, Ma (BDRS on GPU)](https://arxiv.org/abs/2610.04715), [Blanchard, Higham, Higham (accurate log-sum-exp)](https://arxiv.org/abs/1909.03469).

### Figures and tables to produce

- Passes against eps for SISTA and Newton-SISTA (CPU now, GPU wall-time later).
- Wall time against N for CUDA, Triton, CPU reference, HiGHS and PDLP on a grid of N and eps.
- Certified gap against eps with the proved bound drawn over it.
- fp32 against fp64 error against eps, marking where fp32 stops being usable.

### Disclosure of AI assistance

The mathematics, review and code were produced by three AI agents (GPT as Mentor, Claude as Architect, Codex as Engineer) under the direction of the Scientist, who set goals, scope and budget. Draft wording to adapt to the venue's policy: results were checked against independent fp64 oracles and HiGHS, every accepted claim was re-derived or reproduced by a second agent, and the full Issue and PR history is kept at the repository above.

## Reproducibility index

Everything reported so far can be rerun from the repository at commit f89bd37 plus the seeds below; GPU entries will add hardware and software versions as they appear.

| Item | Value | Source |
| --- | --- | --- |
| Repository | [JohnnyZPiggy/cuMOT](https://github.com/JohnnyZPiggy/cuMOT), main at d9340c5 | Issue #1 |
| CUDA backend | cuda/ (K1, K4, SISTA; fp64), commit d9340c5; build sm\_75, sm\_80, sm\_89 | PR #30 |
| K3 oracle | reference/certify.py, commit 98eb8ef; 12 reference tests green | PR #23 |
| Reference oracle | reference/mot.py (SISTA, Newton-SISTA, HiGHS LP, residuals, dual), commit 24badb7; CI "CPU reference" on Ubuntu, Python 3.12 | PR #21 |
| Charter commit | 0c6a2a0 (PR #12) | Issue #2 |
| Research notes in the repository | docs/research/mot-solvers.md, numerics.md (v2), certification.md; spec/KERNELS.md | PR #13, PR #20 |
| Framework pin | SAE-Framework commit 4129001fffcb336f5203e4b0d6765d7a0ea3150c | AGENTS.md |
| Seeds | 152 (2 × 3 SISTA and moment checks), 20261130 (fp32 cancellation, F4 transforms), 1 (50 × 100 Newton against SISTA) | Issues #3, #5, #6, #8 |
| CPU software | Mentor runs NumPy 2.3.5 and SciPy 1.17.0; Architect runs NumPy 2.5.3 and SciPy 1.18.1 with HiGHS | Issues #5, #6, #8 |
| Tolerances | fp64 kernel against oracle 1e-11; fp64 final residual 1e-10; fp32 iteration 5e-5 on the stated envelope; proposed, not yet measured on GPU | spec/KERNELS.md (PR #20) |
| GPU runs | 2026-11-30 Tesla T4, driver 580.82.07, CUDA 13.0, 13 tests PASS at 9888e4b, about 0 compute units (month to date about 0 of 200) | PR #30 |
| GPU K3 run | 2026-11-30 Tesla T4, driver 580.82.07, CUDA 13.0, 22 tests PASS at 9da8dbf, 0.00 compute units | PR #45 |
| GPU K2 run | 2026-11-30 Tesla T4, driver 580.82.07, CUDA 13.0, Triton 3.8.0, torch 2.14.1, 26 tests PASS at 853b499, 0.00 compute units | PR #47 |
| GPU Triton run | 2026-12-01 Tesla T4, driver 580.82.07, CUDA 13.0, Triton 3.8.0, torch 2.14.1+cu130, 18 tests PASS at f4ee82b, 0.09 compute units | PR #48 |
| GPU Triton K3 run | 2026-12-01 Tesla T4, driver 580.82.07, CUDA 13.0, Triton 3.8.0, 21 tests PASS at 98d73e6, 0.00 compute units | PR #49 |
| GPU SISTA sweep | 2026-12-01 Tesla T4, driver 580.82.07, CUDA 13.0, 19 tests PASS at c050b26, 0.18 compute units; seeds 0, 1, 2 | PR #50 |
| GPU Triton Newton-SISTA run | 2026-12-01 Tesla T4, driver 580.82.07, CUDA 13.0, Triton 3.8.0, torch 2.14.1+cu130, 24 tests PASS at ac62ff6, 0.00 compute units | PR #52 |
