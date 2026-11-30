# cuMOT — Research & Development Log

Started 2026-11-30 by Ru Zhang (Scientist). Living log: the Architect loop edits this Issue in place; it is the source of truth (the earlier Claude Doc is a frozen snapshot). Citable snapshots are committed as docs/LOG.md.

**Last updated:** 2026-11-30 17:40 UTC · main `24badb7`

## Overview

cuMOT builds GPU solvers for discrete entropic martingale optimal transport (MOT) as hand-written CUDA C++ and Triton kernels that share one mathematical spec; on 2026-11-30 M0 is met (charter, accepted spec, fp64 reference with HiGHS oracle, CPU CI all on main) and M1 (first CUDA kernels) has started.

| Milestone | Scope | Status on 2026-11-30 |
| --- | --- | --- |
| M0 Foundation | Charter, accepted research notes and spec, NumPy fp64 reference with HiGHS LP oracle, CPU CI | Met 2026-11-30: charter #12, notes #13 and #20 (spec/KERNELS.md), VISION fix #22, reference and CI #21; K3 fp64 oracle (#15, PR #23) finishing |
| M1 CUDA | Kernels K1 and K4, SISTA on GPU, verified on Colab against the reference | Active: #16 started 2026-11-30 17:35 UTC; #17 (CUDA compile CI) queued |
| M2 Triton and certification | Triton parity, row moments K2 for Newton-SISTA, certified price bounds K3 | Planned |
| M3 Third solver and benchmarks | BDRS-MOT or matrix-free PDHG (Scientist chooses), Colab benchmarks, short report | Research open (#4, #8) |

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

## Algorithms

Three solvers are on the roadmap: SISTA as the baseline, Newton-SISTA as the expected default, and one of BDRS-MOT or matrix-free PDHG as the M3 candidate, which the Scientist chooses once the research is in.

| Solver | Idea | Cost per sweep | Status |
| --- | --- | --- | --- |
| SISTA ([Bifronte, Ley, Sylvestre](https://arxiv.org/abs/2610.26504)) | Sinkhorn column and row updates, then a gradient step h ← h − tau × R on the martingale multiplier | 2 full passes, residual fused into the row pass | Baseline for M1; linear convergence proven for one period and two marginals under compactness, irreducibility and non-degeneracy |
| Newton-SISTA (same scheme as [Chen, Conforti, Ren, Wang](https://arxiv.org/abs/2407.14186) per the Mentor) | Row-wise update of h by safeguarded Newton between the column and row updates | Exact inner solve: about 6 full passes per outer sweep; chosen GPU form: one Armijo-safeguarded step, about 3 passes per sweep | Expected default; exact and one-step variants both PROVED convergent (#8, accepted); K2 runs one step per sweep |
| BDRS-MOT (after [Xu, Ma](https://arxiv.org/abs/2610.04715)) | Bregman Douglas–Rachford splitting with the martingale constraint on the row side | Not yet derived | No convergence theorem; the source paper itself notes non-convergent instances for ordinary OT; bounded CPU experiment pending (#4) |
| Matrix-free PDHG on the LP ([Che, Lim, Sun](https://arxiv.org/abs/2602.02996) used PDLP) | Primal-dual iteration on the unregularised LP; constraint operators are plain O(mn) scans | One O(mn) scan per operator application | M3 candidate: no entropic bias and exact certificates, but needs the dense plan in memory; open (#8) |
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

## Experiments and results

All results so far are fp64 CPU runs; no GPU run exists yet and 0 of about 200 Colab compute units are used (first GPU task: #16). Every GPU entry added later must record GPU model, CUDA, driver and Triton versions, compute units used and the seed.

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

## Role log

Three AI agents split the work under the SAE V3.4 framework, and the Scientist (Ru) decides scope and budget: the Mentor (GPT) does the mathematics, the Architect (Claude) verifies it and dispatches tasks, and the Engineer (Codex) writes and tests the code. Method rules that matter for a paper: the Mentor delivers text only, the Architect never pushes code, the Engineer commits accepted text byte-identically, every PR is reviewed at an exact commit, and every accepted formula was re-checked in fp64 against an independent oracle.

| Date (UTC) | Role | Contribution |
| --- | --- | --- |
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
| Pending | Choose the M3 algorithm: BDRS-MOT or matrix-free PDHG | Scientist, after #4 and #8 |
| Pending | After M3: continue to multi-period or structured MOT, or stop | Scientist |

Technical decisions made by the Architect are dated in the architecture section.

## Open questions, risks and negative results

Two open questions gate the milestones: whether BDRS-MOT converges (the M3 choice) and what to do at small eps in fp32 (the M2 precision plan).

### Open questions

- Does BDRS-MOT converge for MOT, and does it keep the factored log state? Only a bounded CPU experiment is specified so far (#4).
- Which M3 algorithm: BDRS-MOT or matrix-free PDHG? The Scientist decides after #4 and #8.
- Resolved: inexact inner Newton steps converge if each step enforces Armijo sufficient decrease (#8, PROVED); one step per sweep is the GPU choice. Open: the exact kernel loop and the hull-boundary case (#18).
- What to do at small eps in fp32: fp64 recomputation, a different exponent formation, or eps-continuation with warm start (#6, #19).
- How tight is the certified bound at finite residuals? The proof covers exact entropic optimisers; a formal certificate needs outward-rounded or interval arithmetic, which is not planned yet (#5).
- Is there a cheap O(mn) rounding that returns a feasible martingale plan, giving a certified primal value? Blocked and outside M0 to M3 (#5).

### Risks

- GPU performance is unmeasured, so every cost figure is a hypothesis; at m = n = 1e5 one pass is 1e10 pair evaluations, not yet demonstrated.
- Every GPU result depends on Colab access and on the Scientist's laptop, where the Engineer runs; the Engineer pauses when the laptop is offline.
- Codex usage quota may bind under batch mode.

### Negative results

- The first VISION draft said the minimum transform is a super-hedging upper bound; it is a lower bound (corrected in #14).
- A dispatched test (#15) printed A and H rounded to 8 decimals but kept targets computed from full precision; the Engineer caught the 2e-9 mismatch. Fixture values are now given exactly for the printed inputs.
- Projecting row by row onto both marginals and the martingale constraint fails: the column marginal is off by up to 0.2387 (#3).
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

Everything reported so far can be rerun from the repository at commit 24badb7 plus the seeds below; GPU entries will add hardware and software versions as they appear.

| Item | Value | Source |
| --- | --- | --- |
| Repository | [JohnnyZPiggy/cuMOT](https://github.com/JohnnyZPiggy/cuMOT), main at 24badb7 | Issue #1 |
| Reference oracle | reference/mot.py (SISTA, Newton-SISTA, HiGHS LP, residuals, dual), commit 24badb7; CI "CPU reference" on Ubuntu, Python 3.12 | PR #21 |
| Charter commit | 0c6a2a0 (PR #12) | Issue #2 |
| Research notes in the repository | docs/research/mot-solvers.md, numerics.md (v2), certification.md; spec/KERNELS.md | PR #13, PR #20 |
| Framework pin | SAE-Framework commit 4129001fffcb336f5203e4b0d6765d7a0ea3150c | AGENTS.md |
| Seeds | 152 (2 × 3 SISTA and moment checks), 20261130 (fp32 cancellation, F4 transforms), 1 (50 × 100 Newton against SISTA) | Issues #3, #5, #6, #8 |
| CPU software | Mentor runs NumPy 2.3.5 and SciPy 1.17.0; Architect runs NumPy 2.5.3 and SciPy 1.18.1 with HiGHS | Issues #5, #6, #8 |
| Tolerances | fp64 kernel against oracle 1e-11; fp64 final residual 1e-10; fp32 iteration 5e-5 on the stated envelope; proposed, not yet measured on GPU | spec/KERNELS.md (PR #20) |
| GPU runs | None yet; each will record GPU model, CUDA, driver and Triton versions, compute units used, seed | Colab budget about 200 units per month |
