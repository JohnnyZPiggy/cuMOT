# Research Note — Discrete entropic MOT (SISTA / Newton / BDRS)

**Issue:** #3 · **Sources:** [Bifronte–Ley–Sylvestre (2026)](https://arxiv.org/abs/2610.26504), [Xu–Ma (2026)](https://arxiv.org/abs/2610.04715), [Carlier et al. (2020)](https://arxiv.org/abs/2009.08564) · **Decision:** RESEARCH_READY for SISTA/Newton; RESEARCH_BLOCKED for BDRS-MOT.

## 1. Problem
Let \(x\in\mathbb R^m,y\in\mathbb R^n\), strictly positive probability weights \(\mu,\nu\), \(d_{ij}=y_j-x_i\), and a feasible martingale coupling. Solve
\[
V_\varepsilon=\min_{\pi\ge0}\{\langle c,\pi\rangle+\varepsilon\,{\rm KL}(\pi\|\mu\otimes\nu):\pi{\bf1}=\mu,\ \pi^T{\bf1}=\nu,\ \sum_j\pi_{ij}d_{ij}=0\}.
\]
Use **dimensionless** potentials \(u_{ij}=\phi_i+\psi_j+h_i d_{ij}-c_{ij}/\varepsilon\), \(\pi_{ij}=\mu_i\nu_j e^{u_{ij}}\). This is a density relative to \(\mu\otimes\nu\); \(\log\pi_{ij}\) additionally contains \(\log\mu_i+\log\nu_j\). Never mix the two conventions. The convex dual minimization is
\(F=\sum_{ij}\mu_i\nu_j e^{u_{ij}}-\mu\cdot\phi-\nu\cdot\psi\);
the entropic dual **lower bound** is \(D_\varepsilon=\varepsilon(1-F)\).
Finite bounded dual potentials/linear convergence require qualifications stronger than convex order alone (e.g. the nondegeneracy and irreducibility assumptions of 2610.26504).

## 2. Structure
| Candidate | Formula / shapes | Parallelism | Obstacle |
|---|---|---|---|
| SISTA | Column/row weighted LSE, then \(R_i=\sum_j\nu_j e^{u_{ij}}d_{ij}\) | independent columns/rows | each pass still \(\Theta(mn)\) exponentials |
| Newton-SISTA | Per-row conditional mean/variance from three moments | independent rows | root may diverge at support boundary; small variance |
| c-transform | \(\min_i(c_{ij}-A_i-H_i d_{ij})\) | independent columns | fp64 arithmetic is not, alone, a rigorous rounding certificate |
| BDRS-MOT | KL projection on row+martingale set | per-row 1D root | simultaneous column constraints couple rows; no established convergence |

Not tensorizable: a *single independent row solve* for all marginal and martingale constraints. Matrix-free does **not** mean subquadratic arithmetic.

## 3. Equivalent tensor formulation and proof obligations
**PROVED (algebra).** The discrete SISTA of 2610.26504 (its Algorithm 2, scaled by \(c/\varepsilon\)) is, in order,
\[
\psi_j^+=-\operatorname{LSE}_i(\log\mu_i+\phi_i+h_i d_{ij}-c_{ij}/\varepsilon),\quad
\phi_i^+=-\operatorname{LSE}_j(\log\nu_j+\psi_j^++h_i d_{ij}-c_{ij}/\varepsilon),
\]
\[
R_i=\sum_j\nu_j\exp(\phi_i^++\psi_j^++h_i d_{ij}-c_{ij}/\varepsilon)d_{ij},\quad h_i^+=h_i-\tau R_i.
\]
The paper's sufficient step-size condition is \(0<\tau\le[2(\max y-\min y)^2]^{-1}\) for these dimensionless variables, **under its assumptions**; for cost-unit \(H_i=\varepsilon h_i\), the physical update is \(H_i^+=H_i-\varepsilon\tau R_i\). No epsilon-independent bound is claimed for an unscaled physical gradient.

**PROVED.** At fixed \(\psi\), eliminate each \(\phi_i\) by its exact row normalizer. Define \(Z_i(t)=\sum_j\nu_j e^{\psi_j+t d_{ij}-c_{ij}/\varepsilon}\). Then
\((\log Z_i)'=\mathbb E_{p_i(t)}d\), \((\log Z_i)''=\operatorname{Var}_{p_i(t)}(d)>0\) for at least two distinct positive-weight \(y\)'s. Thus solve the unique finite moment root via \(t\gets t-\mathbb E d/\operatorname{Var}(d)\), guarded by a sign-changing bracket and bisection/backtracking, and re-normalize \(\phi_i=-\log Z_i(t)\). A finite root requires \(\min_j y_j<x_i<\max_j y_j\). **CONJECTURE:** replacing SISTA's gradient block by these exact row minimizers is faster in wall time; the SISTA convergence theorem does not automatically transfer to the modified outer scheme.

**PROVED.** For any strictly positive matrix \(W\), its KL projection onto **row mass plus row martingale constraints** is
\[
P_{ij}=\frac{\mu_iW_{ij}e^{t_i d_{ij}}}{\sum_kW_{ik}e^{t_i d_{ik}}},\quad
\sum_jP_{ij}d_{ij}=0,
\]
a row-wise one-dimensional root. But projection onto both marginals and martingale constraints has \(P_{ij}=W_{ij}e^{a_i+b_j+t_i d_{ij}}\); the shared \(b_j\) couples rows. The Xu–Ma BDRS paper treats ordinary OT and explicitly notes nonconvergent BDRS instances even there; a MOT convergence theorem cannot be inherited. A factored log-state remains algebraically plausible under alternating row+moment / column KL projections, **CONJECTURE** for the unproved generalized BDRS iteration, not an approved solver.

**PROVED (bound direction).** For unregularized **minimization**, any cost-unit \(A_i,H_i\) and \(B_j^-=\min_i(c_{ij}-A_i-H_id_{ij})\) satisfy \(A_i+B_j^-+H_id_{ij}\le c_{ij}\). Therefore \(L=\mu\cdot A+\nu\cdot B^-\le V_0\) (sub-hedging/lower bound). For **maximization**, \(B_j^+=\max_i(c_{ij}-A_i-H_id_{ij})\) yields \(U=\mu\cdot A+\nu\cdot B^+\ge\max_{\pi\in MT}\langle c,\pi\rangle\) (super-hedging/upper bound). The VISION's 'min transform = super-hedging' wording reverses the direction. Equivalently, \(U_{\max}(c)=-L_{\min}(-c)\). **PROVED:** \(0\le V_\varepsilon-V_0\le\varepsilon\min\{H(\mu),H(\nu)\}\), since \({\rm KL}(\pi\|\mu\otimes\nu)=I(X;Y)\le\min(H(\mu),H(\nu))\) for any feasible coupling. A solver's *infeasible* Gibbs plan is not a certified primal upper bound; its apparent gap to the corrected dual is not a rigorous optimality gap.

## 4. Oracle and tolerance
Independent oracle: NumPy fp64 LSE/moments and SciPy HiGHS LP with row, column, and moment equalities. Mathematical fixtures:
1. \(\mu=\delta_0,\nu=(\delta_{-1}+\delta_1)/2,\ c=|y-x|\): \(V_0=1\) (unique).
2. \(\mu=(\delta_{-1}+\delta_1)/2,\nu=(\delta_{-2}+\delta_2)/2,\ c=|y-x|\): \(V_0=1.5\) (unique: plan \([[.375,.125],[.125,.375]]\)).
3. \(\mu=(\delta_{-.5}+\delta_{.5})/2,\nu=.25\delta_{-2}+.5\delta_0+.25\delta_2\): \(V_0(|y-x|)=1.125\); \(V_0((y-x)^2)=1.75\). More generally **PROVED** for quadratic cost \(V_0=\mathbb E_\nu Y^2-\mathbb E_\mu X^2\).

**OBSERVED** (NumPy fp64 / HiGHS, 2x3, RNG seed 152): conditional mean finite-difference discrepancy \(1.93\times10^{-11}\), variance finite-difference discrepancy \(1.54\times10^{-6}\) (second differences with step \(10^{-5}\)); transformed lower/upper values \(-0.0779566149133\) and \(2.492000539224\) enclose HiGHS \(V_0=1.125\). SISTA at \(\tau=1/32,\varepsilon=0.6\): after 500 sweeps max martingale mass error \(4.68\times10^{-12}\), after 1000 \(3.34\times10^{-16}\). A row-KL projection of a positive random \(W\) has exact row mass/moment but column discrepancy \((+.1193452,-.2386904,+.1193452)\), refuting the full-projection shortcut.

At small finite data require fp64 LSE/moment vs direct NumPy \(10^{-11}\) absolute (nonzero values), fp32 iteration vs fp64 \(3\times10^{-5}\) scaled absolute/relative; final fp64 residual target \(10^{-10}\) on nondegenerate fixtures. These are **proposed test tolerances**, not measured GPU guarantees. For \(m,n\sim10^3\) compare residuals in fp64; \(10^5\) is a work hypothesis only. Boundary \(x_i=\min y\) or \(\max y\) is an expected no-finite-root case, not a convergence test.

For a **true mathematical** floating-point price certificate, use directed-rounding/interval bounds on all costs and arithmetic or an explicitly proved outward error correction; an fp64 minimum with an ordinary double recomputation only establishes an approximate check, not a rigorous bound. For small rational fixtures, exact fractions can verify dual feasibility. Any entropic primal-dual gap \(J_\varepsilon(\widehat\pi)-D_\varepsilon\) is certified only if \(\widehat\pi\) is exactly primal feasible.

## 5. Cost hypotheses (not measured)
SISTA/Newton/K3/K4: \(\Theta(mn)\) pair evaluations per full pass, \(O(m+n)\) persistent state and tiled scratch; no \(\pi\) materialization. Log-sum-exp and moments require numerical reductions. For \(m=n=10^5\), a single pass evaluates \(10^{10}\) pairs; no runtime or feasibility is asserted. The baseline is dense fp64 oracle (small); fallback is HiGHS LP (small). No GPU experiments performed.

## 6. Decision
- **PROVED:** SISTA equations and qualified step-size from cited theorem; Newton moment identities; row KL projection; corrected dual-bound direction and entropy-bias inequality.
- **OBSERVED:** independent fp64/HiGHS checks in Section 4 (not a GPU validation).
- **CONJECTURE:** Newton outer-loop speed and generalized MOT BDRS convergence/factored recurrence.
- **RESEARCH_BLOCKED (BDRS only):** CPU-only bounded hypothesis experiment: specify row+moment KL / column KL generalized Xu–Ma recurrence, run at most 1000 sweeps on the 2x3 fixture and one 4x5 strictly feasible fixture versus HiGHS; record all three primal residuals, LP objective, and change/cycling of iterates. No convergence assertion before this experiment **and** separate mathematical justification.
- **Handoff Issue:** #3. SISTA/Newton/K1–K4 are RESEARCH_READY with the numerical/certification caveats above.
