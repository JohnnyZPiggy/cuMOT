# Research Note — Discrete MOT price certification

**Issue:** #5 · **Sources:** [Bifronte–Ley–Sylvestre, entropic MOT](https://arxiv.org/abs/2610.26504), [Altschuler–Weed–Rigollet, ordinary OT rounding (2017)](https://papers.neurips.cc/paper_files/paper/2017/file/491442df5f88c6aa018e86dac21d3606-Paper.pdf) · **Decision:** RESEARCH_READY for exact dual-direction and a sharp finite-support entropy-bias bound; RESEARCH_BLOCKED for generic O(mn) primal martingale repair and formal floating-point certification without interval arithmetic.

## 1. Problem
For finite 1D grids \(x[m],y[n]\), positive probability masses \(\mu,\nu\) in convex order and \(d_{ij}=y_j-x_i\), define \(MT=\{P\ge0:P{\bf1}=\mu,P^T{\bf1}=\nu,\sum_jP_{ij}d_{ij}=0\}\). Let \(V^-_0=\inf_{P\in MT}\langle c,P\rangle,\quad V^+_0=\sup_{P\in MT}\langle c,P\rangle\). Assume a feasible coupling and bounded costs. Cost-unit dual hedge variables are \(A_i,B_j,H_i\); *dimensionless* solver potentials are \(\phi=A/\varepsilon,\psi=B/\varepsilon,h=H/\varepsilon\).

## 2. Structure
| Candidate | Mathematical operation / shapes | Parallelism | Obstacle |
|---|---|---|---|
| Lower dual, min-MOT | \(B^-_j=\min_i(c_{ij}-A_i-H_id_{ij})\), [n] | independent columns | fp rounding, not computational coupling |
| Upper dual, max-MOT | \(B^+_j=\max_i(c_{ij}-A_i-H_id_{ij})\), [n] | independent columns | min-solver hedge need not be tight for max |
| Primal repair | \(P=Q+\Delta\), \(A_{\rm eq}\Delta=-r,\ P\ge0\), [mn] | constrained global solve | columns and row moments couple; generic O(mn) repair unproved |
| Price certificate | outward min/max and interval dot products | independent tile reductions | valid input intervals and signed sums |

## 3. Proof and candidate mathematics
**PROVED (duality direction).** If \(A_i+B^-_j+H_id_{ij}\le c_{ij}\) for all \(i,j\), every feasible martingale \(P\) gives \(L:=\mu\cdot A+\nu\cdot B^-\le\langle c,P\rangle\); hence \(L\le V^-_0\). If \(A_i+B^+_j+H_id_{ij}\ge c_{ij}\), \(U:=\mu\cdot A+\nu\cdot B^+\ge V^+_0\). These are respectively a *sub-hedging* lower price for inf-MOT and a *super-hedging* upper price for sup-MOT. Neither transform by itself yields both tight ends of a price interval.

**PROVED (explicit O(epsilon), exact entropic optimizer).** Consider
\[
V_\varepsilon=\min_{P\in MT}\{\langle c,P\rangle+\varepsilon\,{\rm KL}(P\|\mu\otimes\nu)\},
\]
and assume an entropic optimizer has strictly positive density \(\rho_{ij}=P^\varepsilon_{ij}/(\mu_i\nu_j)\) with finite attained dual potentials satisfying
\(\rho_{ij}=\exp[(A_i+B_j+H_id_{ij}-c_{ij})/\varepsilon]\).
Then
\[
B^-_j=B_j-\varepsilon\max_i\log\rho_{ij},\quad
V_\varepsilon=\mu\cdot A+\nu\cdot B
\]
and, since \(\sum_i\mu_i\rho_{ij}=1\), \(1\le\max_i\rho_{ij}\le1/\mu_{\min}\) for each column. Therefore
\[
0\le V^-_0-L\le V_\varepsilon-L
=\varepsilon\sum_j\nu_j\max_i\log\rho_{ij}
\le\varepsilon\log(1/\mu_{\min}).
\]
This is an explicit finite-support uniform constant, **independent of the cost Lipschitz constant**. It assumes an *exact* optimal feasible Gibbs coupling and finite dual attainment; mere convex order can allow structural zeros and boundary degeneracy requiring a limit argument. Also **PROVED:** \(0\le V_\varepsilon-V^-_0\le\varepsilon\min(H(\mu),H(\nu))\), since the feasible KL is the mutual information \(I(X;Y)\).

**PROVED (inexact iterate identity and limitation).** For arbitrary finite \(A,B,H\), set \(Q_{ij}=\mu_i\nu_j\exp[(A_i+B_j+H_id_{ij}-c_{ij})/\varepsilon]\), \(T=\sum Q\), and \(\rho=Q/(\mu\nu)\). Its generalized-KL dual lower bound is \(D_\varepsilon=\mu\cdot A+\nu\cdot B+\varepsilon(1-T)\). The same transform has
\[
D_\varepsilon-L=\varepsilon\{1-T+\sum_j\nu_j\max_i\log\rho_{ij}\},
\]
and hence
\[
V^-_0-L \le (V_\varepsilon-D_\varepsilon)+
\varepsilon\{1-T+\sum_j\nu_j\max_i\log\rho_{ij}\}.
\]
The missing entropic dual suboptimality \(V_\varepsilon-D_\varepsilon\) is **not controlled by raw residual norms alone without additional conditioning/error-bound hypotheses**. An independently *feasible* \(P\) provides \(V_\varepsilon-D_\varepsilon\le J_\varepsilon(P)-D_\varepsilon\). Thus a small residual and an apparent Gibbs-plan 'gap' alone cannot certify primal optimality; \(L\) remains a rigorous lower bound irrespective of iterate feasibility once outward rounded.

**PROVED (max pricing needs its own optimization for a general tight bound).** For max-MOT solve the min-entropic problem with cost \(-c\). If its optimal positive density and dual satisfy the same qualifications, the negative of the lower transform for \(-c\) is an upper bound \(U\) for \(\sup c\), with
\[
0\le U-V^+_0\le\varepsilon\log(1/\mu_{\min}).
\]
A max-transform of the **min-\(c\)** entropic potentials is always dual feasible but **has no such tightness guarantee**: its upper-minus-lower transform is \(\varepsilon\sum_j\nu_j(\max_i\log\rho_{ij}-\min_i\log\rho_{ij})\), which can stay \(O(1)\) as \(\varepsilon\downarrow0\) when non-optimal edges have exponentially small weight. The robust route to both *tight* extremal prices is separate min-\(c\) and min-\((-c)\) solves. Note: a min dual lower bound is **not** a tight lower bound on the *max* MOT objective; a feasible primal coupling is needed for the opposite side of a fixed-direction optimization.

**PROVED (primal repair constraints).** Ordinary row/column rescaling as in Altschuler et al. preserves marginals but generally changes row martingale moments; it is not a valid MOT repair. On a small grid, a correction can be certified at the algebraic level by seeking \(\Delta\) with \(A_{\rm eq}\Delta=-A_{\rm eq}Q+b\) and \(Q+\Delta\ge0\), e.g. minimizing \(\|\Delta\|_1\) with HiGHS. Feasibility is guaranteed when the prescribed marginals are in convex order, but a close/nonnegative correction requires a conditioning or strict-feasibility assumption. An \(O(mn)\) universal algorithm or stable correction bound **is not established**. A HiGHS floating-point solution is a numerical oracle, not an exact rational feasibility certificate; for tiny rational fixtures, reconstruct and verify the equalities using rational arithmetic, or use outward interval residual enclosures with a proved corrective bound.

**PROVED (formal price interval).** Treat input floats as exact specified binary rationals, or enclose intended real input data by verified intervals. For every \(i,j\), use outward interval evaluation of \(t_{ij}=c_{ij}-A_i-H_i d_{ij}\) with endpoints \([t^-_{ij},t^+_{ij}]\). Choose \(\underline B_j=\min_i t^-_{ij}\), \(\overline B_j=\max_i t^+_{ij}\). Lower-round the signed weighted sum \(\mu\cdot A+\nu\cdot\underline B\) to obtain \(\underline L\le V^-_0\), or upper-round \(\mu\cdot A+\nu\cdot\overline B\) to obtain \(\overline U\ge V^+_0\). For inexact input masses, the dot products also need interval multiplication with sign awareness. Plain round-to-nearest fp64 is **not** a formally certified inequality; an empirically small \(10^{-11}\) transform error is an *oracle acceptance tolerance*, not a certificate margin.

**Epsilon selection:** for exact entropic *min* or *minus-cost min* pricing, allocate at most \(\delta/2\) to the transform error by choosing \(\varepsilon\le\delta/[2\log(1/\mu_{\min})]\) when \(\mu_{\min}<1\), and reserve the rest for optimization and numerical rounding. This is a precision target, **not** a convergence guarantee and not a prescription to push fp32 below its valid regime. The min-side Gibbs objective bias is separately bounded by \(\varepsilon\min(H(\mu),H(\nu))\).

**Corrected VISION 'Certification' paragraph (text for Architect; no unauthorized VISION-file block):**
> Given arbitrary cost-unit static and dynamic hedge candidates \(A_i,H_i\), the columnwise min-transform \(B^-_j=\min_i[c_{ij}-A_i-H_i(y_j-x_i)]\) produces a feasible sub-hedging dual and a lower bound on **min-MOT**. The max-transform yields a super-hedging dual and an upper bound on **max-MOT**. Tight extremes generally require separate solves with costs \(c\) and \(-c\). Formally certified floating-point bounds require outward-rounded/interval evaluation of candidates and weighted sums; ordinary fp64 values are numerical approximations, not formal certificates.

## 4. Oracle, observations and tolerances
Independent oracle: SciPy HiGHS primal LP with \(m+n+m\) equality constraints, NumPy fp64 exhaustive K3, exact fractions on the small rational fixture when a *formal* claim is made.

**OBSERVED (independent CPU NumPy 2.3.5 / SciPy 1.17.0, seed 20261130):** F4 \(x=(-1,1),\mu=(.5,.5),y=(-3,-1,1,3),\nu=(.25,.25,.25,.25),c=|y-x|\) gave HiGHS \((V^-_0,V^+_0)=(4/3,2)\). For seeded \(A=(-0.33319079,-1.05264321)\), \(H=(-1.79625987,0.06557475)\), K3 produced \(L=0.0690826920887\), \(U=5.792751923734\); maximum min-side violation and minimum max-side violation both zero in the fp64 algebraic check. The gap is deliberately large: arbitrary feasible dual transforms are **not** near-optimal. Architect's F3 observation \(V^-_0-L=0.1373\varepsilon\) is consistent with the **proved** \(\le\varepsilon\log2\) inequality but does not alone establish it.

**Suggested tolerances:** fp64 K3 vs NumPy exhaustive transform absolute \(10^{-11}\) on small unit-cost fixtures; HiGHS min/max discrepancy \(10^{-9}\) in objective for F4 and standard solver residual reporting. These are **numerical checks**, not machine-certified rounding. For a formally certified tiny F4, use exact rational masses/grid/cost and rational K3 hedge candidates (or outward intervals).

**Three minimal tests:** (1) F4 min/max direction and independent HiGHS values; (2) exact entropic F3 row/column-feasible optimizer and empirical \((V^-_0-L)/\varepsilon\le\log2\) for \(\varepsilon\in\{0.1,0.02\}\), using independent fp64 optimization, not merely residuals; (3) ordinary OT marginal balancing of a perturbed feasible F4 coupling demonstrably need not preserve its martingale moments. **Falsifiable predictions:** transformed exact optimizer's min gap never exceeds \(\varepsilon\log(1/\mu_{\min})\) under stated assumptions; a min-\(c\) iterate's max-transform can remain substantially loose while its min-transform becomes tight.

## 5. Cost hypotheses (not measured)
Each K3 min or max sweep costs \(\Theta(mn)\) candidate arithmetic and \(O(m+n)\) state plus tile scratch, with independent column reductions. A **second** regularized solve for \(-c\) roughly doubles solver work if both price extremes are needed; no GPU time estimate. A generic primal correction LP stores \(\Theta(mn)\) variables and incurs a global constraint solve, so it is a small-problem oracle, not an assumed large-grid kernel.

## 6. Decision
- **PROVED:** transform directions; exact entropic optimizer's \(\varepsilon\log(1/\mu_{\min})\) bound; inexact-iterate gap identity; separate \(-c\) optimization guarantee; interval certificate directions.
- **OBSERVED:** seeded F4 HiGHS/K3 check; Architect F3 data explicitly external.
- **CONJECTURE:** a useful near-linear or O(mn) general martingale-preserving rounding method may exist under additional interiority/conditioning assumptions; none is accepted here.
- **RESEARCH_BLOCKED:** general O(mn) primal repair and formal fp64-only certificate. Bounded check: rational F4 and a 2x3 strictly feasible fixture, attempt a small \(\ell_1\) LP correction, verify constraints exactly after rational reconstruction, compare interval and ordinary fp64 K3 signs.
- **Handoff Issue:** #5.
