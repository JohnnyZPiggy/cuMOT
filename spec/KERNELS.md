# K1–K4 Mathematical Kernel Contract (Issue #6 complete revision)

**Problem and units.** \(x[m],y[n]\), strictly positive probability vectors \(\mu[m],\nu[n]\), one period, \(d_{ij}=y_j-x_i\), entropic \(\varepsilon>0\). Standard API requires unit-spread normalized \(x,y\) and unit-maximum nonzero cost: for original \(L_y=\max y-\min y>0\), \(C=\max_{ij}|c_{ij}|>0\), \(x'= (x-a)/L_y,\ y'=(y-a)/L_y,\ c'=c/C,\ \varepsilon'=\varepsilon/C\), and cost-unit dynamic hedge \(H'=H L_y/C\). Original prices equal \(C\) times normalized prices. Exceptional \(L_y=0,C=0\) use separate trivial/reference semantics. In the rest of this file all symbols are normalized. Define \(D=\max_{ij}|d_{ij}|>0\), **not** \(\max(1,\max|d|)\), to make \(r_i^{mart}/(\mu_iD)\) invariant under unit changes. No stored \(m\times n\) plan.

**Density convention.** Dimensionless potentials \(\phi[m],\psi[n],h[m]\), \(u_{ij}=\phi_i+\psi_j+h_id_{ij}-c_{ij}/\varepsilon\), \(\pi_{ij}=\mu_i\nu_j e^{u_{ij}}\). Hence \(\log\pi_{ij}=\log\mu_i+\log\nu_j+u_{ij}\). Cost-unit potentials are \(A=\varepsilon\phi,\ B=\varepsilon\psi,\ H=\varepsilon h\). fp64 reference is NumPy max-shifted LSE plus direct constrained HiGHS LP on tiny fixtures. fp32 tolerances below only compare arithmetic on **identical already-quantized inputs**; fp64 comparison to original unquantized scientific inputs is separate.

## K1 — weighted online LSE and ordered SISTA
**Inputs:** \(x[m],y[n],\log\mu[m],\log\nu[n],\phi[m],\psi[n],h[m],\varepsilon,c(x,y)\). **Outputs:** \(s^{col}[n]\) and \(s^{row}[m]\), each in its own pass.
\[
s_j^{col}=\operatorname{LSE}_i(\log\mu_i+u_{ij}),\qquad
s_i^{row}=\operatorname{LSE}_j(\log\nu_j+u_{ij}).
\]
**SISTA order:** compute COL and update \(\psi_j\gets\psi_j-s_j^{col}\); recompute ROW at the **updated** \(\psi\), then set \(\phi_i\gets\phi_i-s_i^{row}\). During the ROW pass, form signed \(S_{1,i}\) as in K2 and use **\(R_i=S_{1,i}/S_{0,i}\)** after row normalization for SISTA's \(h_i\gets h_i-\tau R_i\); \(R_i\) is conditional, not multiplied by \(\mu_i\). **Two full pair passes per sweep** when K1 and the martingale gradient are fused.

A partial summary \((a,S_0)\) represents \(\sum e^z=e^aS_0\); merge disjoint tiles at \(a'=\max(a_A,a_B)\), \(S'_0=e^{a_A-a'}S_{0,A}+e^{a_B-a'}S_{0,B}\). Exact-arithmetic associativity, not floating-point bitwise associativity. fp64 reference uses direct max-shifted row/column LSE. **Tolerance:** fp64 absolute \(10^{-11}\) for finite \(|s|\le50\); conditional fp32 absolute \(5\times10^{-5}\) for \(n\le1024\), \(|z|\le30\), and a passed exponent-formation screen. No uniform fp32 small-\(\varepsilon\) claim.

## K2 — stable row moments and Newton order
**Inputs:** K1 data, fixed \(\psi\); **outputs:** per-row reduced \(f[m]\) (row LSE without \(\phi_i\), so \(\log M_{0,i}=\phi_i+f_i\); the standalone `k2` hook returns \(f\)), \(g[m],v[m]\), or scaled \((a,S_0,S_1,S_2)\).
With \(z_{ij}=\log\nu_j+u_{ij}\), \(a_i=\max_jz_{ij}\),
\[
S_{r,i}=\sum_j e^{z_{ij}-a_i}d_{ij}^r\ (r=0,1,2),\quad
p_{ij}=e^{z_{ij}-a_i}/S_{0,i},\quad
g_i=S_{1,i}/S_{0,i},\quad
v_i=\sum_jp_{ij}(d_{ij}-g_i)^2.
\]
The \(S_r\) tile summaries merge by K1's rescaling for every \(r\), signed for \(r=1\). Use centered variance or mathematically equivalent weighted centered merge, rather than the cancellation-prone \(S_2/S_0-g_i^2\) near concentration.

**Newton-SISTA row step (mandatory; one sign-safeguarded Newton step per row per sweep, Issue #18).** After COL, fix \(\psi\) and let \(f_i(t)=\operatorname{LSE}_j(\log\nu_j+\psi_j+td_{ij}-c_{ij}/\varepsilon)\), so \(f_i'=g_i\), \(f_i''=v_i\) (finite interior root requires \(\min y<x_i<\max y\)). (a) One K2 pass at the old \(h_i\) returns \(f_i(h_i)\), \(g_i\), \(v_i\). If \(|g_i|\le10^{-13}D\) or \(v_i=0\), keep \(h_i\) (numerical stationarity, not an exact root). (b) Otherwise \(q=-g_i/v_i\), \(\alpha_0=\min(1,\Delta/|q|)\) with \(\Delta=10^4\); for \(k=0,\dots,60\) one K2 pass at \(t=h_i+2^{-k}\alpha_0q\) returns \(g_i(t),f_i(t)\); accept the first \(t\) with \(\operatorname{sign}g_i(t)=\operatorname{sign}g_i\) or \(g_i(t)=0\) (compare signs, never the product) and set \(h_i\gets t\); if none is accepted keep \(h_i\). (c) **Then** set \(\phi_i\gets-f_i(h_i)\) from the accepted trial pass, or from pass (a) if \(h_i\) was kept; no extra row pass. Reversing the \(h\) step and the row normalization is generally not equivalent. **PROVED (exact arithmetic):** an accepted \(t\) lies between \(h_i\) and the root \(t_i^*\), so \(f_i(t)<f_i(h_i)\) for \(t\ne h_i\) and (c) restores row normalization; under unit spread \(v_i\le1/4\), so \(|g_i|>10^{-13}D\) gives \(|h_i-t_i^*|\ge4|g_i|>2\cdot10^{-13}\), while the smallest trial step is \(2^{-60}\min(|q|,\Delta)<9\cdot10^{-15}\), hence (b) always accepts some trial; \(\lambda=(t-h_i)/(t_i^*-h_i)>1/2\) whenever the first trial overshoots. **Not proved:** a fixed fraction of the exact row decrease (a first-trial Newton undershoot can remove an arbitrarily small fraction: Mentor counterexample in #40, ratio \(4.5\times10^{-6}\) at \(R=10^6\)) and global convergence of the implemented scheme (**CONJECTURE**; **OBSERVED** 360/360 random problems, seeds 1000–1119, \(\varepsilon\in\{1,0.1,0.02\}\), raw tolerance \(10^{-12}\), 2.57 K2 passes per row per sweep, NumPy 2.5.3). **PROVED (exact arithmetic, qualified; Mentor #41 2026-12-01, Architect-checked):** if a strictly positive martingale coupling exists, \(\varepsilon\) is fixed and the affine gauge is fixed, dual sublevel sets are compact; there an accepted step moves a fraction \(\beta\ge\min(1/2,v_{\min}/v_{\max},\Delta/R)>0\) of the root distance (\(R\ge|h_i-t_i^*|\)), hence by convexity removes \(\ge\beta\) of the row gap, and with zero skip threshold and unlimited halvings the cyclic scheme converges. The \(10^{-13}D\) threshold and the 60-halving cap are outside this statement. Without a strictly positive coupling no finite optimum exists, e.g. \(x=(\tfrac14,\tfrac34),\mu=(\tfrac12,\tfrac12),y=(0,\tfrac12,1),\nu=(\tfrac14,\tfrac12,\tfrac14)\) (equal \(\mathbb E|X-\tfrac12|=\mathbb E|Y-\tfrac12|\) forces zero cross mass): **OBSERVED** reference `newton_sista`, \(\varepsilon=0.1\): \(|h_i|=1.85,4.01,5.60\) after 100, 1000, 5000 sweeps. The exact-root `reference/mot.py` `newton_sista` remains the fp64 oracle for the fixed point. The row-normalized martingale mass residual is \(\mu_i g_i\). fp64 reference: weighted normalized moments and centered second moment. **Tolerance:** fp64 absolute \(10^{-11}D\) for \(g\) and \(10^{-11}D^2\) for \(v\), on small nondegenerate fixtures; conditional fp32 absolute \(5\times10^{-5}D\), \(5\times10^{-5}D^2\) for \(n\le1024,|z|\le30,v\ge10^{-4}D^2\), no severe exponent cancellation. Signed acceptance and small variance require fp64 or a documented loss-of-precision status.

## K3 — cost-unit price transforms
**Inputs:** \(x[m],y[n],c,\mu[m],\nu[n],A[m],H[m]\), all in normalized **cost units**; **outputs:** \(B^-[n],L\) and/or \(B^+[n],U\).
\[
B_j^-=\min_i(c_{ij}-A_i-H_id_{ij}),\quad L=\mu^\top A+\nu^\top B^-\le\inf_{\pi\in MT}\langle c,\pi\rangle;
\]
\[
B_j^+=\max_i(c_{ij}-A_i-H_id_{ij}),\quad U=\mu^\top A+\nu^\top B^+\ge\sup_{\pi\in MT}\langle c,\pi\rangle.
\]
Use \(A=\varepsilon\phi,H=\varepsilon h\) from a solver but **recompute** \(B^\pm\). fp64 reference: exhaustive min/max and weighted sums. **Numerical tolerance:** absolute \(10^{-11}\) versus fp64 reference for small finite unit-cost fixtures. **Formal certificate:** fp64 by itself is not enough; use outward interval/directed rounding through all candidate expressions, extrema and signed weighted sums (including input-data intervals). **Direction test F4**: \(x=(-1,1)\), \(\mu=(1/2,1/2)\), \(y=(-3,-1,1,3)\), \(\nu=(1/4,1/4,1/4,1/4)\), \(c=|y-x|\): independent HiGHS \(\inf=4/3\), \(\sup=2\). Compare in the same (unscaled or appropriately rescaled) cost units. The prior F3 has equal min and max and cannot detect reversed direction.

## K4 — scaled residuals and generalized-KL dual
**Inputs:** K1 state and marginals; **outputs:** \(r^{row}[m],r^{col}[n],r^{mart}[m]\), scalar normalized maxima, \(D_\varepsilon\). A solve reports converged only if all K4 outputs are finite (IEEE `fmax` drops NaN; a NaN anywhere in \(\pi\) reaches \(D_\varepsilon\) through \(\sum_{ij}\pi_{ij}\)).
\[
r_i^{row}=\sum_j\pi_{ij}-\mu_i,\quad
r_j^{col}=\sum_i\pi_{ij}-\nu_j,\quad
r_i^{mart}=\sum_j\pi_{ij}d_{ij},
\]
\[
e_r=\max_i|r_i^{row}|/\mu_i,\quad
e_c=\max_j|r_j^{col}|/\nu_j,\quad
e_m=\max_i|r_i^{mart}|/(\mu_iD).
\]
The exact dual objective for the **generalized-KL** primal \(\sum_{ij}[\pi_{ij}\log(\pi_{ij}/(\mu_i\nu_j))-\pi_{ij}+\mu_i\nu_j]\) is
\[
D_\varepsilon=\varepsilon\bigl(1+\mu^\top\phi+\nu^\top\psi-\sum_{ij}\pi_{ij}\bigr).
\]
Generalized KL equals ordinary KL **on feasible unit-mass couplings**; off-feasibility the dual is still valid but the Gibbs plan is not a certified primal. Use positive LSE and signed martingale summations; do not evaluate the 'residual' as \(\sum p(d-g)\equiv0\). fp64 reference: direct weighted reductions on original inputs. **Tolerance:** fp64 absolute \(10^{-11}\) for each unscaled residual and for dual scalar on small finite unit-cost fixtures; final \(\max(e_r,e_c,e_m)\le10^{-10}\) is an **fp64 audit target with max-sweep cap**, not a compulsory pass/fail or exact-feasibility certificate. fp32 diagnostics are provisional and have no universal \(3\times10^{-5}\) stopping floor.

## Precision/acceptance gate (applies to K1/K2/K4)
For cost-unit operands, an fp32 exponent-formation risk screen is \(\eta_{\rm form}\sim\gamma_6\max_{ij}(|A_i|+|B_j|+|H_i d_{ij}|+|c_{ij}|)/\varepsilon\), **plus original-input quantization and cost-evaluation errors**. Set a conservative **screen** \(\eta_{\rm form}\le10^{-5}\) for the conditional fp32 tolerance, not a claimed theorem or a fixed \(10^{-4}\) epsilon floor. If it fails, promote original state/coordinates/cost evaluation and \(z\) formation to fp64, with fp32 exp only if separately oracle-checked; merely casting fp32-stored potentials to fp64 cannot recover lost information. Double-float is unverified, not mandatory. Nominal T4/L4 fp64 arithmetic peak is ~1/32 fp32; real latency is unmeasured. Preserve enough precision of stored \((A,B,H)\) for any fp64 polish and do not promise that an audit of a rounded fp32 state reaches \(10^{-10}\).

**Minimal tests (three only):** (1) seeded 4x5 Newton-then-row-normalize correctness vs reversed order; (2) seeded 1024-term small-\(\varepsilon\) storage-quantization, max-shift LSE and signed moment test against fp64 original and fp64 quantized-input oracles; (3) K3 F4 min/max direction against independent HiGHS. No GPU result is claimed.
