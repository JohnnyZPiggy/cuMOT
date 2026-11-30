# Research Note — Numerical precision and row-update order

**Issue:** #6 · **Sources:** [Blanchard, D. Higham & N. Higham (2021)](https://arxiv.org/abs/1909.03469); [Bifronte–Ley–Sylvestre, SISTA (2026)](https://arxiv.org/abs/2610.26504) · **Decision:** RESEARCH_READY for conditional fp32 iterations and fp64 audits; RESEARCH_BLOCKED for any unconditional small-epsilon fp32 guarantee.

## 1. Problem
Use positive marginals \(\mu[m],\nu[n]\), \(\varepsilon>0\), \(d_{ij}=y_j-x_i\), dimensionless state \((\phi[m],\psi[n],h[m])\), log density \(u_{ij}=\phi_i+\psi_j+h_i d_{ij}-c_{ij}/\varepsilon\), and \(\pi_{ij}=\mu_i\nu_j e^{u_{ij}}\). Row log weights are \(z_{ij}=\log\nu_j+u_{ij}\). The normalized row mean is \(g_i=\sum_jp_{ij}d_{ij}\), variance \(v_i=\sum_jp_{ij}(d_{ij}-g_i)^2\). Compare numerical arithmetic on *identical quantized inputs* separately from accuracy against the original fp64 problem.

## 2. Structure
| Candidate | Math and shape | Parallelism | Obstacle |
|---|---|---|---|
| Weighted online LSE | \((a,S_0)\) per tile; row [m] / column [n] | independent tiles; associative exact merge | input cancellation before exp |
| Fused SISTA row | \(s_i=\log\sum_j e^{z_{ij}}\), \(g_i=S_1/S_0\) [m] | independent rows | signed moment near zero |
| Newton row | \(h_i\gets h_i-g_i/v_i\); then normalize \(\phi_i\) | independent rows | ill-conditioned small \(v_i\); update order |
| Cost transform | fp64 min/max [n] | independent columns | outward rounding for genuine certificates |

There is no independent row update for the **column** marginal; full passes remain \(\Theta(mn)\).

## 3. Tensor formula, proofs, and three precision choices
**PROVED (order).** At fixed column potential \(\psi\), \(p_{ij}=e^{z_{ij}}/\sum_ke^{z_{ik}}\) is independent of \(\phi_i\). Thus Newton solves \(g_i(h_i)=0\) **before** updating \(\phi_i\), and only then sets \(\phi_i\gets\phi_i-\log\sum_j e^{z_{ij}(h_i^{new})}\). Reversing these operations can leave row masses unnormalized. Plain SISTA instead normalizes \(\phi\) first and its next martingale gradient is the **pre-normalization** \(S_1/S_0\), which can be fused in the same ROW pass (one COL + one ROW pass per sweep).

**PROVED (summary algebra).** With \(a=\max z\), \(S_r=\sum e^{z-a}d^r\) for \(r=0,1,2\), disjoint tiles \(A,B\) merge at \(a'=\max(a_A,a_B)\) using \(S'_r=e^{a_A-a'}S_{r,A}+e^{a_B-a'}S_{r,B}\); exact-arithmetic associativity follows by reconstructing \(\sum e^z d^r\). The signed \(S_1\) is vulnerable to cancellation. Near concentration use a weighted centered second moment, not \(S_2/S_0-(S_1/S_0)^2\). Balanced pairwise fp32 summation of already-formed terms has standard error factor \(\gamma_{\lceil\log_2 n\rceil}\), where \(\gamma_k=ku_{32}/(1-ku_{32})\), \(u_{32}=2^{-24}\). This **does not** bound errors from forming \(z\) or computing exp.

**PROVED (storage obstruction).** With cost-unit \(A=\varepsilon\phi,B=\varepsilon\psi,H=\varepsilon h\), \(z=\log\nu+(A+B+Hd-c)/\varepsilon\). If \(A,B,H,c,x,y\) were first quantized to fp32, converting them to fp64 *before* evaluating \(z\) does not recover their discarded bits. A standard fp32-screening estimate is
\[
\eta_{\rm form}\lesssim\gamma_6\frac{\max_{ij}(|A_i|+|B_j|+|H_i d_{ij}|+|c_{ij}|)}{\varepsilon}
+\frac{\text{input quantization/cost-evaluation errors}}{\varepsilon}.
\]
This is a screening scale, **not** a universal deterministic bound without an explicit arithmetic model, valid input intervals and controlled under/overflow. For exact softmax of perturbed \(z\), \(\|p(z+\delta)-p(z)\|_1\le\min(2,e^{2\|\delta\|_\infty}-1)\); so to reserve \(2\times10^{-5}\) of an intended \(5\times10^{-5}\) budget for exponent formation, use \(\eta_{\rm form}\lesssim10^{-5}\), not the unsupported universal \(\varepsilon/C\ge10^{-4}\). For \(\max\sum|\text{terms}|\approx C\), \(\gamma_6\approx3.5763\times10^{-7}\), this conservative screen means \(C/\varepsilon\lesssim28\), or \(\varepsilon/C\gtrsim0.036\); cancellation and coordinate quantization can require an earlier switch. It is **not** an accuracy theorem for every GPU exp implementation.

**Option (a), fp64 formation + fp32 exp:** justified only if the **state, coordinates and cost evaluation retain sufficient precision** (fp64 or proved compensated input representation). Promoting *already quantized* fp32 operands does not solve the problem. LSE still has fp32 exp/accumulation error; fp64 candidate formation can be expensive on T4/L4 (nominal peak fp64 arithmetic 1/32 of fp32), with no measured cuMOT throughput. This is the simplest dependable promotion.

**Option (b), double-float (hi/lo fp32):** can retain more bits if *all* large canceling quantities, including cost and coordinate-derived terms, have meaningful hi/lo parts and their error-free transforms/multiplications are correctly specified. Extra operations, registers and renormalization are required; without such a proof, **CONJECTURE** that it beats (a), not M1's default.

**Option (c), fp32 \(\varepsilon\)-continuation then fp64 polish:** a useful **CONJECTURE** for speed, but an \(\varepsilon/C\approx10^{-4}\) floor does not meet the stated fp32 accuracy envelope. A final fp64 solve/audit is necessary, and its CPU \(\Theta(mn)\) workload is not negligible for large inputs; continuation alone supplies no certificate.

**Recommendation (conditional design, not measured):** M1 defaults to fp32 storage/online reductions only while a conservative \(\eta_{\rm form}\le10^{-5}\) screen AND the fp64 audit satisfy the error budget. Upon failure, use (a) with *precision-preserved state and inputs*, and retain fp32 exp only where measured against the fp64 oracle. Do not adopt (b) until a bounded arithmetic oracle shows improvement; do not silently keep lowering \(\varepsilon\) in (c). \(C/\varepsilon\) is an estimate, not a universal switch: the actual cancellation scale \(\max\sum|\text{terms}|/\varepsilon\) controls risk. A large value or an unsatisfied audit is a **RESEARCH_BLOCKED** precision regime for the fp32 solver.

## 4. Oracle and tolerance
NumPy fp64 for LSE, row mean, centered variance and K4 residual; SciPy HiGHS for small MOT prices. With \(L_y=\max y-\min y>0\), \(C=\max_{ij}|c_{ij}|>0\), normalize \(x,y\mapsto(x,y)/L_y\), \(c,\varepsilon\mapsto(c,\varepsilon)/C\), and cost-unit \(H\mapsto H L_y/C\) (price re-scaled by \(C\)); shift coordinates arbitrarily by the same origin. Define \(D=\max_{ij}|d_{ij}|>0\) *in the normalized grid*; use \(e_m=\max_i|r_i^{mart}|/(\mu_iD)\), which is invariant to coordinate-unit changes. Degenerate \(L_y,C,D=0\) need a separate trivial/reference path, not a hidden \(\max(1,\cdot)\) normalization.

**OBSERVED (independent CPU NumPy 2.3.5, seed 20261130; different fixture from Architect's #6 reproduction):** for \(n=1024\), \(c_j=(j/1023)^2\), \(\xi_j\sim N(0,1)\), \(B_j=c_j+\varepsilon\xi_j\), converting \(B,c\) to fp32 and subtracting **in fp64** gave max \(|z-\xi|\) \(5.77\times10^{-6},5.50\times10^{-4},5.86\times10^{-2},5.95\) at \(\varepsilon=10^{-2},10^{-4},10^{-6},10^{-8}\). Thus fp64 subtraction of already-fp32 operands demonstrably fails the repair; the Architect's separate seeded values and Newton order counterexample are consistent, not competing reproductions.

**Proposed tolerances (not GPU promises):** K1 fp64-vs-fp64 NumPy absolute \(10^{-11}\) for \(|s|\le50\); K2 fp64-vs-NumPy absolute \(10^{-11}D\) for mean and \(10^{-11}D^2\) for centered variance; fp32-vs-fp64 on identical quantized inputs \(5\times10^{-5}\) absolute LSE, \(5\times10^{-5}D\) mean, \(5\times10^{-5}D^2\) variance for \(n\le1024,|z|\le30,v\ge10^{-4}D^2\), no severe cancellation. Scientific accuracy against original fp64 inputs is a **separate** test. Final K4 target \(10^{-10}\) scaled residual is an aspirational fp64 *audit target with iteration cap*, never a required pass/fail or proof of exact feasibility.

**Three tests:** (1) seeded 4x5 Newton row-order comparison (correct order vs reversed) with fp64 oracle; (2) seeded n=1024 small-\(\varepsilon\) quantization / fp64-formation counterexample; (3) near-zero signed residual and centered-variance versus fp64. **Falsifiable prediction:** fp64 formation from unchanged fp32 operands retains the \(O(u_{32}C/\varepsilon)\) error, while fp64 **preserved** operands remove that specific term, leaving transcendental/reduction errors.

## 5. Cost hypotheses (not measured)
Both SISTA passes are \(\Theta(mn)\); Newton-SISTA is one COL, repeated row-moment Newton passes, then a row normalization. Every extra fp64 pairwise operation is particularly costly under T4/L4's low nominal fp64 throughput; no device time is inferred from the FLOP ratio. No persistent \(m\times n\) plan.

## 6. Decision
- **PROVED:** row-order/fused SISTA formulas; partial-summary merge; storage-precision obstruction; \(D\)-normalized moment invariance; perturbation inequality.
- **OBSERVED:** independently seeded fp32 storage experiment; Architect's separate 4x5 reversed-row-order failure and 50x100 outer-sweep counts are external observations, **not** independently remeasured here.
- **CONJECTURE:** (a) is the best precise fallback on T4/L4 despite slower fp64 arithmetic; exact latency awaits device experiment; double-float advantage is unverified.
- **RESEARCH_BLOCKED:** strict fp32 accuracy at large \(C/\varepsilon\) without precision-preserved inputs. Bounded CPU experiment: the three oracle tests in Section 4.
- **Handoff Issue:** #6.
