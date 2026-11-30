# Research Note — fp32 numerical contract for entropic MOT

**Issue:** #6 · **Sources:** Blanchard–D. Higham–N. Higham, *Accurately Computing the Log-Sum-Exp and Softmax Functions*, IMA J. Numer. Anal. 41 (2021), 2311–2330, https://arxiv.org/abs/1909.03469; SISTA https://arxiv.org/abs/2610.26504 · **Decision:** RESEARCH_READY for conditional fp32 iteration with fp64 audit; RESEARCH_BLOCKED for unconditional small-epsilon fp32 accuracy.

## 1. Problem
For each row or column let \(z_j\) be the *weighted* log-kernel term, \(S=\sum_{j=1}^n e^{z_j}\), \(p_j=e^{z_j}/S\), \(g=\sum_jp_jd_j\), \(v=\sum_jp_j(d_j-g)^2\), \(d_j=y_j-x_i\), \(D=\max(1,\max_j|d_j|)\). The log-plan convention is \(u_{ij}=\phi_i+\psi_j+h_i d_{ij}-c_{ij}/\varepsilon\), \(\pi_{ij}=\mu_i\nu_j e^{u_{ij}}\). Either form \(z=\log\nu+u\) (row) or \(z=\log\mu+u\) (column), not unweighted \(u\) alone. Scientific accuracy is assessed against fp64 on original data; arithmetic fidelity is assessed against fp64 evaluating the *same quantized fp32 inputs*.

## 2. Structure
| Candidate | Equation / output | Parallelism | Numerical obstacle |
|---|---|---|---|
| Online weighted LSE (K1) | \(\log S=\alpha+\log\sum e^{z-\alpha}\); scalar/row or column | independently tiled reductions | exponent formation, reduction rounding |
| Signed residual (K2/K4) | \(g=\sum p d\) | independent rows | cancellation as \(g\to0\) |
| Newton variance (K2) | \(v=\sum p(d-g)^2\) | row reduction (second pass or online centered merge) | \(E[d^2]-E[d]^2\) loses digits |
| Cost transform (K3) | min/max of cost-unit affine values | independent columns | price certification needs outward arithmetic |

## 3. Tensor formulation and error analysis
**PROVED (exact arithmetic):** Partial summaries \((a,S_0,S_1,S_2)\) for a disjoint tile represent \(S_r=\sum_j e^{z_j-a}d_j^r\), \(r=0,1,2\), \(a=\max_j z_j\). Merge summaries with \(a'=\max(a,b)\), \(S'_r=e^{a-a'}S_r^{(A)}+e^{b-a'}S_r^{(B)}\). This is associative *as a representation of the sums*, not bitwise associative in fp32; the identity is \((-\infty,0,0,0)\). \(S_1\) may be signed. The correct outputs are \(\log S=a+\log S_0\), \(g=S_1/S_0\), \(E[d^2]=S_2/S_0\).

**PROVED (conditional rounding bound):** Let \(u_{32}=2^{-24}\) and \(\gamma_k=ku_{32}/(1-ku_{32})\) for \(ku_{32}<1\). If the *terms are already formed exactly* and floating additions satisfy the standard rounding model without under/overflow, sequential reduction obeys \(|\widehat{\sum a_j}-\sum a_j|\le\gamma_{n-1}\sum|a_j|\); balanced pairwise reduction obeys the same with \(\gamma_{\lceil\log_2n\rceil}\). For \(n=1024\) these are \(6.10\cdot10^{-5}\) and \(5.96\cdot10^{-7}\); at \(n=10^5\), \(5.996\cdot10^{-3}\) and \(1.013\cdot10^{-6}\), respectively. These are **summation-only** bounds, not full-kernel bounds. Kahan compensation can improve the summation term but not wrong \(z\), inaccurate exp, or small-\(\varepsilon\) cancellation; fp64 signed accumulation is preferred in the final audit.

**PROVED:** If \(\|\widehat z-z\|_\infty\le\eta\), exact LSE is 1-Lipschitz in the infinity norm, and exact softmax probabilities satisfy
\[
|\operatorname{LSE}(\widehat z)-\operatorname{LSE}(z)|\le\eta,\quad
\|\widehat p-p\|_1\le\min\{2,e^{2\eta}-1\},\quad
|\widehat p\cdot d-p\cdot d|\le D\min\{2,e^{2\eta}-1\}.
\]
These statements concern **exact softmax on perturbed inputs**; exp, normalization, product and accumulation add separate rounding terms. For a signed fp32 reduction of formed \(p_jd_j\), the summation-only *absolute* error is at most \(\gamma_k\sum|p_jd_j|\le\gamma_kD\). A relative error bound against a near-zero martingale residual is impossible without extra assumptions.

**PROVED:** If cost-unit potentials \(A=\varepsilon\phi,B=\varepsilon\psi,H=\varepsilon h\) are used, \(z=(A+B+Hd-c)/\varepsilon\). Forming the numerator in fp32 incurs a worst-case \(O(u_{32}C/\varepsilon)\) exponent error for \(C\) a scale of the individual cost-unit terms (unless cancellation is specially handled). Max-shifted exp prevents large-*positive* exponent overflow but cannot repair this loss. Tail terms with \(z_j-\max z\) below roughly \(-87\) (normal-only/FTZ) or \(-104\) (gradual subnormal) may be lost in fp32; if omitted normalized probability mass is \(\delta\), renormalization perturbs \(p\) in \(\ell_1\) by \(2\delta\) (**PROVED**). A computed row mean cannot be "centered at itself" and then called the martingale residual: \(\sum p(d-g)=0\) identically. Compute \(\sum p d\) with a stable **signed** reduction. Compute Newton variance as the *nonnegative* centered second moment (or mathematically equivalent weighted Welford), not the raw difference of second and squared first moments when \(v\ll E[d^2]\).

## 4. Independent oracle, observations, acceptance envelope
Independent oracle: NumPy fp64 max-shifted LSE, normalized mean, centered variance, signed residual; on tiny feasible MOT fixtures, HiGHS checks constraint feasibility and prices. **OBSERVED, CPU NumPy 2.3.5 / SciPy 1.17.0, RNG seed 20261130:** for \(n=1024\), \(y_j\) evenly spaced \([-1,1]\), \(c=y^2\), \(\xi_j\sim N(0,1)\), true \(B_j=c_j+\varepsilon\xi_j\), naive fp32 \(z_j=(\mathrm{float32}(B_j)-\mathrm{float32}(c_j))/\mathrm{float32}(\varepsilon)\):
| \(\varepsilon\) | max \(|z-\xi|\) | \(\|p_{32}-p_{64}\|_1\) |
|---|---:|---:|
| \(10^{-2}\) | \(5.77\times10^{-6}\) | \(9.62\times10^{-7}\) |
| \(10^{-4}\) | \(5.69\times10^{-4}\) | \(9.45\times10^{-5}\) |
| \(10^{-6}\) | \(5.71\times10^{-2}\) | \(9.50\times10^{-3}\) |
| \(10^{-8}\) | \(5.72\) | \(1.52\) |

**OBSERVED, same seed:** separate \(n=1024\) nondegenerate moment-root fixture (\(y\) evenly spaced \([-1.3,1.7]\), \(x=0.13\), \(\psi_j=0.03N(0,1)\), cost \(d^2\), \(\varepsilon=0.2\)) yields fp64 \(g=-2.31\cdot10^{-16}\), fp32 signed reduction \(g_{32}=0\), but fp64 recomputation *on the fp32 probability vector* gives \(g=-1.99\cdot10^{-9}\). **OBSERVED, deterministic two-point fixture:** for \(d=(1,2)\) and \(p=\mathrm{softmax}(0,-20)\), fp32 raw \(E[d^2]-E[d]^2=0\), while fp32 centered variance is \(2.0611537\cdot10^{-9}\), matching fp64 \(2.0611536\cdot10^{-9}\).

**Acceptance proposal, not a universal theorem:** On finite inputs with \(n\le1024\), \(|z_j|\le30\), no severe cost-unit cancellation, variance \(\ge10^{-4}D^2\), compare K1/K2 outputs to fp64 **on the same fp32 inputs** at \(5\cdot10^{-5}\) absolute for log-normalizers (after accounting for output magnitude) and \(5\cdot10^{-5}D^r\) for normalized \(r\)-th moments. For small fp64 oracle fixtures use \(10^{-11}\) absolute. Outside this envelope use the perturbation/summation bounds above and empirical fp64 checks, **not** a blanket \(3\cdot10^{-5}\) fp32 guarantee. In particular a small-\(\varepsilon\) numerical regime where \(u_{32}C/\varepsilon\) is comparable to the desired exponent/residual accuracy must trigger fp64 recomputation or a research blocker; do not claim fp32 certification.

**Three essential tests:** (1) seeded 1024-term K1/K2 partial-merge vs independent fp64 oracle, including the \(d=(1,2)\), softmax \((0,-20)\) variance edge; (2) near-martingale-root signed K4 residual recomputed in fp64 (fp32 zero does not imply exact feasibility); (3) the seeded \(B=c+\varepsilon\xi\) small-\(\varepsilon\) cancellation case must fail a falsely universal fp32 tolerance, or switch to a numerically justified alternative. **Falsifiable prediction:** with cost-unit fp32 formation, as \(\varepsilon\) decreases at fixed \(C\), the log-weight error grows approximately like \(u_{32}C/\varepsilon\) until rounding saturation; max-shifted exponentials alone do not remove it.

## 5. Cost hypotheses (not measured)
Balanced partial merges need \(O(mn)\) work, \(O(m+n)\) persistent state plus tile scratch. Pairwise aggregation reduces rounding depth from \(O(n)\) to \(O(\log n)\); it does not reduce the pairwise evaluation count or logarithm/exponential hardware cost. A second pass for centered variance costs another \(O(n)\) per row; compensated and fp64 reductions may cost more and must be justified against fp64 oracle, not asserted faster. An \(\varepsilon\)-continuation warm start (e.g. halving \(\varepsilon\), retaining cost-unit \(A,B,H\)) is a **CONJECTURE** for iteration count/stability, not a proof of accuracy.

## 6. Decision
- **PROVED:** exact associative scaled-tile merge, conditional standard floating-point summation bounds, LSE/softmax perturbation bounds, impossibility of uniform near-zero relative residual accuracy, and centered-variance identity.
- **OBSERVED:** seeded fp32/fp64 cancellation and variance experiments above; CPU only.
- **CONJECTURE:** pairwise fp32 sufficient for usual moderate \(\varepsilon\), while fp64 or compensated signed reductions pay off near convergence.
- **RESEARCH_BLOCKED:** an unconditional fp32 numerical contract at arbitrary \(C/\varepsilon\). Bounded validation: the three CPU tests in Section 4; decide fp64 promotion only if the small-\(\varepsilon\) fixture violates the conditional numerical envelope.
- **Handoff Issue:** #6. Do not treat a residual check or price transform in ordinary fp64 as a formally outward-rounded certificate.
