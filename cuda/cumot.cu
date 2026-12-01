#include "cumot.h"
#include <cuda_runtime.h>
#include <cmath>
#include <vector>
#include <algorithm>

constexpr int THREADS = 256;
struct Summary { double a, s, t; };

__device__ Summary merge(Summary a, Summary b) {
    if (a.s == 0) return b;
    if (b.s == 0) return a;
    double top = fmax(a.a, b.a), wa = exp(a.a - top), wb = exp(b.a - top);
    return {top, wa * a.s + wb * b.s, wa * a.t + wb * b.t};
}

// One block owns one potential; updates occur only after all reads in that block.
__global__ void pairs(int m, int n, const double *x, const double *y,
    const double *lm, const double *ln, double *phi, double *psi, double *h,
    int cost, double scale, double eps, int row, int update, int audit,
    double *mass, double *moment) {
    __shared__ Summary partial[THREADS];
    int index = blockIdx.x, tid = threadIdx.x;
    Summary state = {-INFINITY, 0, 0};
    for (int k = tid; k < (row ? n : m); k += THREADS) {
        int i = row ? index : k, j = row ? k : index;
        double d = y[j] - x[i], c = scale * (cost ? d * d : fabs(d));
        double z = (row ? ln[j] : lm[i]) + phi[i] + psi[j] + h[i] * d - c / eps;
        state = merge(state, {z, 1, d});
    }
    partial[tid] = state;
    __syncthreads();
    for (int stride = THREADS / 2; stride; stride /= 2) {
        if (tid < stride) partial[tid] = merge(partial[tid], partial[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) {
        state = partial[0];
        double lse = state.a + log(state.s);
        if (audit) {
            double value = exp(lse + (row ? lm[index] : ln[index]));
            mass[index] = value;
            if (row) moment[index] = value * state.t / state.s;
        } else if (update) {
            if (row) { phi[index] -= lse; h[index] -= 0.5 * state.t / state.s; }
            else psi[index] -= lse;
        } else mass[index] = lse;
    }
}

struct Moments { double a, s, g, v; };
__device__ Moments combine(Moments a, Moments b) {
    if (a.s == 0) return b;
    if (b.s == 0) return a;
    double top = fmax(a.a,b.a), wa = exp(a.a-top)*a.s, wb = exp(b.a-top)*b.s, s = wa+wb;
    wa /= s; wb /= s;
    double delta = b.g-a.g;
    return {top,s,wa*a.g+wb*b.g,wa*a.v+wb*b.v+wa*wb*delta*delta};
}
__global__ void newton_rows(int m, int n, const double *x, const double *y,
    const double *ln, double *phi, const double *psi, double *h,
    int cost, double scale, double eps, double diameter, int update, double *out, double *counts) {
    __shared__ Moments partial[THREADS];
    int i = blockIdx.x, tid = threadIdx.x;
    double old = h[i], t = old, g = 0, step = 0;
    for (int pass = -1; pass <= 60; ++pass) {
        Moments state = {-INFINITY,0,0,0};
        for (int j = tid; j < n; j += THREADS) {
            double d = y[j]-x[i], c = scale*(cost ? d*d : fabs(d));
            state = combine(state,{ln[j]+psi[j]+t*d-c/eps,1,d,0});
        }
        partial[tid] = state;
        __syncthreads();
        for (int stride = THREADS/2; stride; stride /= 2) {
            if (tid < stride) partial[tid] = combine(partial[tid],partial[tid+stride]);
            __syncthreads();
        }
        state = partial[0];
        double f = state.a+log(state.s);
        if (tid == 0) {
            counts[i] += 1;
            if (!update) { out[i] = f; out[m+i] = state.g; out[2*m+i] = state.v; }
        }
        if (!update) break;
        if (pass == -1) {
            if (tid == 0) phi[i] = -f;
            g = state.g;
            if (fabs(g) <= 1e-13*diameter || state.v == 0) break;
            double q = -g/state.v;
            step = copysign(fmin(fabs(q),1e4),q);
        } else if (state.g == 0 || (state.g < 0) == (g < 0)) {
            if (tid == 0) { h[i] = t; phi[i] = -f; }
            break;
        } else step *= 0.5;
        t = old+step;
        __syncthreads();
    }
}

__global__ void diagnostics(int m, int n, const double *mu, const double *nu,
    const double *phi, const double *psi, const double *rows, const double *cols,
    const double *moments, double eps, double diameter, double *out) {
    __shared__ double values[8][THREADS];
    int tid = threadIdx.x;
    double rr = 0, rc = 0, rm = 0, total = 0, dual = 0, er = 0, ec = 0, em = 0;
    for (int i = tid; i < m; i += THREADS) {
        rr = fmax(rr, fabs(rows[i] - mu[i]));
        rm = fmax(rm, fabs(moments[i]));
        er = fmax(er, fabs(rows[i] - mu[i]) / mu[i]);
        em = fmax(em, fabs(moments[i]) / (mu[i] * diameter));
        total += rows[i]; dual += mu[i] * phi[i];
    }
    for (int j = tid; j < n; j += THREADS) {
        ec = fmax(ec, fabs(cols[j] - nu[j]) / nu[j]);
        rc = fmax(rc, fabs(cols[j] - nu[j])); dual += nu[j] * psi[j];
    }
    values[0][tid] = rr; values[1][tid] = rc; values[2][tid] = rm;
    values[5][tid] = er; values[6][tid] = ec; values[7][tid] = em;
    values[3][tid] = total; values[4][tid] = dual;
    __syncthreads();
    for (int stride = THREADS / 2; stride; stride /= 2) {
        if (tid < stride) {
            for (int k = 0; k < 3; ++k)
                values[k][tid] = fmax(values[k][tid], values[k][tid + stride]);
            for (int k = 5; k < 8; ++k)
                values[k][tid] = fmax(values[k][tid], values[k][tid + stride]);
            for (int k = 3; k < 5; ++k) values[k][tid] += values[k][tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (int k = 0; k < 3; ++k) out[k] = values[k][0];
        for (int k = 4; k < 7; ++k) out[k] = values[k + 1][0];
        out[3] = eps * (1 + values[4][0] - values[3][0]);
    }
}

#define CUDA_CHECK(call) do { err = (call); if (err != cudaSuccess) goto cleanup; } while (0)

static int execute(int mode, int m, int n, const double *x, const double *y,
    const double *mu, const double *nu, double *phi, double *psi, double *h,
    int cost, double scale, double eps, int max_sweeps, double tol, int check_every,
    double *out, double *s_col = nullptr, double *s_row = nullptr) {
    std::vector<double> lm(m), ln(n);
    for (int i = 0; i < m; ++i) lm[i] = mode == 0 ? mu[i] : log(mu[i]);
    for (int j = 0; j < n; ++j) ln[j] = mode == 0 ? nu[j] : log(nu[j]);
    double *buf = nullptr, *dx, *dy, *dlm, *dln, *dp, *dq, *dh;
    double *dmu, *dnu, *rows, *cols, *moments, *result, *counts;
    std::vector<double> host_counts(m);
    double diameter = std::max(*std::max_element(y, y+n) - *std::min_element(x, x+m),
                               *std::max_element(x, x+m) - *std::min_element(y, y+n));
    int sweeps = 0;
    cudaError_t err = cudaSuccess;
    CUDA_CHECK(cudaMalloc(&buf, sizeof(double) * (11LL * m + 5LL * n + 7)));
    dx = buf; dy = dx + m; dlm = dy + n; dln = dlm + m;
    dp = dln + n; dq = dp + m; dh = dq + n;
    dmu = dh + m; dnu = dmu + m; rows = dnu + n;
    cols = rows + m; moments = cols + n; result = moments + m; counts = result + 3LL*m + 7;
    CUDA_CHECK(cudaMemset(counts,0,m*sizeof(double)));
    CUDA_CHECK(cudaMemcpy(dx, x, m * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy, y, n * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dlm, lm.data(), m * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dln, ln.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dp, phi, m * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dq, psi, n * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dh, h, m * sizeof(double), cudaMemcpyHostToDevice));
    if (mode == 4) {
        newton_rows<<<m,THREADS>>>(m,n,dx,dy,dln,dp,dq,dh,cost,scale,eps,diameter,0,result,counts);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(out,result,3LL*m*sizeof(double),cudaMemcpyDeviceToHost));
    } else if (mode == 0) {
        pairs<<<n, THREADS>>>(m,n,dx,dy,dlm,dln,dp,dq,dh,cost,scale,eps,0,0,0,cols,moments);
        CUDA_CHECK(cudaGetLastError());
        pairs<<<m, THREADS>>>(m,n,dx,dy,dlm,dln,dp,dq,dh,cost,scale,eps,1,0,0,rows,moments);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(s_col, cols, n * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s_row, rows, m * sizeof(double), cudaMemcpyDeviceToHost));
    } else {
        CUDA_CHECK(cudaMemcpy(dmu, mu, m * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dnu, nu, n * sizeof(double), cudaMemcpyHostToDevice));
        do {
            if (mode >= 2 && sweeps < max_sweeps) {
                pairs<<<n, THREADS>>>(m,n,dx,dy,dlm,dln,dp,dq,dh,cost,scale,eps,0,1,0,cols,moments);
                CUDA_CHECK(cudaGetLastError());
                if (mode == 3)
                    newton_rows<<<m,THREADS>>>(m,n,dx,dy,dln,dp,dq,dh,cost,scale,eps,diameter,1,result,counts);
                else pairs<<<m, THREADS>>>(m,n,dx,dy,dlm,dln,dp,dq,dh,cost,scale,eps,1,1,0,rows,moments);
                CUDA_CHECK(cudaGetLastError());
                ++sweeps;
                if (sweeps % check_every && sweeps < max_sweeps) continue;
            }
            pairs<<<n, THREADS>>>(m,n,dx,dy,dlm,dln,dp,dq,dh,cost,scale,eps,0,0,1,cols,moments);
            CUDA_CHECK(cudaGetLastError());
            pairs<<<m, THREADS>>>(m,n,dx,dy,dlm,dln,dp,dq,dh,cost,scale,eps,1,0,1,rows,moments);
            CUDA_CHECK(cudaGetLastError());
            diagnostics<<<1, THREADS>>>(m,n,dmu,dnu,dp,dq,rows,cols,moments,eps,diameter,result);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(out, result, 7 * sizeof(double), cudaMemcpyDeviceToHost));
            if (mode == 1 || fmax(out[4], fmax(out[5], out[6])) <= tol) break;
        } while (sweeps < max_sweeps);
        if (mode >= 2) {
            CUDA_CHECK(cudaMemcpy(phi, dp, m * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(psi, dq, n * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h, dh, m * sizeof(double), cudaMemcpyDeviceToHost));
            out[7] = sweeps;
            if (mode == 3) {
                CUDA_CHECK(cudaMemcpy(host_counts.data(),counts,m*sizeof(double),cudaMemcpyDeviceToHost));
                out[8] = 0;
                for (double count : host_counts) out[8] += count;
            }
        }
    }
cleanup:
    cudaError_t released = cudaFree(buf);
    return err == cudaSuccess ? released : err;
}

__global__ void price_transform(int m, const double *x, const double *y,
    const double *A, const double *H, int cost, double scale, double *lo, double *hi) {
    __shared__ double lower[THREADS], upper[THREADS];
    int j = blockIdx.x, tid = threadIdx.x;
    double low = INFINITY, high = -INFINITY;
    for (int i = tid; i < m; i += THREADS) {
        double d = y[j] - x[i];
        double t = scale * (cost ? d * d : fabs(d)) - A[i] - H[i] * d;
        low = fmin(low, t); high = fmax(high, t);
    }
    lower[tid] = low; upper[tid] = high;
    __syncthreads();
    for (int stride = THREADS / 2; stride; stride /= 2) {
        if (tid < stride) {
            lower[tid] = fmin(lower[tid], lower[tid + stride]);
            upper[tid] = fmax(upper[tid], upper[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) { lo[j] = lower[0]; hi[j] = upper[0]; }
}

int cumot_k3(int m, int n, const double *x, const double *y, const double *mu,
    const double *nu, const double *A, const double *H, int cost, double scale, double *out) {
    std::vector<double> bounds(2LL * n);
    double *buf = nullptr, *dx, *dy, *da, *dh, *lo, *hi;
    cudaError_t err = cudaSuccess;
    CUDA_CHECK(cudaMalloc(&buf, sizeof(double) * (3LL * m + 3LL * n)));
    dx = buf; dy = dx + m; da = dy + n; dh = da + m; lo = dh + m; hi = lo + n;
    CUDA_CHECK(cudaMemcpy(dx, x, m * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy, y, n * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(da, A, m * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dh, H, m * sizeof(double), cudaMemcpyHostToDevice));
    price_transform<<<n, THREADS>>>(m,dx,dy,da,dh,cost,scale,lo,hi);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(bounds.data(), lo, 2LL * n * sizeof(double), cudaMemcpyDeviceToHost));
    out[0] = out[1] = 0;
    for (int i = 0; i < m; ++i) { out[0] += mu[i] * A[i]; out[1] += mu[i] * A[i]; }
    for (int j = 0; j < n; ++j) { out[0] += nu[j] * bounds[j]; out[1] += nu[j] * bounds[n+j]; }
cleanup:
    cudaError_t released = cudaFree(buf);
    return err == cudaSuccess ? released : err;
}

int cumot_k1(int m, int n, const double *x, const double *y, const double *lm,
    const double *ln, const double *p, const double *q, const double *h,
    int cost, double scale, double eps, double *col, double *row) {
    return execute(0,m,n,x,y,lm,ln,const_cast<double*>(p),const_cast<double*>(q),
        const_cast<double*>(h),cost,scale,eps,0,0,1,nullptr,col,row);
}
int cumot_k4(int m, int n, const double *x, const double *y, const double *mu,
    const double *nu, const double *p, const double *q, const double *h,
    int cost, double scale, double eps, double *out) {
    return execute(1,m,n,x,y,mu,nu,const_cast<double*>(p),const_cast<double*>(q),
        const_cast<double*>(h),cost,scale,eps,0,0,1,out);
}
int cumot_sista(int m, int n, const double *x, const double *y, const double *mu,
    const double *nu, int cost, double scale, double eps, int max_sweeps,
    double tol, int check_every, double *p, double *q, double *h, double *out) {
    return execute(2,m,n,x,y,mu,nu,p,q,h,cost,scale,eps,max_sweeps,tol,check_every,out);
}
int cumot_newton_sista(int m, int n, const double *x, const double *y, const double *mu,
    const double *nu, int cost, double scale, double eps, int max_sweeps,
    double tol, int check_every, double *p, double *q, double *h, double *out) {
    return execute(3,m,n,x,y,mu,nu,p,q,h,cost,scale,eps,max_sweeps,tol,check_every,out);
}
int cumot_k2(int m, int n, const double *x, const double *y, const double *mu,
    const double *nu, const double *p, const double *q, const double *h,
    int cost, double scale, double eps, double *out) {
    return execute(4,m,n,x,y,mu,nu,const_cast<double*>(p),const_cast<double*>(q),
        const_cast<double*>(h),cost,scale,eps,0,0,1,out);
}
