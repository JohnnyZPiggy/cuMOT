"""fp64 Triton K1/K4 and SISTA; host arrays use original units."""
import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pairs(X, Y, LM, LN, P, Q, H, MASS, MOM, M: tl.constexpr, N: tl.constexpr,
           COST: tl.constexpr, SCALE: tl.constexpr, EPS: tl.constexpr,
           ROW: tl.constexpr, UPDATE: tl.constexpr, AUDIT: tl.constexpr, B: tl.constexpr):
    index = tl.program_id(0)
    k = tl.arange(0, B)
    if ROW:
        i, j, valid = index + tl.zeros((B,), tl.int32), k, k < N
        weight = tl.load(LN + j, valid, other=0)
    else:
        i, j, valid = k, index + tl.zeros((B,), tl.int32), k < M
        weight = tl.load(LM + i, valid, other=0)
    d = tl.load(Y + j, valid, other=0) - tl.load(X + i, valid, other=0)
    c = SCALE * (d * d if COST else tl.abs(d))
    z = weight + tl.load(P + i, valid, other=0) + tl.load(Q + j, valid, other=0)
    z += tl.load(H + i, valid, other=0) * d - c / EPS
    z = tl.where(valid, z, -float('inf'))
    top = tl.max(z, 0)
    w = libdevice.exp(z - top)
    total = tl.sum(w, 0)
    lse = top + libdevice.log(total)
    if AUDIT:
        marginal = tl.load(LM + index) if ROW else tl.load(LN + index)
        mass = libdevice.exp(lse + marginal)
        tl.store(MASS + index, mass)
        if ROW:
            tl.store(MOM + index, mass * tl.sum(w * d, 0) / total)
    elif UPDATE:
        if ROW:
            tl.store(P + index, tl.load(P + index) - lse)
            tl.store(H + index, tl.load(H + index) - .5 * tl.sum(w * d, 0) / total)
        else:
            tl.store(Q + index, tl.load(Q + index) - lse)
    else:
        tl.store(MASS + index, lse)


@triton.jit
def _diagnostics(MU, NU, P, Q, R, C, T, OUT, M: tl.constexpr, N: tl.constexpr,
                 EPS: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    i, j = tl.arange(0, BM), tl.arange(0, BN)
    mu, nu = tl.load(MU + i, i < M, other=1), tl.load(NU + j, j < N, other=1)
    rows, cols = tl.load(R + i, i < M, other=0), tl.load(C + j, j < N, other=0)
    mart = tl.abs(tl.load(T + i, i < M, other=0))
    rr, rc = tl.where(i < M, tl.abs(rows - mu), 0), tl.where(j < N, tl.abs(cols - nu), 0)
    dual = EPS * (1 + tl.sum(mu * tl.load(P + i, i < M, other=0), 0)
                  + tl.sum(nu * tl.load(Q + j, j < N, other=0), 0) - tl.sum(rows, 0))
    tl.store(OUT, tl.max(rr, 0))
    tl.store(OUT + 1, tl.max(rc, 0))
    tl.store(OUT + 2, tl.max(mart, 0))
    tl.store(OUT + 3, dual)
    tl.store(OUT + 4, tl.max(rr / mu, 0))
    tl.store(OUT + 5, tl.max(rc / nu, 0))
    tl.store(OUT + 6, tl.max(mart / (mu * D), 0))


def _tensors(*values):
    return [torch.as_tensor(np.ascontiguousarray(v, dtype=np.float64), device='cuda') for v in values]


def _state(*values):
    arrays = [np.ascontiguousarray(v, dtype=np.float64) for v in values]
    m, n = len(arrays[0]), len(arrays[1])
    if any(a.shape != (s,) for a, s in zip(arrays, (m, n, m, n, m, n, m))):
        raise ValueError('Incompatible one-dimensional state arrays')
    return arrays


def _buffers(m, n):
    return [torch.empty(s, dtype=torch.float64, device='cuda') for s in (m, n, m, 7)]


def _pass(state, rows, cols, mart, cost, scale, eps, row, update=False, audit=False):
    m, n = len(state[0]), len(state[1])
    _pairs[(m if row else n,)](*state, rows if row else cols, mart, m, n, cost,
                              scale, eps, row, update, audit, triton.next_power_of_2(n if row else m),
                              enable_fp_fusion=False)


def _audit(state, mu, nu, buffers, cost, scale, eps, diameter):
    rows, cols, mart, out = buffers
    _pass(state, rows, cols, mart, cost, scale, eps, False, audit=True)
    _pass(state, rows, cols, mart, cost, scale, eps, True, audit=True)
    m, n = len(mu), len(nu)
    _diagnostics[(1,)](mu, nu, state[4], state[5], rows, cols, mart, out, m, n,
                      eps, diameter, triton.next_power_of_2(m), triton.next_power_of_2(n),
                      enable_fp_fusion=False)
    return out.cpu().numpy()


def k1(x, y, logmu, lognu, phi, psi, h, cost=0, cost_scale=1., eps=.1):
    state = _tensors(*_state(x, y, logmu, lognu, phi, psi, h))
    rows, cols, mart, _ = _buffers(len(x), len(y))
    for row in (False, True):
        _pass(state, rows, cols, mart, cost, cost_scale, eps, row)
    return cols.cpu().numpy(), rows.cpu().numpy()


def k4(x, y, mu, nu, phi, psi, h, cost=0, cost_scale=1., eps=.1):
    x, y, mu, nu, phi, psi, h = _state(x, y, mu, nu, phi, psi, h)
    state = _tensors(x, y, np.log(mu), np.log(nu), phi, psi, h)
    dm, dn = _tensors(mu, nu)
    diameter = max(y.max() - x.min(), x.max() - y.min())
    return _audit(state, dm, dn, _buffers(len(x), len(y)), cost, cost_scale, eps, diameter)


def cost_scale(x, y, cost):
    return max(y.max() - x.min(), x.max() - y.min()) ** (1 if cost == 0 else 2)


@triton.jit
def _price_transform(X, Y, A, H, LO, HI, M: tl.constexpr, COST: tl.constexpr,
                     SCALE: tl.constexpr, B: tl.constexpr):
    j, i = tl.program_id(0), tl.arange(0, B)
    d = tl.load(Y + j) - tl.load(X + i, i < M, other=0)
    t = SCALE * (d*d if COST else tl.abs(d)) - tl.load(A + i, i < M, other=0)
    t -= tl.load(H + i, i < M, other=0) * d
    tl.store(LO + j, tl.min(tl.where(i < M, t, float('inf')), 0))
    tl.store(HI + j, tl.max(tl.where(i < M, t, -float('inf')), 0))


def k3(x, y, mu, nu, A, H, cost=0, cost_scale=1.):
    x, y, mu, nu, A, H = [np.ascontiguousarray(v, dtype=np.float64) for v in (x, y, mu, nu, A, H)]
    m, n = len(x), len(y)
    if any(a.shape != (s,) for a, s in zip((x, y, mu, nu, A, H), (m, n, m, n, m, m))):
        raise ValueError('Incompatible one-dimensional K3 arrays')
    dx, dy, da, dh = _tensors(x, y, A, H)
    lo, hi = [torch.empty(n, dtype=torch.float64, device='cuda') for _ in range(2)]
    _price_transform[(n,)](dx, dy, da, dh, lo, hi, m, cost, cost_scale,
                           triton.next_power_of_2(m), enable_fp_fusion=False)
    return mu @ A + nu @ lo.cpu().numpy(), mu @ A + nu @ hi.cpu().numpy()


def price_bounds(x, y, mu, nu, eps, cost=0, **sista_kwargs):
    phi, _, h, _ = sista(x, y, mu, nu, eps, cost, sense=1, **sista_kwargs)
    lower = k3(x, y, mu, nu, eps * phi, eps * h, cost)[0]
    phi, _, h, _ = sista(x, y, mu, nu, eps, cost, sense=-1, **sista_kwargs)
    upper = k3(x, y, mu, nu, -eps * phi, -eps * h, cost)[1]
    return lower, upper


def sista(x, y, mu, nu, eps, cost=0, max_sweeps=10000, tol=1e-10, check_every=10, sense=1):
    x, y, mu, nu = [np.ascontiguousarray(a, dtype=np.float64) for a in (x, y, mu, nu)]
    m, n = len(x), len(y)
    if any(a.shape != (s,) for a, s in zip((x, y, mu, nu), (m, n, m, n))):
        raise ValueError('Expected one-dimensional support and marginal arrays')
    spread, origin = np.ptp(y), y.min()
    if spread == 0 or np.any(mu <= 0) or np.any(nu <= 0):
        raise ValueError('Positive marginals and nonconstant y required')
    scale = cost_scale(x, y, cost)
    xn, yn = (x - origin) / spread, (y - origin) / spread
    diameter = max(yn.max() - xn.min(), xn.max() - yn.min())
    state = _tensors(xn, yn, np.log(mu), np.log(nu), np.zeros(m), np.zeros(n), np.zeros(m))
    dm, dn = _tensors(mu, nu)
    buffers = _buffers(m, n)
    sweeps = 0
    while True:
        if sweeps < max_sweeps:
            for row in (False, True):
                _pass(state, *buffers[:3], cost, sense * spread ** (cost + 1) / scale, eps / scale, row, update=True)
            sweeps += 1
            if sweeps % check_every and sweeps < max_sweeps:
                continue
        out = _audit(state, dm, dn, buffers, cost, sense * spread ** (cost + 1) / scale, eps / scale, diameter)
        if max(out[4:]) <= tol or sweeps >= max_sweeps:
            break
    out[2] *= spread
    out[3] *= scale
    info = dict(zip(('r_row', 'r_col', 'r_mart', 'dual', 'e_row', 'e_col', 'e_mart'), out))
    info.update(sweeps=sweeps, converged=bool(max(out[4:]) <= tol))
    phi, psi, h = [a.cpu().numpy() for a in state[4:]]
    return phi, psi, h / spread, info
