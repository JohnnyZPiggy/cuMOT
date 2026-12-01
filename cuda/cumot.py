"""fp64 host-array binding; solve returns original-unit potentials and diagnostics."""
import ctypes as ct
from pathlib import Path

import numpy as np

_lib = ct.CDLL(str(Path(__file__).with_name('libcumot.so')))
_P = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS')
_I, _D = ct.c_int, ct.c_double
_lib.cumot_k1.argtypes = [_I, _I] + [_P] * 7 + [_I, _D, _D, _P, _P]
_lib.cumot_k4.argtypes = [_I, _I] + [_P] * 7 + [_I, _D, _D, _P]
_lib.cumot_k3.argtypes = [_I, _I] + [_P] * 6 + [_I, _D, _P]
_lib.cumot_sista.argtypes = [_I, _I] + [_P] * 4 + [_I, _D, _D, _I, _D, _I] + [_P] * 4
_lib.cumot_newton_sista.argtypes = _lib.cumot_sista.argtypes
_lib.cumot_k2.argtypes = _lib.cumot_k4.argtypes
for _name in ('cumot_k1', 'cumot_k4', 'cumot_k3', 'cumot_sista', 'cumot_newton_sista', 'cumot_k2'):
    getattr(_lib, _name).restype = _I


def _arrays(*values):
    return [np.ascontiguousarray(value, dtype=np.float64) for value in values]


def _state(*values):
    arrays = _arrays(*values)
    m, n = len(arrays[0]), len(arrays[1])
    if any(a.shape != (size,) for a, size in zip(arrays, (m, n, m, n, m, n, m))):
        raise ValueError('Incompatible one-dimensional state arrays')
    return arrays


def _check(code):
    if code:
        raise RuntimeError(f'CUDA error {code}')


def k1(x, y, logmu, lognu, phi, psi, h, cost=0, cost_scale=1., eps=.1):
    args = _state(x, y, logmu, lognu, phi, psi, h)
    col, row = np.empty(len(y)), np.empty(len(x))
    _check(_lib.cumot_k1(len(x), len(y), *args, cost, cost_scale, eps, col, row))
    return col, row


def k4(x, y, mu, nu, phi, psi, h, cost=0, cost_scale=1., eps=.1):
    args = _state(x, y, mu, nu, phi, psi, h)
    out = np.empty(7)
    _check(_lib.cumot_k4(len(x), len(y), *args, cost, cost_scale, eps, out))
    return out


def cost_scale(x, y, cost):
    return max(y.max() - x.min(), x.max() - y.min()) ** (1 if cost == 0 else 2)


def k2(x, y, mu, nu, phi, psi, h, cost=0, cost_scale=1., eps=.1):
    args = _state(x, y, mu, nu, phi, psi, h)
    out = np.empty(3 * len(x))
    _check(_lib.cumot_k2(len(x), len(y), *args, cost, cost_scale, eps, out))
    return out.reshape(3, len(x))


def k3(x, y, mu, nu, A, H, cost=0, cost_scale=1.):
    args = _arrays(x, y, mu, nu, A, H)
    m, n = len(args[0]), len(args[1])
    if any(a.shape != (size,) for a, size in zip(args, (m, n, m, n, m, m))):
        raise ValueError('Incompatible one-dimensional K3 arrays')
    out = np.empty(2)
    _check(_lib.cumot_k3(m, n, *args, cost, cost_scale, out))
    return tuple(out)


def price_bounds(x, y, mu, nu, eps, cost=0, **sista_kwargs):
    phi, _, h, _ = sista(x, y, mu, nu, eps, cost, sense=1, **sista_kwargs)
    lower = k3(x, y, mu, nu, eps * phi, eps * h, cost)[0]
    phi, _, h, _ = sista(x, y, mu, nu, eps, cost, sense=-1, **sista_kwargs)
    upper = k3(x, y, mu, nu, -eps * phi, -eps * h, cost)[1]
    return lower, upper


def sista(x, y, mu, nu, eps, cost=0, max_sweeps=10000, tol=1e-10, check_every=10, sense=1):
    return _solve(x, y, mu, nu, eps, cost, max_sweeps, tol, check_every, sense, False)


def newton_sista(x, y, mu, nu, eps, cost=0, max_sweeps=10000, tol=1e-10, check_every=10, sense=1):
    return _solve(x, y, mu, nu, eps, cost, max_sweeps, tol, check_every, sense, True)


def _solve(x, y, mu, nu, eps, cost, max_sweeps, tol, check_every, sense, newton):
    x, y, mu, nu = _arrays(x, y, mu, nu)
    m, n = len(x), len(y)
    if x.shape != (m,) or y.shape != (n,) or mu.shape != (m,) or nu.shape != (n,):
        raise ValueError('Expected one-dimensional support and marginal arrays')
    spread, origin = np.ptp(y), y.min()
    if spread == 0 or np.any(mu <= 0) or np.any(nu <= 0):
        raise ValueError("Positive marginals and nonconstant y required")
    power = 1 if cost == 0 else 2
    scale = cost_scale(x, y, cost)
    xn, yn = _arrays((x - origin) / spread, (y - origin) / spread)
    phi, psi, h, out = np.zeros(m), np.zeros(n), np.zeros(m), np.empty(9 if newton else 8)
    solve = _lib.cumot_newton_sista if newton else _lib.cumot_sista
    _check(solve(m, n, xn, yn, mu, nu, cost, sense * spread ** power / scale,
                          eps / scale, max_sweeps, tol, check_every, phi, psi, h, out))
    out[2] *= spread
    out[3] *= scale
    info = dict(zip(('r_row', 'r_col', 'r_mart', 'dual', 'e_row', 'e_col', 'e_mart', 'sweeps'), out))
    info['sweeps'] = int(info['sweeps'])
    info['converged'] = bool(np.all(np.isfinite(out[:7])) and max(out[4:7]) <= tol)
    if newton:
        info['k2_passes'] = int(out[8])
    return phi, psi, h / spread, info
