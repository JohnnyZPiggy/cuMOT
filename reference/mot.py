import numpy as np
from scipy.optimize import linprog
from scipy.special import logsumexp


def lp_value(x, y, mu, nu, C, sense=+1):
    d = np.subtract.outer(y, x).T
    m, n = d.shape
    rows = np.kron(np.eye(m), np.ones((1, n)))
    cols = np.tile(np.eye(n), (1, m))
    moments = (rows.reshape(m, m, n) * d).reshape(m, m * n)
    result = linprog(sense * np.asarray(C, dtype=np.float64).ravel(),
                     A_eq=np.vstack((rows, cols, moments)),
                     b_eq=np.r_[mu, nu, np.zeros(m)], method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    return sense * result.fun


def _plan(x, y, mu, nu, C, eps, phi, psi, h):
    d = np.subtract.outer(y, x).T
    return np.asarray(mu)[:, None] * nu * np.exp(
        phi[:, None] + psi + h[:, None] * d - C / eps)


def residuals(x, y, mu, nu, C, eps, phi, psi, h):
    pi = _plan(x, y, mu, nu, C, eps, phi, psi, h)
    d = np.subtract.outer(y, x).T
    return (np.max(np.abs(pi.sum(axis=1) - mu)),
            np.max(np.abs(pi.sum(axis=0) - nu)),
            np.max(np.abs((pi * d).sum(axis=1))))


def dual_value(x, y, mu, nu, C, eps, phi, psi, h):
    pi = _plan(x, y, mu, nu, C, eps, phi, psi, h)
    return eps * (1 + np.dot(mu, phi) + np.dot(nu, psi) - pi.sum())


def sista(x, y, mu, nu, C, eps, sweeps, tau=None, tol=1e-10):
    d = np.subtract.outer(y, x).T
    phi, psi, h = np.zeros(len(x)), np.zeros(len(y)), np.zeros(len(x))
    if tau is None:
        tau = 1 / (2 * np.ptp(y) ** 2)
    for _ in range(sweeps):
        psi = -logsumexp(np.log(mu)[:, None] + phi[:, None]
                         + h[:, None] * d - C / eps, axis=0)
        z = np.log(nu) + psi + h[:, None] * d - C / eps
        phi = -logsumexp(z, axis=1)
        h -= tau * (np.exp(z + phi[:, None]) * d).sum(axis=1)
        if max(residuals(x, y, mu, nu, C, eps, phi, psi, h)) <= tol:
            break
    return phi, psi, h


def _row_update(d, b, t):
    def moments(t):
        z = b + t * d
        log_z = logsumexp(z)
        p = np.exp(z - log_z)
        g = np.dot(p, d)
        return g, np.dot(p, (d - g) ** 2), log_z

    lo, hi, step = t, t, 1.0
    while moments(lo)[0] > 0:
        lo -= step
        step *= 2
    step = 1.0
    while moments(hi)[0] < 0:
        hi += step
        step *= 2
    for _ in range(100):
        g, v, log_z = moments(t)
        if abs(g) <= 1e-13:
            return -log_z, t
        if g < 0:
            lo = t
        else:
            hi = t
        candidate = t - g / v if v > 0 else np.nan
        t = candidate if lo < candidate < hi else (lo + hi) / 2
    raise RuntimeError("Newton row did not converge")


def newton_sista(x, y, mu, nu, C, eps, sweeps, tol=1e-10):
    d = np.subtract.outer(y, x).T
    phi, psi, h = np.zeros(len(x)), np.zeros(len(y)), np.zeros(len(x))
    for _ in range(sweeps):
        psi = -logsumexp(np.log(mu)[:, None] + phi[:, None]
                         + h[:, None] * d - C / eps, axis=0)
        for i in range(len(x)):
            phi[i], h[i] = _row_update(d[i], np.log(nu) + psi - C[i] / eps, h[i])
        if max(residuals(x, y, mu, nu, C, eps, phi, psi, h)) <= tol:
            break
    return phi, psi, h


def scaled_residuals(x, y, mu, nu, C, eps, phi, psi, h):
    pi = _plan(x, y, mu, nu, C, eps, phi, psi, h)
    d = np.subtract.outer(y, x).T
    return (np.max(np.abs(pi.sum(axis=1) - mu) / mu),
            np.max(np.abs(pi.sum(axis=0) - nu) / nu),
            np.max(np.abs((pi * d).sum(axis=1)) / (mu * np.max(np.abs(d)))))


def bdrs(x, y, mu, nu, C, eps, sweeps, tol=1e-10):
    d = np.subtract.outer(y, x).T
    phi, psi, h = np.zeros(len(x)), np.zeros(len(y)), np.zeros(len(x))
    for k in range(1, sweeps + 1):
        phiA, hA = np.array([_row_update(d[i], np.log(nu) + psi - C[i] / eps, h[i])
                             for i in range(len(x))]).T
        if max(scaled_residuals(x, y, mu, nu, C, eps, phiA, psi, hA)) <= tol:
            return phiA, psi, hA, k
        psi = -logsumexp(np.log(mu)[:, None] + (2 * phiA - phi)[:, None]
                         + (2 * hA - h)[:, None] * d - C / eps, axis=0)
        phi, h = phiA, hA
    return phiA, psi, hA, -sweeps
