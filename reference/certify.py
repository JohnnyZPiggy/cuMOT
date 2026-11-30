import numpy as np


def k3_bounds(x, y, mu, nu, C, A, H):
    x, y, mu, nu, C, A, H = (
        np.asarray(a, dtype=np.float64) for a in (x, y, mu, nu, C, A, H))
    d = y[None, :] - x[:, None]
    t = C - A[:, None] - H[:, None] * d
    return mu @ A + nu @ t.min(axis=0), mu @ A + nu @ t.max(axis=0)
