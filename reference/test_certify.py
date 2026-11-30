import numpy as np
import pytest

from reference.certify import k3_bounds


X, Y = np.array([-1., 1.]), np.array([-3., -1., 1., 3.])
MU, NU = np.full(2, .5), np.full(4, .25)
C = np.abs(Y - X[:, None])


def test_seeded_bounds():
    A = [-.33319079, -1.05264321]
    H = [-1.79625987, .06557475]
    L, U = k3_bounds(X, Y, MU, NU, C, A, H)
    assert L == pytest.approx(.0690826920887, abs=1e-11, rel=0)
    assert U == pytest.approx(5.792751923734, abs=1e-11, rel=0)


def test_bound_directions():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        A, H = rng.normal(0., 2., size=(2, 2))
        L, U = k3_bounds(X, Y, MU, NU, C, A, H)
        assert L <= 4 / 3 + 1e-12
        assert U >= 2 - 1e-12


def test_zero_hedges():
    L, U = k3_bounds(X, Y, MU, NU, C, [0., 0.], [0., 0.])
    assert L == pytest.approx(1., abs=1e-15, rel=0)
    assert U == pytest.approx(3., abs=1e-15, rel=0)
