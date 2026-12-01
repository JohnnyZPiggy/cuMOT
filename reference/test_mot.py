import numpy as np
import pytest
from scipy.special import softmax

from reference.mot import lp_value, sista, newton_sista, residuals, dual_value, _row_update, bdrs


@pytest.mark.parametrize("x,y,nu,power,sense,expected", [
    ([0.], [-1., 1.], [.5, .5], 1, 1, 1.),
    ([-1., 1.], [-2., 2.], [.5, .5], 1, 1, 1.5),
    ([-.5, .5], [-2., 0., 2.], [.25, .5, .25], 1, 1, 1.125),
    ([-.5, .5], [-2., 0., 2.], [.25, .5, .25], 2, 1, 1.75),
    ([-1., 1.], [-3., -1., 1., 3.], [.25] * 4, 1, 1, 4 / 3),
    ([-1., 1.], [-3., -1., 1., 3.], [.25] * 4, 1, -1, 2.),
])
def test_lp(x, y, nu, power, sense, expected):
    x, y, nu = np.array(x), np.array(y), np.array(nu)
    C = np.abs(y - x[:, None]) ** power
    assert lp_value(x, y, np.ones(len(x)) / len(x), nu, C, sense) == pytest.approx(expected, abs=1e-9, rel=0)


@pytest.mark.parametrize("eps", [.5, .1])
def test_solvers(eps):
    x, y = np.array([-1., 1.]), np.array([-3., -1., 1., 3.])
    mu, nu = np.full(2, .5), np.full(4, .25)
    C = np.abs(y - x[:, None])
    values = []
    for solve in (sista, newton_sista):
        state = solve(x, y, mu, nu, C, eps, sweeps=10000)
        assert max(residuals(x, y, mu, nu, C, eps, *state)) <= 1e-10
        value = dual_value(x, y, mu, nu, C, eps, *state)
        assert 0 <= value - 4 / 3 <= eps * np.log(2)
        values.append(value)
    assert values[0] == pytest.approx(values[1], abs=1e-9, rel=0)


def test_newton_rows():
    x, y = np.linspace(-.8, .8, 4), np.linspace(-1., 1., 5)
    psi = np.random.default_rng(0).normal(size=5)
    for xi in x:
        d = y - xi
        b = np.log(np.full(5, .2)) + psi - np.abs(d) / .5
        phi, t = _row_update(d, b, 0.)
        assert abs(np.dot(softmax(b + t * d), d)) <= 1e-12
        assert np.exp(phi + b + t * d).sum() == pytest.approx(1., abs=1e-12, rel=0)


@pytest.mark.parametrize('eps,count', [(.1, 33), (.02, 169)])
def test_bdrs(eps, count):
    x, y = np.sort(np.random.default_rng(0).uniform(-.35, .35, 64)), np.linspace(-1., 1., 96)
    x -= x.mean()
    mu, nu, C = np.full(64, 1/64), np.full(96, 1/96), np.abs(y-x[:, None])
    phi, psi, h, used = bdrs(x, y, mu, nu, C, eps, 1000)
    oracle = newton_sista(x, y, mu, nu, C, eps, 1000)
    assert used == count
    assert abs(dual_value(x, y, mu, nu, C, eps, phi, psi, h) - dual_value(x, y, mu, nu, C, eps, *oracle)) <= 1e-12


def test_bdrs_f4():
    x, y, mu, nu = np.array([-1., 1.]), np.array([-3., -1., 1., 3.]), np.full(2, .5), np.full(4, .25)
    C = np.abs(y-x[:, None])
    phi, psi, h, used = bdrs(x, y, mu, nu, C, .1, 1000)
    assert used > 0
    assert 0 <= dual_value(x, y, mu, nu, C, .1, phi, psi, h) - 4/3 <= .1*np.log(2)
