import numpy as np
import pytest
from scipy.special import logsumexp

pytest.importorskip('triton')
torch = pytest.importorskip('torch')
if not torch.cuda.is_available():
    pytest.skip('No CUDA GPU', allow_module_level=True)

from cumot_triton import k1, k4, sista, k3, price_bounds
from reference.certify import k3_bounds
from reference.mot import residuals, dual_value, scaled_residuals


@pytest.fixture
def state():
    rng = np.random.default_rng(0)
    x, y = np.sort(rng.uniform(-.4, .4, 300)), np.sort(rng.uniform(-1, 1, 517))
    mu, nu = np.full(300, 1 / 300), np.full(517, 1 / 517)
    phi, psi, h = rng.normal(size=300), rng.normal(size=517), rng.normal(0, .5, 300)
    return x, y, mu, nu, phi, psi, h


def test_k1(state):
    x, y, mu, nu, phi, psi, h = state
    d = y - x[:, None]
    u = phi[:, None] + psi + h[:, None] * d - np.abs(d) / .1
    col, row = k1(x, y, np.log(mu), np.log(nu), phi, psi, h)
    np.testing.assert_allclose(col, logsumexp(np.log(mu)[:, None] + u, axis=0), atol=1e-11, rtol=0)
    np.testing.assert_allclose(row, logsumexp(np.log(nu) + u, axis=1), atol=1e-11, rtol=0)


@pytest.mark.parametrize("nonuniform", [False, True])
def test_k4(state, nonuniform):
    x, y, mu, nu, phi, psi, h = state
    args = x, y, mu, nu, np.abs(y - x[:, None]), .1, phi, psi, h
    if nonuniform:
        mu = 2. ** (-np.arange(len(x)) / 30); mu /= mu.sum()
        nu = 2. ** (-np.arange(len(y)) / 50); nu /= nu.sum()
        args = x, y, mu, nu, args[4], .1, phi, psi, h
    expected = (*residuals(*args), dual_value(*args))
    out = k4(x, y, mu, nu, phi, psi, h)
    np.testing.assert_allclose(out[:4], expected, atol=1e-11, rtol=0)
    np.testing.assert_allclose(out[4:], scaled_residuals(*args), atol=0, rtol=1e-9)


@pytest.mark.parametrize('eps,expected', [(.5, 1.5075259501295), (.1, 1.3708222787009)])
def test_sista(eps, expected):
    x, y, mu, nu = np.array([-1., 1.]), np.array([-3., -1., 1., 3.]), np.full(2, .5), np.full(4, .25)
    phi, psi, h, out = sista(x, y, mu, nu, eps, tol=1e-12)
    args = x, y, mu, nu, np.abs(y - x[:, None]), eps, phi, psi, h
    assert out["converged"]
    assert max(scaled_residuals(*args)) <= 1e-12
    assert abs(out["dual"] - expected) <= 1e-9
    np.testing.assert_allclose([out[k] for k in ("r_row", "r_col", "r_mart")], residuals(*args), atol=1e-11, rtol=0)
    assert abs(out["dual"] - dual_value(*args)) <= 1e-11



def test_nonconvergence():
    x, y = np.array([-1., 1.]), np.array([-3., -1., 1., 3.])
    *_, info = sista(x, y, np.full(2, .5), np.full(4, .25), .1,
                     max_sweeps=1, tol=1e-14)
    assert not info['converged'] and info['sweeps'] == 1

def test_k3(state):
    x, y, mu, nu, phi, _, h = state
    A, H = .1 * phi, .1 * h
    expected = k3_bounds(x, y, mu, nu, np.abs(y - x[:, None]), A, H)
    np.testing.assert_allclose(k3(x, y, mu, nu, A, H), expected, atol=1e-11, rtol=0)


@pytest.mark.parametrize('eps,expected', [(.5, 1.2691103506469499), (.1, 1.3217808481871771)])
def test_price_bounds(eps, expected):
    x, y = np.array([-1., 1.]), np.array([-3., -1., 1., 3.])
    lower, upper = price_bounds(x, y, np.full(2, .5), np.full(4, .25), eps, tol=1e-12)
    np.testing.assert_allclose((lower, upper), (expected, 2.), atol=1e-9, rtol=0)
    assert lower <= 4 / 3 + 1e-12 and upper >= 2 - 1e-12


from cumot_triton import newton_sista
from reference.mot import newton_sista as reference_newton


@pytest.mark.parametrize('eps,expected', [(.5, 1.507525950129514), (.1, 1.3708222787009081)])
def test_newton_f4(eps, expected):
    x, y, mu, nu = np.array([-1., 1.]), np.array([-3., -1., 1., 3.]), np.full(2, .5), np.full(4, .25)
    phi, psi, h, info = newton_sista(x, y, mu, nu, eps, tol=1e-12)
    assert info['converged'] and abs(info['dual'] - expected) <= 1e-9
    assert max(scaled_residuals(x, y, mu, nu, np.abs(y-x[:, None]), eps, phi, psi, h)) <= 1e-12


def test_newton_small_eps():
    import subprocess, time, warnings
    subprocess.run(['make', '-C', 'cuda'], check=True, capture_output=True)
    from cuda.cumot import newton_sista as cuda_newton
    rng = np.random.default_rng(0)
    x, y = np.sort(rng.uniform(-.35, .35, 64)), np.linspace(-1., 1., 96)
    x -= x.mean()
    mu, nu, C = np.full(64, 1/64), np.full(96, 1/96), np.abs(y-x[:, None])
    *_, info = newton_sista(x, y, mu, nu, .02, tol=1e-11)
    *_, baseline = cuda_newton(x, y, mu, nu, .02, tol=1e-11)
    ref = reference_newton(x, y, mu, nu, C, .02, 10000, tol=1e-13)
    assert info['converged'] and abs(info['dual'] - dual_value(x, y, mu, nu, C, .02, *ref)) <= 1e-9
    assert abs(info['sweeps'] - baseline['sweeps']) <= .1 * baseline['sweeps']
    # Preserve the dispatched timing in the unchanged driver's pytest artifact.
    x, y = np.linspace(-.4, .4, 4096), np.linspace(-1., 1., 4096)
    mu = np.full(4096, 1/4096)
    newton_sista(x, y, mu, mu, .1, tol=1e-10)
    start = time.perf_counter()
    *_, measured = newton_sista(x, y, mu, mu, .1, tol=1e-10)
    warnings.warn('K2_TRITON_4096_eps0.1_tol1e-10 ' + repr(dict(seconds=time.perf_counter()-start, **measured))
                  + f" small_eps_sweeps={info['sweeps']}/{baseline['sweeps']} (Triton/CUDA)", UserWarning)


@pytest.mark.parametrize('solve', [sista, newton_sista])
def test_nonfinite_not_converged(solve):
    import subprocess
    subprocess.run(['make', '-C', 'cuda'], check=True, capture_output=True)
    from cuda import cumot
    for method in (solve, getattr(cumot, solve.__name__)):
        phi, psi, h, info = method(np.array([.5]), np.array([0., 1.]), np.ones(1), np.full(2, .5),
                                  1e-310, max_sweeps=20)
        assert info['converged'] is False
        assert not np.all(np.isfinite(np.r_[phi, psi, h, info['dual']]))
