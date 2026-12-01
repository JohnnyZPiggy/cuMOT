import json
import os
from pathlib import Path
from importlib.metadata import version
import subprocess
import sys
import time
import numpy as np

sha = os.environ['SAE_CANDIDATE_SHA']
root = Path('/content/cumot')
subprocess.run(['git', 'clone', 'https://github.com/JohnnyZPiggy/cuMOT', str(root)], check=True)
subprocess.run(['git', '-C', str(root), 'checkout', sha], check=True)
build = subprocess.run(['make', '-C', 'cuda'], cwd=root, capture_output=True, text=True)
tests = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'cuda/test_cuda.py',
                        'triton/test_triton.py', 'reference'], cwd=root, capture_output=True,
                       text=True) if build.returncode == 0 else None
passed = build.returncode == 0 and tests is not None and tests.returncode == 0
result = dict(source_sha=sha, status='FAIL', device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']),
              nvcc=subprocess.run(['nvcc', '--version'], capture_output=True, text=True).stdout,
              python=sys.version, packages={p: version(p) for p in ('numpy', 'scipy', 'triton', 'torch', 'pytest')},
              build=build.stdout+build.stderr, pytest=tests.stdout+tests.stderr if tests else 'NOT_RUN', cells=[])


def problem(n):
    x = np.sort(np.random.default_rng(0).uniform(-.35, .35, n))
    x -= x.mean()
    return x, np.linspace(-1., 1., n), np.full(n, 1/n), np.full(n, 1/n)


def measured(solve, args, eps, sense):
    start = time.perf_counter()
    phi, _, h, info = solve(*args, eps, sense=sense, tol=1e-10, max_sweeps=20000, check_every=10)
    record = dict(seconds=time.perf_counter()-start, sweeps=info['sweeps'], converged=info['converged'],
                  scaled_residual=max(info[k] for k in ('e_row', 'e_col', 'e_mart')), dual=info['dual'],
                  k2_passes=info.get('k2_passes'))
    return phi, h, record


if passed:
    sys.path[:0] = [str(root), str(root/'triton')]
    from cuda import cumot as cuda
    import cumot_triton as triton_backend
    from reference.mot import lp_value
    backends = dict(cuda=cuda, triton=triton_backend)
    args = problem(256)
    for backend in backends.values():
        for solve in (backend.sista, backend.newton_sista):
            measured(solve, args, .1, 1)
    C = np.abs(args[1]-args[0][:, None])
    result['lp'] = dict(n=256, minimum=lp_value(*args, C, 1), maximum=lp_value(*args, C, -1))
    for n in (256, 1024, 4096, 16384):
        args = problem(n)
        for eps in (.1, .02, .005):
            pair = []
            for name, backend in backends.items():
                phi, h, positive = measured(backend.newton_sista, args, eps, 1)
                pm, hm, negative = measured(backend.newton_sista, args, eps, -1)
                start = time.perf_counter()
                lower = backend.k3(*args, eps*phi, eps*h)[0]
                upper = backend.k3(*args, -eps*pm, -eps*hm)[1]
                cell = dict(n=n, seed=0, eps=eps, backend=name, newton=positive, negative=negative,
                            lower=lower, upper=upper, k3_seconds=time.perf_counter()-start)
                if n <= 4096:
                    _, _, cell['sista'] = measured(backend.sista, args, eps, 1)
                    if positive['converged'] and cell['sista']['converged']:
                        passed &= abs(positive['dual']-cell['sista']['dual']) <= 1e-8
                if n == 256:
                    lo, hi = result['lp']['minimum'], result['lp']['maximum']
                    passed &= lower <= lo+1e-9 and upper >= hi-1e-9
                    passed &= lo-lower <= eps*np.log(n)+1e-8
                result['cells'].append(cell)
                pair.append(cell)
            for sense in ('newton', 'negative'):
                a, b = pair[0][sense], pair[1][sense]
                if a['converged'] and b['converged']:
                    passed &= abs(a['dual']-b['dual']) <= 1e-8
    result['status'] = 'PASS' if passed else 'FAIL'
Path('/content/cumot-m3-bench.json').write_text(json.dumps(result)+'\n')
