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
tests = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'cuda/test_cuda.py', 'reference'],
                       cwd=root, capture_output=True, text=True) if build.returncode == 0 else None
passed = build.returncode == 0 and tests is not None and tests.returncode == 0
result = dict(source_sha=sha, status='FAIL', device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']),
              nvcc=subprocess.run(['nvcc', '--version'], capture_output=True, text=True).stdout,
              python=sys.version, packages={p: version(p) for p in ('numpy', 'scipy', 'pytest', 'triton')},
              build=build.stdout+build.stderr, pytest=tests.stdout+tests.stderr if tests else 'NOT_RUN',
              cu_readback='See paired pinned-controller colab-control.json', cells=[])
if passed:
    sys.path.insert(0, str(root))
    from cuda.cumot import sista, newton_sista
    cells = [(2048, seed, eps) for seed in (0, 1, 2) for eps in (.1, .05, .02, .01, .005)]
    cells.append((8192, 0, .01))
    for n, seed, eps in cells:
        x = np.sort(np.random.default_rng(seed).uniform(-.35, .35, n))
        x -= x.mean()
        y, mu = np.linspace(-1., 1., n), np.full(n, 1/n)
        cell = dict(n=n, seed=seed, eps=eps)
        for solve in (sista, newton_sista):
            start = time.perf_counter()
            *_, info = solve(x, y, mu, mu, eps, tol=1e-10, max_sweeps=20000, check_every=10)
            cell[solve.__name__] = dict(seconds=time.perf_counter()-start, sweeps=info['sweeps'],
                                        converged=info['converged'], dual=info['dual'],
                                        scaled_residual=max(info[k] for k in ('e_row', 'e_col', 'e_mart')))
            if solve is newton_sista:
                cell[solve.__name__]['k2_passes'] = info['k2_passes']
        a, b = cell['sista'], cell['newton_sista']
        cell['dual_difference'] = abs(a['dual']-b['dual'])
        if a['converged'] and b['converged'] and cell['dual_difference'] > 1e-8:
            passed = False
        result['cells'].append(cell)
    result['status'] = 'PASS' if passed else 'FAIL'
Path('/content/cumot-k2-sweep.json').write_text(json.dumps(result)+'\n')
