import json
import os
from pathlib import Path
from importlib.metadata import version
import subprocess
import sys
import time
import statistics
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
              python=sys.version, packages={p: version(p) for p in ('numpy', 'scipy', 'pytest')},
              build=build.stdout+build.stderr, pytest=tests.stdout+tests.stderr if tests else 'NOT_RUN',
              cu_readback='Recorded in the paired pinned-controller colab-control.json', scaling=[], epsilon=[])


def problem(n, seed):
    x = np.sort(np.random.default_rng(seed).uniform(-.35, .35, n))
    x -= x.mean()
    return x, np.linspace(-1., 1., n), np.full(n, 1/n), np.full(n, 1/n)


if passed:
    sys.path.insert(0, str(root))
    from cuda.cumot import sista
    from reference.mot import residuals, dual_value
    args = problem(1024, 0)
    phi, psi, h, info = sista(*args, .1, tol=1e-10)
    ref_args = (*args, np.abs(args[1]-args[0][:, None]), .1, phi, psi, h)
    gpu = [info[k] for k in ('r_row', 'r_col', 'r_mart', 'dual')]
    oracle = [*residuals(*ref_args), dual_value(*ref_args)]
    difference = np.abs(np.array(gpu)-oracle)
    passed = bool(np.all(difference[:3] <= 1e-11) and difference[3] <= 1e-9)
    result['cross_check'] = dict(n=1024, seed=0, eps=.1, gpu=gpu, oracle=oracle, abs_difference=difference.tolist())
    for n in (1024, 2048, 4096, 8192, 16384):
        args = problem(n, 0)
        for cost in (0, 1):
            times = []
            cell_start = time.perf_counter()
            for repeat in range(4):
                start = time.perf_counter()
                sista(*args, .1, cost=cost, max_sweeps=200, tol=0)
                if repeat:
                    times.append(time.perf_counter()-start)
            seconds = statistics.median(times)
            result['scaling'].append(dict(n=n, cost=cost, seconds=seconds,
                                          pair_evaluations_per_second=400*n*n/seconds,
                                          wall_seconds=time.perf_counter()-cell_start))
    for seed in (0, 1, 2):
        args = problem(2048, seed)
        for eps in (.5, .1, .05, .02):
            start = time.perf_counter()
            *_, info = sista(*args, eps, max_sweeps=20000, tol=1e-10, check_every=10)
            result['epsilon'].append(dict(seed=seed, eps=eps, sweeps=info['sweeps'], converged=info['converged'],
                                          scaled_residual=max(info[k] for k in ('e_row', 'e_col', 'e_mart')),
                                          raw_residual=max(info[k] for k in ('r_row', 'r_col', 'r_mart')),
                                          dual=info['dual'], seconds=time.perf_counter()-start))
    result['status'] = 'PASS' if passed else 'FAIL'
result['pair_count_note'] = '2*200*n*n; audits excluded; timing includes synchronized host-array API calls'
Path('/content/cumot-sweep.json').write_text(json.dumps(result)+'\n')
