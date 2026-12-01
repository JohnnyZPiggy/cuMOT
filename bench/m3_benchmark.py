"""Resumable M3 cells; run from the repository root (see bench/README.md)."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reference.mot import lp_value


def problem(n):
    x = np.sort(np.random.default_rng(0).uniform(-.35, .35, n))
    x -= x.mean()
    return x, np.linspace(-1., 1., n), np.full(n, 1/n), np.full(n, 1/n)


def measured(solve, args, eps, sense):
    start = time.perf_counter()
    phi, _, h, info = solve(*args, eps, sense=sense, tol=1e-10,
                           max_sweeps=20000, check_every=10)
    return phi, h, dict(seconds=time.perf_counter()-start, sweeps=info['sweeps'],
                       converged=info['converged'], dual=info['dual'],
                       scaled_residual=max(info[k] for k in ('e_row', 'e_col', 'e_mart')),
                       k2_passes=info.get('k2_passes'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--cpu-only', action='store_true')
    parser.add_argument('--n', type=int, choices=(256, 1024, 4096, 16384), default=256)
    parser.add_argument('--eps', type=float, choices=(.1, .02, .005), default=.1)
    parser.add_argument('--backend', choices=('cuda', 'triton', 'both'), default='both')
    parser.add_argument('--out', type=Path, default=ROOT/'bench'/'out')
    args = parser.parse_args()
    if args.cpu_only and not args.smoke:
        parser.error('--cpu-only requires --smoke')
    args.out.mkdir(parents=True, exist_ok=True)
    sha = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    header = dict(source_sha=sha, seed=0, python=sys.version,
                  packages={p: version(p) for p in ('numpy', 'scipy')})
    backends = {}
    if not args.cpu_only:
        from cuda import cumot
        sys.path.insert(0, str(ROOT/'triton'))
        import cumot_triton
        available = dict(cuda=cumot, triton=cumot_triton)
        backends = available if args.backend == 'both' else {args.backend: available[args.backend]}
        header.update(gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version',
                                                  '--format=csv,noheader'], text=True).strip(),
                      cuda=subprocess.check_output(['nvcc', '--version'], text=True),
                      triton=version('triton'), torch=version('torch'))
        for backend in backends.values():
            for solve in (backend.sista, backend.newton_sista):
                measured(solve, problem(256), .1, 1)
    else:
        header.update(gpu='NOT_RUN', cuda='NOT_RUN', triton='NOT_RUN')
    grid = [(n, eps) for n in (256, 1024, 4096, 16384) for eps in (.1, .02, .005)]
    if not args.all or args.smoke:
        grid = [(256, .1)] if args.smoke else [(args.n, args.eps)]
    lp = None
    completed = 0
    elapsed = 0.
    for index, (n, eps) in enumerate(grid, 1):
        pair = {}
        for name in backends or {'cpu': None}:
            path = args.out/f'{"smoke-" if args.smoke else ""}{name}-{n}-{eps:g}.json'
            if path.exists():
                cell = json.loads(path.read_text())
                if cell['source_sha'] != sha or cell['status'] != 'PASS':
                    raise ValueError(f'{path}: stale/failed result; move it away before rerunning')
                pair[name] = cell
                print(f'SKIP {path.name}', flush=True)
                continue
            start = time.perf_counter()
            estimate = elapsed/completed*(len(grid)-index+1)*len(backends or {'cpu': None}) if completed else None
            print(f'{index}/{len(grid)} {name} n={n} eps={eps}; remaining estimate '
                  f'{estimate:.0f}s' if estimate is not None else
                  f'{index}/{len(grid)} {name} n={n} eps={eps}; estimate pending first cell '
                  '(allow up to 2h; interrupt and resume if needed)', flush=True)
            values = problem(n)
            cell = dict(header, status='PASS', n=n, eps=eps, backend=name, checks={})
            if n == 256 and (not args.smoke or args.cpu_only):
                if lp is None:
                    C = np.abs(values[1]-values[0][:, None])
                    lp = dict(minimum=lp_value(*values, C, 1), maximum=lp_value(*values, C, -1))
                cell['lp'] = lp
                cell['checks']['lp_order'] = bool(np.isfinite(list(lp.values())).all() and lp['minimum'] <= lp['maximum'])
            if name != 'cpu':
                backend = backends[name]
                phi, h, cell['newton'] = measured(backend.newton_sista, values, eps, 1)
                pm, hm, cell['negative'] = measured(backend.newton_sista, values, eps, -1)
                tick = time.perf_counter()
                cell['L'] = backend.k3(*values, eps*phi, eps*h)[0]
                cell['U'] = backend.k3(*values, -eps*pm, -eps*hm)[1]
                cell['k3_seconds'] = time.perf_counter()-tick
                if n <= 4096:
                    _, _, cell['sista'] = measured(backend.sista, values, eps, 1)
                    if cell['sista']['converged'] and cell['newton']['converged']:
                        cell['checks']['sista_newton'] = abs(cell['sista']['dual']-cell['newton']['dual']) <= 1e-8
                if 'lp' in cell:
                    cell['checks']['lp_bounds'] = cell['L'] <= lp['minimum']+1e-9 and cell['U'] >= lp['maximum']-1e-9
                    cell['checks']['bias'] = lp['minimum']-cell['L'] <= eps*np.log(n)+1e-8
            cell['checks'] = {k: bool(v) for k, v in cell['checks'].items()}
            cell['status'] = 'PASS' if all(cell['checks'].values()) else 'FAIL'
            path.write_text(json.dumps(cell, allow_nan=False)+'\n')
            pair[name] = cell
            completed += 1
            elapsed += time.perf_counter()-start
            print(f'{path.name}: {cell["status"]}, {time.perf_counter()-start:.2f}s', flush=True)
            if cell['status'] != 'PASS':
                raise AssertionError(f'{path}: required numerical check failed')
        if set(pair) == {'cuda', 'triton'}:
            for sense in ('newton', 'negative'):
                a, b = pair['cuda'][sense], pair['triton'][sense]
                if a['converged'] and b['converged']:
                    if abs(a['dual']-b['dual']) > 1e-8:
                        raise AssertionError(f'n={n} eps={eps} {sense}: cross-backend dual mismatch')
            print(f'n={n} eps={eps}: cross-backend checks PASS', flush=True)


if __name__ == '__main__':
    main()
