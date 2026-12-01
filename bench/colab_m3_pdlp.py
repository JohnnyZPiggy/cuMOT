import json
import os
from pathlib import Path
from importlib.metadata import version
import subprocess
import sys
import time
import traceback
import importlib.util

install_spec = 'cuopt-cu13==26.6.*'
pip = subprocess.run([sys.executable, '-m', 'pip', 'install', install_spec,
                      '--extra-index-url=https://pypi.nvidia.com'], capture_output=True, text=True)
attempts = [dict(spec=install_spec, exit=pip.returncode, tail=(pip.stdout+pip.stderr).splitlines()[-20:])]
if pip.returncode:
    install_spec = 'cuopt-cu13'
    pip = subprocess.run([sys.executable, '-m', 'pip', 'install', install_spec,
                          '--extra-index-url=https://pypi.nvidia.com'], capture_output=True, text=True)
    attempts.append(dict(spec=install_spec, exit=pip.returncode, tail=(pip.stdout+pip.stderr).splitlines()[-20:]))
result = dict(source_sha=os.environ['SAE_CANDIDATE_SHA'], status='BLOCKED', error='PACKAGE_UNAVAILABLE',
              pip_exit=pip.returncode, pip_attempts=attempts, installed_spec=install_spec if not pip.returncode else None,
              device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']), cells=[])
artifact = Path('/content/cumot-m3-pdlp.json')
if pip.returncode:
    artifact.write_text(json.dumps(result)+'\n')
    sys.exit(0)
try:
    from cuopt import linear_programming as lp
except Exception:
    result['import_tail'] = traceback.format_exc().splitlines()[-20:]
    artifact.write_text(json.dumps(result)+'\n')
    sys.exit(0)
import numpy as np
from scipy import sparse

root = Path('/content/cumot')
subprocess.run(['git', 'clone', 'https://github.com/JohnnyZPiggy/cuMOT', str(root)], check=True)
subprocess.run(['git', '-C', str(root), 'checkout', result['source_sha']], check=True)
subprocess.run(['make', '-C', 'cuda'], cwd=root, check=True)
sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location('cumot_cuda', root/'cuda'/'cumot.py')
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)
from reference.mot import lp_value

result.update(status='FAIL', error=None, cuopt=version('cuopt-cu13'), python=sys.version,
              packages={p: version(p) for p in ('numpy', 'scipy')},
              nvcc=subprocess.run(['nvcc', '--version'], capture_output=True, text=True).stdout)
settings = lp.SolverSettings()
settings.set_parameter('method', int(lp.SolverMethod.PDLP))
settings.set_parameter('time_limit', 600)
settings.set_optimality_tolerance(1e-8)
passed = True
for n in (256, 1024, 2048):
    x = np.sort(np.random.default_rng(0).uniform(-.35, .35, n))
    x -= x.mean()
    y, mu = np.linspace(-1., 1., n), np.full(n, 1/n)
    d = y-x[:, None]
    C = np.abs(d)
    rows = sparse.kron(sparse.eye(n), np.ones((1, n)), format='csr')
    cols = sparse.kron(np.ones((1, n)), sparse.eye(n), format='csr')
    A = sparse.vstack((rows, cols, rows.multiply(d.ravel())), format='csr')
    b = np.r_[mu, mu, np.zeros(n)]
    for sense in (1, -1):
        model = lp.DataModel()
        model.set_csr_constraint_matrix(A.data, A.indices.astype(np.int32), A.indptr.astype(np.int32))
        model.set_constraint_lower_bounds(b)
        model.set_constraint_upper_bounds(b)
        model.set_variable_lower_bounds(np.zeros(n*n))
        model.set_variable_upper_bounds(np.full(n*n, np.inf))
        model.set_objective_coefficients(C.ravel())
        model.set_maximize(sense == -1)
        start = time.perf_counter()
        solution = lp.Solve(model, settings)
        seconds = time.perf_counter()-start
        plan = np.asarray(solution.get_primal_solution(), dtype=np.float64).reshape(n, n)
        residuals = [np.max(np.abs(plan.sum(axis=1)-mu)), np.max(np.abs(plan.sum(axis=0)-mu)),
                     np.max(np.abs((plan*d).sum(axis=1)))]
        objective = float(solution.get_primal_objective())
        status = solution.get_termination_status().name
        record = dict(n=n, sense=sense, status=status, objective=objective, seconds=seconds,
                      method=solution.get_solved_by().name, iterations=int(solution.get_lp_stats()['nb_iterations']),
                      residuals=[float(v) for v in residuals], primal_residual=float(max(residuals)))
        passed &= solution.get_solved_by() == lp.SolverMethod.PDLP
        if status == 'Optimal':
            passed &= record['primal_residual'] <= 1e-6
        start = time.perf_counter()
        phi, _, h, info = cm.newton_sista(x, y, mu, mu, .005, sense=sense, tol=1e-10, max_sweeps=20000)
        lower, upper = cm.k3(x, y, mu, mu, sense*.005*phi, sense*.005*h)
        bound = lower if sense == 1 else upper
        record['cumot'] = dict(bound=bound, sweeps=info['sweeps'], converged=info['converged'],
                               seconds=time.perf_counter()-start)
        if n == 256:
            oracle = lp_value(x, y, mu, mu, C, sense)
            record['highs'] = oracle
            passed &= abs(objective-oracle) <= 1e-6*max(1, abs(oracle))
        passed &= bound <= objective+1e-6 if sense == 1 else bound >= objective-1e-6
        if sense == 1:
            passed &= objective-bound <= .005*np.log(n)+1e-6
        result['cells'].append(record)
result['status'] = 'PASS' if passed else 'FAIL'
artifact.write_text(json.dumps(result)+'\n')
