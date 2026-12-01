import json
import os
from pathlib import Path
from importlib.metadata import version
import subprocess
import sys

sha = os.environ['SAE_CANDIDATE_SHA']
root = Path('/content/cumot')
subprocess.run(['git', 'clone', 'https://github.com/JohnnyZPiggy/cuMOT', str(root)], check=True)
subprocess.run(['git', '-C', str(root), 'checkout', sha], check=True)
try:
    tests = subprocess.run([sys.executable, '-m', 'pytest', '-v', 'triton/test_triton.py', 'reference'],
                           cwd=root, capture_output=True, text=True, timeout=600)
except subprocess.TimeoutExpired as e:
    tests = subprocess.CompletedProcess(e.cmd, -1, (e.stdout or b'').decode(), 'PYTEST_TIMEOUT')
timing = '''import time, statistics
import numpy as np
import sys
sys.path.insert(0, 'triton')
from cumot_triton import sista
x=np.linspace(-.4,.4,4096); y=np.linspace(-1.,1.,4096)
mu=np.full(4096,1/4096); nu=mu.copy()
times=[]
for k in range(4):
    start=time.perf_counter()
    sista(x,y,mu,nu,.1,max_sweeps=200,tol=0.)
    if k: times.append(time.perf_counter()-start)
print(statistics.median(times))
'''
seconds = None
passed = tests.returncode == 0
if passed:
    try:
        run = subprocess.run([sys.executable, '-c', timing], cwd=root, capture_output=True, text=True, timeout=600)
        passed = run.returncode == 0
        seconds = float(run.stdout.strip()) if passed else None
    except subprocess.TimeoutExpired:
        passed = False
triton = version('triton')
result = dict(source_sha=sha, status='PASS' if passed else 'FAIL', triton=triton,
              python=sys.version, packages={p: version(p) for p in ('numpy', 'scipy', 'pytest', 'torch')},
              device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']),
              nvcc=subprocess.run(['nvcc', '--version'], capture_output=True, text=True).stdout.strip(),
              nvidia_smi=subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout.splitlines()[:3],
              pytest=tests.stdout + tests.stderr,
              timing_seconds=seconds)
Path('/content/cumot-m2-triton.json').write_text(json.dumps(result) + '\n')
