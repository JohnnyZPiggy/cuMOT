import json
import os
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import subprocess
import sys

sha = os.environ['SAE_CANDIDATE_SHA']
root = Path('/content/cumot')
subprocess.run(['git', 'clone', 'https://github.com/JohnnyZPiggy/cuMOT', str(root)], check=True)
subprocess.run(['git', '-C', str(root), 'checkout', sha], check=True)
build = subprocess.run(['make', '-C', 'cuda'], cwd=root, capture_output=True, text=True)
tests = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'cuda/test_cuda.py', 'reference'],
                       cwd=root, capture_output=True, text=True) if build.returncode == 0 else None
timing = '''import time, statistics
import numpy as np
from cuda.cumot import sista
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
passed = build.returncode == 0 and tests is not None and tests.returncode == 0
if passed:
    run = subprocess.run([sys.executable, '-c', timing], cwd=root, capture_output=True, text=True, check=True)
    seconds = float(run.stdout.strip())
    print(f'm=n=4096 eps=0.1 sweeps=200 median_of_3_seconds={seconds}')
try:
    triton = version('triton')
except PackageNotFoundError:
    triton = 'NOT_INSTALLED'
result = dict(source_sha=sha, status='PASS' if passed else 'FAIL', triton=triton,
              python=sys.version, packages={p: version(p) for p in ('numpy', 'scipy', 'pytest')},
              device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']),
              nvcc=subprocess.run(['nvcc', '--version'], capture_output=True, text=True).stdout.strip(),
              nvidia_smi=subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout.splitlines()[:3],
              build=build.stdout + build.stderr, pytest=tests.stdout + tests.stderr if tests else 'NOT_RUN',
              timing_seconds=seconds)
Path('/content/cumot-m1.json').write_text(json.dumps(result) + '\n')
