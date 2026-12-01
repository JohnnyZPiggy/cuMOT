# M3 web Colab benchmark

Open `bench/cuMOT_benchmarks.ipynb` in https://colab.research.google.com/ (GitHub tab,
repository `JohnnyZPiggy/cuMOT`, choose the PR branch until it is merged).
Choose Runtime → Change runtime type → GPU → **T4 first**; L4/A100 may be used if available.
Run cells in order: GPU check, pinned checkout/install/build, quick n=256 smoke,
full grid, download. No secrets or Drive mount are needed. Inspect `SHA` before running.

Setup usually takes 1–3 minutes. The GPU smoke targets less than 1 minute after setup;
it skips the LP oracle. The full grid also runs the two n=256 HiGHS LP senses (allow
1–3 minutes CPU time). Large cells can take minutes to hours; timings are unmeasured,
so allow up to 2 hours per cell and interrupt if needed. Progress prints each cell and
estimates remaining time from completed cells; this is an estimate, not a guarantee.

From the repository root, one cell (both backends), or the full grid:

```sh
python bench/m3_benchmark.py --n 1024 --eps 0.02
python bench/m3_benchmark.py --all
```

Use `--backend cuda` or `--backend triton` to isolate a backend. For CPU validation:
`python bench/m3_benchmark.py --smoke --cpu-only` (GPU skipped, n=256 HiGHS executed).
Each JSON records the exact checkout SHA, environment, seed, solver counters, residuals,
duals and L/U. PASS means the executed checks passed; inspect `converged` separately.
The CPU smoke never represents a GPU pass. Cross-backend dual checks print after both
backends of a cell finish; a failed check exits nonzero, so retain notebook output too.

To resume in the same runtime, rerun the grid cell: existing PASS JSONs at the same SHA
are skipped. Failed or different-SHA files must be moved away before rerunning.
Colab may erase `/content` after disconnection: download periodically. In a new runtime,
rerun setup at the **same SHA**, upload the saved zip, extract it to `bench/out/`, then
rerun the grid. Without saved JSONs, lost cells must be recomputed. Do not mix devices
in one results directory: use separate zips per device/runtime.

Run the final download cell and **attach the zip to Issue #58**, along with the notebook
output and any failures. GPU correctness/performance remains unverified until those
results are reviewed; do not infer it from this notebook or CPU CI.
