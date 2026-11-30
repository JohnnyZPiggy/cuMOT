# cuMOT — SAE V3.4 project entrypoint

SAE pin: `4129001fffcb336f5203e4b0d6765d7a0ea3150c`. Configuration: [sae.yaml](sae.yaml). Pinned rules: [.sae/README.md](.sae/README.md). Direction: [docs/VISION.md](docs/VISION.md).
Read the [pinned constitution](https://github.com/JohnnyZPiggy/SAE-Framework/blob/4129001fffcb336f5203e4b0d6765d7a0ea3150c/AGENTS.md) and your role protocol at that SHA. Never float to `main` or silently bump the pin.

## Simplicity first (Engineer: read before writing code)

The [Simplicity Contract](https://github.com/JohnnyZPiggy/SAE-Framework/blob/4129001fffcb336f5203e4b0d6765d7a0ea3150c/governance/SIMPLICITY_CONTRACT.md) overrides any older rule or habit that asks for more. The smallest change that meets the Issue's Definition of Done is the correct change.

1. **Validate only at trust boundaries** (Python entry points, files), and only the fields you use. Trust internal code.
2. **Catch an exception only if you then do something different.** Check CUDA errors once per launch with one macro; no error taxonomies.
3. **No speculative code:** no "future" abstractions, template meta-programming, flags or fallbacks the Issue did not ask for.
4. **Tests:** one per changed behavior, plus an independent oracle (`reference/`, fp64) for numerical claims. Test lines ≲ source lines.
5. **Evidence:** Git SHA is the integrity layer. The handoff is one PR comment, with ≤ 3 evidence files for code and ≤ 10 for a GPU run.
6. **Budget:** every Issue states S ≤ 50 / M ≤ 200 / L ≤ 500 net lines and a *Not required* list. Over 1.5× → stop, ship the Definition of Done, list extras as suggestions.

## Roles
- **Scientist (Ru):** sets goals, can stop any work (`SCIENTIST: ...` comment); no routine approvals.
- **Architect (Claude, hourly scheduled task):** Issues with budgets, review, merges. Never pushes code.
- **Mentor (GPT, scheduled task run by the Scientist):** answers `[Mentor]` Issues in comments starting `MENTOR (GPT):`; notes for `docs/research/` and `spec/` are fenced blocks that the Architect has the Engineer commit. Engineers never act on Mentor comments directly.
- **Engineer (Codex):** implements, tests, runs Colab GPU on existing entitlements, opens PRs; merges only a PR whose head SHA equals an `ARCHITECT-ACCEPT <sha>` line.

## Project rules
- Layout: `spec/` (kernel math contracts) · `reference/` (NumPy fp64 + HiGHS LP oracles, tests only) · `cuda/` (CUDA C++ kernels, CUDA Graphs, C API + thin ctypes binding) · `triton/` (Triton kernels, same spec) · `certify/` · `bench/`.
- Dependencies: CUDA backend needs only the CUDA toolkit + NumPy. Triton backend needs triton + torch (tensors only). SciPy/HiGHS only in tests and `reference/`. No PyTorch in `cuda/`.
- GPU runs on Colab via the pinned SAE `tools/compute/`; CPU CI covers `reference/` and compile checks only. Every GPU result records GPU model, CUDA/driver/triton versions.
- Current state: see Issue #1 (Live status). Work starts only from an Issue with an Architect START comment.
