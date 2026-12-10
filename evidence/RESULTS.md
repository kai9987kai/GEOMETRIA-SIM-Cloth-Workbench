# FORGE measured results

Snapdragon X Plus (8-core) @ 3.30 GHz, Windows-11-10.0.28120-SP0, win-amd64.
Protocol SHA-256 `f67e9eb064527d2ba09514d64542c758d94f4dfb7e4d3187c22955cabbc42ef0`. Full holdout. Timings include the solver and exclude scene loading, HTTP, and rendering.

| Run | Median ms | p95 ms | Valid/requested | Converged | Failed | Max skin breach m | Max stretch | Mean reference RMS m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A / fixed | 17.218 | 22.889 | 720/720 | 0 | 0 | 0.000025 | 1.6159 | 0.043167 |
| B / adaptive | 16.028 | 23.609 | 720/720 | 336 | 0 | 0.000025 | 1.6159 | 0.043124 |
| C / implicit | 23.649 | 45.170 | 720/720 | 456 | 0 | 0.000024 | 1.4632 | 0.069919 |
| D / learned | 24.398 | 52.570 | 720/720 | 480 | 0 | 0.000024 | 1.3300 | 0.063500 |
| E / specialized | 24.114 | 56.271 | 720/720 | 480 | 0 | 0.000024 | 1.3300 | 0.063500 |
| F8 / int8 | 23.232 | 55.109 | 720/720 | 482 | 0 | 0.000024 | 1.3304 | 0.063396 |
| F4 / int4 | 18.112 | 55.156 | 642/720 | 456 | 2 | 0.000024 | 1.3003 | 0.064754 |
| G / webgpu | 33.673 | 71.404 | 720/720 | 480 | 0 | 0.000024 | 1.3300 | 0.063500 |

Specialised float p95 reduction from portable C99: **-7.0%**. 20% runtime target missed.
Float Python/C99 proposal, decision and rollout parity: **pass**.
Parity compares line-search weights and rejected proposals, plus stop and retry decisions.

## Decision gates

- **Learning.** Portable learning converged on 480 frames versus 456 for conventional implicit. Budget-limited frames and gaps in the independent high-budget reference prevent a full matched-quality pass.
- **Storage.** Scene settings are resident in the workbench. Transition tests include geometry reconstruction, and the memory savings of the small bundled packs are modest.
- **Build size.** Portable float DLL 95,867 B. Portable and specialised float DLL 97,965 B. Combined DLL with INT8/INT4 99,550 B.
- **INT8.** Failed the 0.003 m rollout-RMS limit and equal-length gate. Worst RMS 0.119050 m.
- **INT4.** Failed the 0.025 m rollout-RMS limit and equal-length gate. Worst RMS 0.093048 m.
- **WebGPU.** Qualcomm(R) Adreno(TM) X1-45 GPU via Vulkan. Timed calls include dispatch and CPU–GPU transfers.

## Scene results and limitations

- **panel-easy** (99 vertices). Reference {'converged': 68, 'failed': 1}. B/0 {'converged': 72}, E/0 {'converged': 72}, F8/0 {'converged': 72}, C/0 {'converged': 72}, F4/0 {'converged': 72}, G/0 {'converged': 72}, D/0 {'converged': 72}, A/0 {'iteration_budget': 72}, C/1 {'converged': 72}, F8/1 {'converged': 72}, D/1 {'converged': 72}, F4/1 {'converged': 72}, E/1 {'converged': 72}, A/1 {'iteration_budget': 72}, B/1 {'converged': 72}, G/1 {'converged': 72}.
- **flag-easy** (196 vertices). Reference {'converged': 72}. B/0 {'converged': 72}, E/0 {'converged': 71, 'iteration_budget': 1}, F8/0 {'converged': 71, 'iteration_budget': 1}, C/0 {'converged': 71, 'iteration_budget': 1}, F4/0 {'converged': 71, 'iteration_budget': 1}, G/0 {'converged': 71, 'iteration_budget': 1}, D/0 {'converged': 71, 'iteration_budget': 1}, A/0 {'iteration_budget': 72}, C/1 {'converged': 71, 'iteration_budget': 1}, F8/1 {'converged': 71, 'iteration_budget': 1}, D/1 {'converged': 71, 'iteration_budget': 1}, F4/1 {'converged': 71, 'iteration_budget': 1}, E/1 {'converged': 71, 'iteration_budget': 1}, A/1 {'iteration_budget': 72}, B/1 {'converged': 72}, G/1 {'converged': 71, 'iteration_budget': 1}.
- **cape-hard** (154 vertices). Reference {'converged': 70, 'iteration_budget': 2}. B/0 {'iteration_budget': 67, 'converged': 5}, E/0 {'iteration_budget': 21, 'converged': 51}, F8/0 {'iteration_budget': 20, 'converged': 52}, C/0 {'iteration_budget': 35, 'converged': 37}, F4/0 {'iteration_budget': 18, 'converged': 54}, G/0 {'iteration_budget': 21, 'converged': 51}, D/0 {'iteration_budget': 21, 'converged': 51}, A/0 {'iteration_budget': 72}, C/1 {'iteration_budget': 35, 'converged': 37}, F8/1 {'iteration_budget': 20, 'converged': 52}, D/1 {'iteration_budget': 21, 'converged': 51}, F4/1 {'iteration_budget': 18, 'converged': 54}, E/1 {'iteration_budget': 21, 'converged': 51}, A/1 {'iteration_budget': 72}, B/1 {'iteration_budget': 67, 'converged': 5}, G/1 {'iteration_budget': 21, 'converged': 51}.
- **panel-hard** (238 vertices). Reference {'converged': 33, 'failed': 1}. B/0 {'converged': 19, 'iteration_budget': 53}, E/0 {'converged': 46, 'iteration_budget': 26}, F8/0 {'converged': 46, 'iteration_budget': 26}, C/0 {'converged': 48, 'iteration_budget': 24}, F4/0 {'converged': 31, 'iteration_budget': 2, 'failed': 1}, G/0 {'converged': 46, 'iteration_budget': 26}, D/0 {'converged': 46, 'iteration_budget': 26}, A/0 {'iteration_budget': 72}, C/1 {'converged': 48, 'iteration_budget': 24}, F8/1 {'converged': 46, 'iteration_budget': 26}, D/1 {'converged': 46, 'iteration_budget': 26}, F4/1 {'converged': 31, 'iteration_budget': 2, 'failed': 1}, E/1 {'converged': 46, 'iteration_budget': 26}, A/1 {'iteration_budget': 72}, B/1 {'converged': 19, 'iteration_budget': 53}, G/1 {'converged': 46, 'iteration_budget': 26}.
- **cape-ood** (388 vertices). Reference {'iteration_budget': 4, 'failed': 1}. B/0 {'iteration_budget': 72}, E/0 {'iteration_budget': 72}, F8/0 {'iteration_budget': 72}, C/0 {'iteration_budget': 72}, F4/0 {'iteration_budget': 72}, G/0 {'iteration_budget': 72}, D/0 {'iteration_budget': 72}, A/0 {'iteration_budget': 72}, C/1 {'iteration_budget': 72}, F8/1 {'iteration_budget': 72}, D/1 {'iteration_budget': 72}, F4/1 {'iteration_budget': 72}, E/1 {'iteration_budget': 72}, A/1 {'iteration_budget': 72}, B/1 {'iteration_budget': 72}, G/1 {'iteration_budget': 72}.

A trajectory is compared until the first failed step in either rollout. The high-budget reference is numerical and the raw receipts retain its residual and failed steps. XPBD uses a displacement stopping rule, so its convergence count is solver-local. Stretch, skin breach and trajectory RMS use the same definitions across solvers.

## Storage

| Mode | First visible ms | Warm p95 ms | Peak traced bytes | Bytes read |
|---|---:|---:|---:|---:|
| resident | 0.263 | 0.651 | 608641 | 820 |
| ondemand | 5.567 | 6.952 | 550824 | 1214 |
| prefetched | 5.309 | 0.217 | 550604 | 1214 |

Resident startup and idle prefetch are itemized in the JSON. Traced memory covers Python allocations tracked by tracemalloc. Bytes read count requested file bytes, with no inference about physical disk I/O. Process RSS and available page faults are reported separately.

## Release

Adaptive XPBD is the default. Learned backends are experimental. Collision evidence covers swept cloth vertices against analytic colliders. This study makes no claim about cloth self-contact, full GPU physics, or performance at production mesh sizes.
