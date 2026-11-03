# CUDA IH1: direct launches vs CUDA Graph

Comparison of the unchanged per-level `ih1LevelKernel` launch sequence against a CUDA Graph containing exactly one sweep. Both modes use the same explicit stream, level order, kernel arguments, launch dimensions, schedule, coefficients, and H2D/D2H handling. The graph is captured and instantiated once; graph build/instantiate is excluded from steady-state timings and reported separately.

## Measurement

- IntelM2 host; NVIDIA GeForce RTX 3070 Ti; CPU affinity 2; `OMP_NUM_THREADS=1`.
- 64 consecutive sweeps/sample, 2 warmups, 7 measured samples per mode; deterministic randomized mode ordering (seed `3235516980`).
- Timing column uses CUDA event elapsed time around the full 64-sweep kernel sequence, divided by 64. It includes any GPU idle gaps while direct launches are being submitted, which are relevant to host launch starvation; it is not a sum of active kernel durations.
- `CUDA CV` below is the sample CV for the event-sequence time, shown as direct/graph percent. Per-sample raw timings are retained.
- Schedule/coefficient/source transfers and device allocation are one-time setup. Per-sample `psi` H2D and result D2H remain outside the event interval and are separately recorded in raw CSV.
- Numerical checks compare direct and graph paths with the CPU IH1 reference after 1 and 64 sweeps. All 11 meshes passed; maximum absolute differences were below `9e-16`.

## Performance

| Mesh | CPU IH1 ms/sweep | CUDA direct ms/sweep | CUDA Graph ms/sweep | Graph/direct | CUDA CV direct/graph | Levels | Mean rows/level | Median rows/level | Levels <256 | Levels <1024 | Graph build+instantiate ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MotorBike | 3.137 | 0.856 | 0.326 | 2.63× | 33.8% / 1.0% | 49 | 7189 | 343 | 46.9% | 61.2% | 0.465 |
| AHBody_original | 35.882 | 1.921 | 1.773 | 1.08× | 0.6% / 0.4% | 38 | 74886 | 3978 | 28.9% | 36.8% | 0.695 |
| AHBody_renumbered | 28.123 | 4.363 | 1.854 | 2.35× | 18.6% / 0.4% | 249 | 11428 | 1781 | 21.7% | 42.2% | 1.851 |
| MTBHPC_original | 158.375 | 6.700 | 6.422 | 1.04× | 4.4% / 4.3% | 65 | 132523 | 999 | 18.5% | 50.8% | 0.918 |
| MTBHPC_renumbered | 128.547 | 9.344 | 7.224 | 1.29× | 2.5% / 0.2% | 462 | 18645 | 11687 | 19.9% | 28.1% | 4.368 |
| WD_DamBreak_original | 138.432 | 14.927 | 7.528 | 1.98× | 9.1% / 0.2% | 748 | 12535 | 15376 | 5.7% | 11.8% | 5.806 |
| WD_DamBreak_renumbered | 43.660 | 10.543 | 3.866 | 2.73× | 18.6% / 0.2% | 746 | 12569 | 15329 | 5.9% | 11.8% | 5.565 |
| Cavity3d_original | 124.724 | 12.016 | 7.819 | 1.54× | 1.8% / 0.2% | 600 | 13333 | 11342 | 7.3% | 14.7% | 1.655 |
| Cavity3d_renumbered | 41.837 | 9.121 | 3.694 | 2.47× | 27.5% / 0.1% | 781 | 10243 | 10855 | 5.6% | 11.3% | 2.200 |
| ConicalDiffuser_original | 35.083 | 8.388 | 2.251 | 3.73× | 20.1% / 0.2% | 498 | 6216 | 7860 | 5.4% | 10.8% | 2.794 |
| ConicalDiffuser_renumbered | 15.117 | 4.649 | 1.450 | 3.21× | 19.1% / 0.6% | 312 | 9922 | 12172 | 7.4% | 13.5% | 2.932 |

## Schedule diagnostics

All levels in these schedules were non-empty. Threshold columns show `count (percentage of non-empty levels)`.

| Mesh | Cells | Levels | Rows/level min / P10 / P50 / P90 / P95 / max | <32 | <128 | <256 | <1024 |
|---|---:|---:|---|---:|---:|---:|---:|
| MotorBike | 352,253 | 49 | 1 / 28 / 343 / 34489 / 45702 / 50141 | 5 (10.2%) | 18 (36.7%) | 23 (46.9%) | 30 (61.2%) |
| AHBody_original | 2,845,652 | 38 | 2 / 19 / 3978 / 330741 / 551756 / 565098 | 8 (21.1%) | 10 (26.3%) | 11 (28.9%) | 14 (36.8%) |
| AHBody_renumbered | 2,845,652 | 249 | 1 / 28 / 1781 / 39704 / 43737 / 46820 | 25 (10.0%) | 38 (15.3%) | 54 (21.7%) | 105 (42.2%) |
| MTBHPC_original | 8,613,999 | 65 | 1 / 80 / 999 / 550752 / 931122 / 1253550 | 4 (6.2%) | 8 (12.3%) | 12 (18.5%) | 33 (50.8%) |
| MTBHPC_renumbered | 8,613,999 | 462 | 1 / 63 / 11687 / 55951 / 58676 / 62585 | 39 (8.4%) | 66 (14.3%) | 92 (19.9%) | 130 (28.1%) |
| WD_DamBreak_original | 9,376,387 | 748 | 1 / 741 / 15376 / 20159 / 20222 / 20286 | 12 (1.6%) | 30 (4.0%) | 43 (5.7%) | 88 (11.8%) |
| WD_DamBreak_renumbered | 9,376,387 | 746 | 1 / 741 / 15329 / 20297 / 20426 / 20543 | 14 (1.9%) | 30 (4.0%) | 44 (5.9%) | 88 (11.8%) |
| Cavity3d_original | 8,000,000 | 600 | 1 / 465 / 11342 / 28886 / 29535 / 29760 | 14 (2.3%) | 30 (5.0%) | 44 (7.3%) | 88 (14.7%) |
| Cavity3d_renumbered | 8,000,000 | 781 | 1 / 820 / 10855 / 17696 / 18125 / 18577 | 14 (1.8%) | 30 (3.8%) | 44 (5.6%) | 88 (11.3%) |
| ConicalDiffuser_original | 3,095,547 | 498 | 1 / 868 / 7860 / 7917 / 7917 / 7917 | 9 (1.8%) | 20 (4.0%) | 27 (5.4%) | 54 (10.8%) |
| ConicalDiffuser_renumbered | 3,095,547 | 312 | 1 / 519 / 12172 / 15834 / 15834 / 15834 | 9 (2.9%) | 16 (5.1%) | 23 (7.4%) | 42 (13.5%) |

## Interpretation

CUDA Graph improved the median event-sequence time on every tested mesh, from **1.04×** (MTBHPC original) to **3.73×** (ConicalDiffuser original). Graph build and instantiation cost ranged from 0.465 to 5.806 ms and is amortized if the schedule/graph is reused. The largest relative gains tend to occur on schedules with many levels, though level count alone does not determine the gain.

The controlled change removes repeated host submissions of individual level kernels from the steady-state sweep. The event interval also captures periods when direct mode has not yet queued enough GPU work, so the measured reduction is the practical launch-sequence cost for this host/runtime combination, not a pure measurement of CPU launch instructions. Graph execution still performs one host graph launch per sweep.

Direct-mode variability is high on several meshes (notably MotorBike, AHBody renumbered, WD renumbered, Cavity3d renumbered, and both ConicalDiffuser cases). Graph CV is much lower in these cases. Treat those direct medians as less stable; all 7 raw samples are available, and the graph-vs-direct comparison should be read alongside the CV rather than as a precise universal factor.

For the sweep itself, direct per-level launches impose a substantial host-side submission/queueing penalty where there are many small levels. CUDA Graph cuts the measured sequence time on all cases, but it does not reduce coefficient work or the GPU kernel’s active execution time. This experiment isolates launch-sequence overhead and does not include a solver/GAMG end-to-end comparison.

## Artifacts

- Raw per-mesh logs and 7×2 timing samples: `analysis-results/cuda-ih1/full_sweep_64x7_direct_vs_graph/`.
- Machine-readable aggregate: `analysis-results/cuda-ih1/cuda_ih1_graph_summary.csv` and `.json`.
- Runner: `analysis-results/cuda-ih1/run_series.sh`.
- Summary generator: `analysis-results/cuda-ih1/summarize_graph_results.py`.
- Build target: `/tmp/wfgs-cuda-build/cuda_ih1_bench`.

Build and graph construction timings are not included in the steady-state kernel time. Existing direct-only result files were preserved.
