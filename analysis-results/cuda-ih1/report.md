# CUDA IH1: CPU vs GPU across available mesh variants

## Method

Ran the existing minimal IH1 wavefront schedule on one CPU thread and on an
NVIDIA GeForce RTX 3070 Ti. Build: CUDA 13.3, Release `-O3 -DNDEBUG`, SM 86;
CPU process pinned to logical CPU 2. Each sample ran 64 consecutive sweeps;
there were 2 warmups and 7 measured samples per mesh.

The mesh topology is the dataset-v2 topology. As in the existing isolated
IH1 harness, coefficients come from `tests/harness/ScheduleBuilder.C::makeMatrix`
(synthetic symmetric LDU values), rather than production OpenFOAM field
coefficients. The same CPU-built `WavefrontSchedule`, coefficient values,
natural-index `psi` and `source` were used by both implementations.

The GPU schedule has one kernel launch per wavefront level. A CUDA event pair
surrounds the full sequence of launches for all 64 sweeps. Therefore “CUDA
event sequence” is elapsed time for the GPU stream interval, including any
idle gaps between level launches; it is not a sum of active-kernel durations.
`launch + kernel wall` additionally includes host submission and completion.

Transfer and total definitions:

- **Static H2D**: one-time upload of packed schedule/coefficient arrays plus
  `source`.
- **H2D psi / D2H**: median per 64-sweep call, with input reset and result
  returned outside the measured kernel interval.
- **GPU steady total**: launch+kernel wall time + per-call `psi` H2D + result
  D2H. This is for one 64-sweep call with static arrays already resident.
- **GPU cold first call**: device allocation/context initialization + static
  H2D + GPU steady total. CPU mesh/matrix/schedule construction is excluded and
  measured separately in the summary CSV.

## Results

Times are medians. CPU and CUDA sequence columns are normalized per sweep;
transfer and total columns are per 64-sweep call.

| Mesh | Cells | CPU IH1 ms/sweep | CUDA event sequence ms/sweep | CUDA CV | Static H2D ms | H2D psi ms | D2H ms | GPU steady total ms | GPU cold first call ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MotorBike | 352,253 | 3.074 | 0.790 | 39.59% | 5.915 | 0.353 | 0.471 | 52.167 | 356.437 |
| AHBody original | 2,845,652 | 35.522 | 1.923 | 0.43% | 42.720 | 2.484 | 2.898 | 130.399 | 358.542 |
| AHBody renumbered | 2,845,652 | 29.186 | 3.855 | 20.75% | 32.886 | 2.410 | 2.784 | 256.721 | 437.444 |
| MTBHPC original | 8,613,999 | 159.799 | 6.733 | 0.40% | 96.630 | 7.767 | 8.991 | 454.862 | 811.942 |
| MTBHPC renumbered | 8,613,999 | 132.975 | 9.202 | 2.28% | 115.366 | 7.416 | 7.980 | 613.701 | 900.374 |
| WD_DamBreak original | 9,376,387 | 149.997 | 13.645 | 14.30% | 113.451 | 7.842 | 8.590 | 902.717 | 1,250.508 |
| WD_DamBreak renumbered | 9,376,387 | 44.595 | 9.344 | 13.06% | 127.701 | 8.033 | 9.684 | 626.587 | 958.927 |
| Cavity3d original | 8,000,000 | 133.799 | 11.914 | 1.63% | 103.835 | 6.907 | 7.758 | 786.889 | 1,038.129 |
| Cavity3d renumbered | 8,000,000 | 42.098 | 12.735 | 18.56% | 95.043 | 6.756 | 7.694 | 843.125 | 1,144.225 |
| ConicalDiffuser original | 3,095,547 | 35.805 | 6.890 | 18.10% | 41.061 | 2.788 | 3.087 | 453.294 | 665.700 |
| ConicalDiffuser renumbered | 3,095,547 | 15.943 | 3.405 | 23.08% | 55.619 | 2.798 | 2.903 | 226.710 | 460.861 |

The complete per-sample data also records host launch+kernel wall time and CPU
time. CPU schedule preparation, source construction, device allocation and
permutation hashes are in `cuda_ih1_summary.csv/json`.

## Correctness and measurement quality

All 11 meshes passed CPU/GPU comparisons after one and 64 sweeps. The maximum
absolute difference after 64 sweeps was at most `8.89e-16` (acceptance check:
`1e-12`). No case was bitwise identical; differences are at floating-point
roundoff scale. The recorded cell/face counts and permutation hashes are in the
machine-readable summary.

CPU CV was 1.36–4.07%. CUDA sequence CV was below 3% for AHBody original,
MTBHPC original/renumbered, and Cavity3d original. It was 13–40% for the other
cases, so those CUDA medians are not stable enough for a strong speedup claim.
The per-level launch path is particularly sensitive to launch pacing on those
cases. No GPU clock or power settings were changed. Treat the table as an
initial implementation comparison, not as final tuned CUDA performance.

## Files

- `run_series.sh` — reproducible 11-mesh series (`64` sweeps, `7` samples).
- `full_sweep_64x7/*_samples.csv` — raw samples, including H2D/D2H and totals.
- `full_sweep_64x7/*.log` — correctness, setup and summary output per mesh.
- `cuda_ih1_summary.csv/json` — consolidated results.
