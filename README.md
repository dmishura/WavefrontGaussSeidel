# Wavefront Gauss-Seidel Lab

This public repository explores Gauss-Seidel smoothers for OpenFOAM-style
LDU matrices. It contains a standalone compatibility layer, realistic mesh
workloads, correctness tests, performance benchmarks, and experimental
wavefront/Index-Kahn implementations for serial, OpenMP, and SIMD execution.

The main goal is to understand how dependency scheduling, data layout, cache
locality, and parallel execution affect smoothing quality and performance,
while keeping the original OpenFOAM Gauss-Seidel implementation as the
reference baseline.

The OpenMP implementation is included as a straightforward parallelization
example. No OpenMP-specific tuning or optimization has been applied: it runs
essentially "as is", and its current performance results are unlikely to be
optimal.

The repository also contains experimental OpenFOAM v2606 integration patches.
OpenFOAM source trees themselves are treated as external, immutable references.
The author is currently working on integration with OpenFOAM/GAMG, but
this integration is still under development and is not ready for production
use.

## Sequential performance: packing vs. Index-Kahn ordering

- `ReferenceGS` — original OpenFOAM-style Gauss–Seidel implementation
- `PackedReferenceGS` — the same lexicographic Gauss–Seidel sweep on a packed CSR-like matrix representation
- `IndexKahn1024` — packed Index-Kahn traversal with width 1024 (IH1)

Benchmark conditions:

- GCC `-O2`, 1 thread, pinned to CPU 2
- 5 samples × 81 sweeps, 3 sweeps per benchmark call
- randomized benchmark order

| Mesh | Original, ms | Packed, ms | IK-1024, ms | Packed / Original | IK / Original | IK / Packed |
|---|---:|---:|---:|---:|---:|---:|
| MTB example | 3.562 | 2.434 | 2.448 | 1.463× | 1.455× | 0.994× |
| AHBody original | 23.406 | 19.934 | 20.344 | 1.174× | 1.151× | 0.980× |
| AHBody renumbered | 20.394 | 17.356 | 16.478 | 1.175× | 1.238× | 1.053× |
| MTBHPC original | 109.009 | 82.856 | 81.589 | 1.316× | 1.336× | 1.016× |
| MTBHPC renumbered | 94.579 | 64.010 | 61.412 | 1.478× | 1.540× | 1.042× |
| WD DamBreak original | 111.299 | 100.805 | 79.516 | 1.104× | 1.400× | 1.268× |
| WD DamBreak renumbered | 54.949 | 45.649 | 44.848 | 1.204× | 1.225× | 1.018× |

### Interpretation

For most meshes, matrix packing accounts for the majority of the single-thread performance improvement. Once the matrix is packed, `IndexKahn1024` is usually within a few percent of packed lexicographic Gauss–Seidel.

This means that Index-Kahn should not be interpreted primarily as a single-thread optimization. Its main purpose is to expose parallelism while retaining nearly the same sequential throughput as a well-packed lexicographic Gauss–Seidel implementation.

There is, however, one important exception: `WD DamBreak original`. On this mesh, Index-Kahn is 1.268× faster than packed lexicographic Gauss–Seidel. After `renumberMesh`, the difference drops to only 1.018×.

This strongly suggests that the large gain on the original WD DamBreak mesh comes from improved memory locality caused by the Index-Kahn traversal order. In other words, Index-Kahn can sometimes act as an implicit renumbering/locality optimization in addition to exposing parallelism.

Overall, the sequential results suggest three partially independent performance effects:

1. **Matrix packing** reduces the overhead of the original sparse matrix representation and makes row data contiguous.
2. Standard OpenFOAM **mesh renumbering** improves memory locality of the mesh data structures in general, benefiting Gauss–Seidel as well as other mesh-based operations.
3. **Index-Kahn ordering** exposes parallelism and can additionally improve locality on poorly numbered meshes.

Across most tested meshes, packing dominates the single-thread speedup, while Index-Kahn preserves that performance and provides the structure required for parallel execution.

## Mesh Tomography: GS indirect-access non-locality

`tools/visualize_ih1_locality.py` writes two kinds of XY, XZ and YZ maps in
physical mesh space. The renumbering map colors each original physical cell by
its new position in the GS cell order, from first to last. The locality maps
show per-cell sums of non-sequential index jumps in the indirect neighbour
access stream. Neighbour indices come from `uPtr[facei]`; that same sequence
addresses `psiPtr` in gather and `bPrimePtr` in scatter, so one locality map
describes the index pattern for both arrays. It measures address-index
non-locality, not cache misses or operation counts.

For each cell row, neighbours retain the actual packed order: incoming faces
first, then outgoing faces, with face ID order preserved within each group.
Indices refer to original physical cells. A transition contributes `abs(Δ)`
when `abs(Δ) > 1`; adjacent and repeated indices contribute zero. The maps
include transitions between consecutive non-empty rows. Natural GS and the
supplied permuted order share a linear P99 scale within each case. Pass
`--normalization shared` to use one scale across multiple cases. Output is
written below the mesh and permutation-level directory.

Numbering has two map types. `{variant}_numbering.png` shows the global
gradient over the complete GS sweep. The additional
`{variant}_numbering_cyclic_P{P}.png` maps repeat that same blue-to-yellow
gradient every `P` new cell IDs, exposing the local order within each period.
By default, the visualizer writes periods 64, 256, 1024 and 4096. Override
them with `--cyclic-periods 128,512`; each value must be at least 2. Cyclic
maps include a fixed colormap legend labelled from `0` to `P-1` and identify
those endpoints as cells within the period.

### Generate MotorBike locality images

Fetch and unpack the mesh, then export cell centres with the project utility:

```bash
python3 meshes/fetch_mesh.py MTB_example
mkdir -p /tmp/motorbike-locality
tar -xzf meshes/MTB_example_polyMesh.tgz -C /tmp/motorbike-locality
cmake --build build-cmake --target mesh_centres_export -j 4
build-cmake/mesh_centres_export \
    /tmp/motorbike-locality/MTB_example_polyMesh \
    /tmp/motorbike-locality/MotorBike.ihcentres
```

Run the visualizer with a v2 IH1 permutation and write the maps to a separate
output directory:

```bash
python3 tools/visualize_ih1_locality.py \
    --mesh MotorBike=/tmp/motorbike-locality/MTB_example_polyMesh \
    --permutation MotorBike=analysis-results/face-structural/generated/MotorBike/MotorBike/IH1W1024.ihperm \
    --centroids MotorBike=/tmp/motorbike-locality/MotorBike.ihcentres \
    --output-dir analysis-results/ih1-locality/motorbike-psi-jumps
```

This writes `IH1W1024_numbering.png`,
`IH1W1024_numbering_cyclic_P64.png`,
`IH1W1024_numbering_cyclic_P256.png`,
`IH1W1024_numbering_cyclic_P1024.png`,
`IH1W1024_numbering_cyclic_P4096.png`,
`naturalGS_psiTotalJump_read.png`, and
`IH1permuted_psiTotalJump_read.png` under
`motorbike-psi-jumps/MotorBike/L0/`. The two locality maps use one shared
scale. Use another `NAME=PATH` triplet to visualize a different mesh or
permutation. The permutation must include `levelStarts` (v2 format).

## Test meshes

The benchmark meshes used by this project are published in the dedicated
[`dmishura/OpenFOAM-Benchmark-Meshes`](https://github.com/dmishura/OpenFOAM-Benchmark-Meshes)
repository as GitHub Release assets. The current dataset is `dataset-v1`.
Archives are downloaded on demand and cached under `meshes/`; they are not
stored in this repository.

```bash
python3 meshes/fetch_mesh.py MTB_example
python3 meshes/fetch_mesh.py MTBHPC_small renumbered
python3 meshes/fetch_mesh.py --all
```

The default Make and CMake MotorBike preparation paths fetch the one required
archive automatically. See [`meshes/README.md`](meshes/README.md) for cache,
verification, offline-use, and custom-workload details.

## Process-isolated benchmark runner

`tools/benchmark_runner.py` supports two isolation levels. The compatible
default, `task`, runs every mesh/solver/repetition tuple in a fresh process.
`series` runs all selected solvers and Google Benchmark repetitions for one
mesh in one process, so mesh loading, hierarchy construction, repacking, and
index preparation occur once per series. A failed series is retried as a unit.
Child stdout/stderr is retained in per-run log files instead of being echoed to
the terminal. Successful runs are resumable, checkpoints are written
atomically, and `results.csv` plus `summary.csv` are refreshed after each run.
Runner diagnostics support `quiet` (default), `normal`, and `debug` modes.
The run fingerprint covers the benchmark binary, mesh contents, solver
arguments, plan, and effective OpenMP settings, so incompatible results are
kept in separate namespaces. Failed attempts retain their own logs, and only
hash-verified complete JSON contributes to CSV output.

Copy and edit `tools/benchmark_plan.example.json`, then run:

```bash
python3 tools/benchmark_runner.py --plan tools/benchmark_plan.example.json
```

The existing benchmark executables and Google Benchmark output remain
unchanged; the runner stores their native JSON beside each complete raw log.

## Usage and attribution

The original work in this repository may be used, modified, and redistributed
freely, provided that credit is given to **Dmitry Mishura** and this repository
is identified as the source.

Files copied or derived from OpenFOAM remain subject to their original GNU
General Public License and copyright notices. Third-party components retain
their respective licenses.
