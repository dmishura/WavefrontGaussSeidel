#!/usr/bin/env bash
set -euo pipefail

WFGS_ROOT="${WFGS_ROOT:-/home/dmishura/uGS/WavefrontGaussSeidel}"
MESH_ROOT="${MESH_ROOT:-/tmp/cuda-meshes}"
BENCH="${CUDA_IH1_BENCH:-/tmp/wfgs-cuda-build/cuda_ih1_bench}"
OUT_DIR="${OUT_DIR:-$WFGS_ROOT/analysis-results/cuda-ih1/full_sweep_64x7_direct_vs_graph}"

mkdir -p "$OUT_DIR"
meshes=(
    MotorBike
    AHBody_original AHBody_renumbered
    MTBHPC_original MTBHPC_renumbered
    WD_DamBreak_original WD_DamBreak_renumbered
    Cavity3d_original Cavity3d_renumbered
    ConicalDiffuser_original ConicalDiffuser_renumbered
)

for mesh in "${meshes[@]}"; do
    if [[ "$mesh" == MotorBike ]]; then
        mesh_path="$WFGS_ROOT/analysis-results/face-structural/source/MotorBike/polyMesh"
    else
        mesh_path="$MESH_ROOT/$mesh/polyMesh"
    fi
    [[ -f "$mesh_path/owner" ]] || { echo "Missing owner: $mesh_path/owner" >&2; exit 2; }
    csv="$OUT_DIR/${mesh}_samples.csv"
    log="$OUT_DIR/${mesh}.log"
    [[ ! -e "$csv" && ! -e "$log" ]] || { echo "Refusing to overwrite $mesh results" >&2; exit 2; }
    echo "Running $mesh"
    taskset -c 2 env OMP_NUM_THREADS=1 "$BENCH" \
        --mesh "$mesh_path" --sweeps 64 --repetitions 7 --warmups 2 \
        --csv "$csv" >"$log" 2>&1
done
