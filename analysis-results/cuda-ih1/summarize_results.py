#!/usr/bin/env python3
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE / "full_sweep_64x7"
EXPECTED = [
    "MotorBike", "AHBody_original", "AHBody_renumbered",
    "MTBHPC_original", "MTBHPC_renumbered", "WD_DamBreak_original",
    "WD_DamBreak_renumbered", "Cavity3d_original", "Cavity3d_renumbered",
    "ConicalDiffuser_original", "ConicalDiffuser_renumbered",
]


def cv(values):
    mean = sum(values) / len(values)
    if not mean:
        return 0.0
    return (sum((x - mean) ** 2 for x in values) / len(values)) ** 0.5 / mean * 100


def median(values):
    x = sorted(values)
    n = len(x)
    return x[n // 2] if n % 2 else (x[n // 2 - 1] + x[n // 2]) / 2


def parse_log(path):
    text = path.read_text()
    match = re.search(r"cells=(\d+) internalFaces=(\d+) levels=(\d+) permutationHash=0x([0-9a-f]+)", text)
    if not match:
        raise RuntimeError(f"missing mesh metadata in {path}")
    setup = re.search(
        r"meshAndMatrixMs=([\d.eE+-]+)CPU_IH1_scheduleBuildMs=([\d.eE+-]+)"
        r"sourceBuildMs=([\d.eE+-]+) deviceAllocationMs=([\d.eE+-]+)"
        r" scheduleH2DMs=([\d.eE+-]+) sourceH2DMs=([\d.eE+-]+)", text
    )
    if not setup:
        raise RuntimeError(f"missing setup timings in {path}")
    correct = {}
    for count, diff in re.findall(r"correctness sweeps=(\d+) maxAbsDiff=([\d.eE+-]+)", text):
        correct[int(count)] = float(diff)
    if 1 not in correct or 64 not in correct:
        raise RuntimeError(f"missing correctness preflight in {path}")
    return {
        "cells": int(match.group(1)), "faces": int(match.group(2)),
        "levels": int(match.group(3)), "permutationHash": match.group(4),
        "meshAndMatrixMs": float(setup.group(1)),
        "cpuSchedulePackingMs": float(setup.group(2)),
        "sourceBuildMs": float(setup.group(3)),
        "allocationMs": float(setup.group(4)),
        "scheduleH2DOnceMs": float(setup.group(5)),
        "sourceH2DOnceMs": float(setup.group(6)),
        "maxAbs1": correct[1], "maxAbs64": correct[64],
    }


rows = []
for mesh in EXPECTED:
    meta = parse_log(RUN / f"{mesh}.log")
    with (RUN / f"{mesh}_samples.csv").open(newline="") as f:
        samples = list(csv.DictReader(f))
    if len(samples) != 7:
        raise RuntimeError(f"expected 7 samples for {mesh}; found {len(samples)}")
    sweeps = int(samples[0]["sweeps"])
    device = [float(x["cudaDeviceMs"]) for x in samples]
    launch = [float(x["cudaLaunchAndKernelWallMs"]) for x in samples]
    h2d_psi = [float(x["psiUploadMs"]) for x in samples]
    d2h_psi = [float(x["resultDownloadMs"]) for x in samples]
    steady = [float(x["cudaSteadyWallTotalMs"]) for x in samples]
    cpu = [float(x["cpuIH1Ms"]) for x in samples]
    meta.update({
        "mesh": mesh, "sweepsPerCall": sweeps, "samples": len(samples),
        "cudaEventSequenceMsPerSweep": median(device) / sweeps,
        "cudaEventSequenceCvPct": cv([x / sweeps for x in device]),
        "cudaLaunchKernelMsPerSweep": median(launch) / sweeps,
        "cudaLaunchKernelCvPct": cv([x / sweeps for x in launch]),
        "h2dPsiMedianMsPerCall": median(h2d_psi),
        "d2hPsiMedianMsPerCall": median(d2h_psi),
        "gpuSteadyTotalMedianMsPerCall": median(steady),
        "gpuSteadyTotalMsPerSweep": median(steady) / sweeps,
        "gpuColdFirstCallMedianMs": meta["allocationMs"] + meta["scheduleH2DOnceMs"]
            + meta["sourceH2DOnceMs"] + median(steady),
        "cpuIh1MsPerSweep": median(cpu) / sweeps,
        "cpuCvPct": cv([x / sweeps for x in cpu]),
        "cpuOverCudaLaunchKernel": median(cpu) / median(launch),
    })
    rows.append(meta)

fields = list(rows[0])
out_csv = HERE / "cuda_ih1_summary.csv"
with out_csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

out_json = HERE / "cuda_ih1_summary.json"
import json
out_json.write_text(json.dumps(rows, indent=2) + "\n")

print("mesh,cells,cpu_ms/sweep,cpu_CV%,cuda_event_sequence_ms/sweep,sequence_CV%,H2D_psi_ms/call,D2H_ms/call,GPU_steady_total_ms/call,GPU_cold_first_call_ms")
for r in rows:
    print(
        f"{r['mesh']},{r['cells']},{r['cpuIh1MsPerSweep']:.6f},{r['cpuCvPct']:.2f},"
        f"{r['cudaEventSequenceMsPerSweep']:.6f},{r['cudaEventSequenceCvPct']:.2f},"
        f"{r['h2dPsiMedianMsPerCall']:.6f},{r['d2hPsiMedianMsPerCall']:.6f},"
        f"{r['gpuSteadyTotalMedianMsPerCall']:.6f},{r['gpuColdFirstCallMedianMs']:.6f}"
    )
