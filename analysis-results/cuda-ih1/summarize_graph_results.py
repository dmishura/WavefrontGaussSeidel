#!/usr/bin/env python3
import csv
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE / "full_sweep_64x7_direct_vs_graph"
EXPECTED = [
    "MotorBike", "AHBody_original", "AHBody_renumbered",
    "MTBHPC_original", "MTBHPC_renumbered", "WD_DamBreak_original",
    "WD_DamBreak_renumbered", "Cavity3d_original", "Cavity3d_renumbered",
    "ConicalDiffuser_original", "ConicalDiffuser_renumbered",
]


def median(values):
    values = sorted(values)
    n = len(values)
    return values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2


def cv(values):
    mean = sum(values) / len(values)
    if mean == 0:
        return 0.0
    return math.sqrt(sum((x - mean) ** 2 for x in values) / len(values)) / mean * 100


def require_match(pattern, text, path):
    match = re.search(pattern, text)
    if not match:
        raise RuntimeError(f"missing '{pattern}' in {path}")
    return match


rows = []
for mesh in EXPECTED:
    log_path = RUN / f"{mesh}.log"
    text = log_path.read_text()
    mesh_info = require_match(
        r"cells=(\d+) internalFaces=(\d+) levels=(\d+) permutationHash=0x([0-9a-f]+)",
        text, log_path,
    )
    schedule = require_match(
        r"schedule nCells=(\d+) nLevels=(\d+) nonEmptyLevels=(\d+) "
        r"rowsPerLevelMin=([\d.]+) mean=([\d.]+) median=([\d.]+) "
        r"p10=([\d.]+) p90=([\d.]+) p95=([\d.]+) max=([\d.]+) "
        r"rowsLt32=(\d+) rowsLt32Pct=([\d.]+) "
        r"rowsLt128=(\d+) rowsLt128Pct=([\d.]+) "
        r"rowsLt256=(\d+) rowsLt256Pct=([\d.]+) "
        r"rowsLt1024=(\d+) rowsLt1024Pct=([\d.]+)",
        text, log_path,
    )
    setup = require_match(
        r"deviceAllocationMs=([\d.eE+-]+) scheduleH2DMs=([\d.eE+-]+) "
        r"sourceH2DMs=([\d.eE+-]+) graphBuildInstantiateMs=([\d.eE+-]+)",
        text, log_path,
    )
    correct = {}
    for variant, sweeps, diff in re.findall(
        r"correctness variant=(direct|graph) sweeps=(\d+) maxAbsDiff=([\d.eE+-]+)", text
    ):
        correct[(variant, int(sweeps))] = float(diff)
    if len(correct) != 4:
        raise RuntimeError(f"missing direct/graph 1- and 64-sweep correctness in {log_path}")

    with (RUN / f"{mesh}_samples.csv").open(newline="") as f:
        samples = list(csv.DictReader(f))
    sweeps = int(samples[0]["sweeps"])
    by_variant = {name: [s for s in samples if s["variant"] == name] for name in ("direct", "graph")}
    if any(len(group) != 7 for group in by_variant.values()):
        raise RuntimeError(f"expected 7 samples for each mode in {mesh}")

    variants = {}
    for name, group in by_variant.items():
        event = [float(s["cudaEventSequenceMs"]) / sweeps for s in group]
        wall = [float(s["cudaLaunchAndKernelWallMs"]) / sweeps for s in group]
        steady = [float(s["cudaSteadyWallTotalMs"]) for s in group]
        variants[name] = {
            "eventMsPerSweep": median(event), "eventCvPct": cv(event),
            "launchWallMsPerSweep": median(wall), "launchWallCvPct": cv(wall),
            "steadyTotalMsPerCall": median(steady),
            "h2dPsiMsPerCall": median([float(s["psiUploadMs"]) for s in group]),
            "d2hPsiMsPerCall": median([float(s["resultDownloadMs"]) for s in group]),
        }
    direct, graph = variants["direct"], variants["graph"]
    cpu_by_sample = {}
    for s in samples:
        cpu_by_sample.setdefault(int(s["sample"]), float(s["cpuIH1Ms"]))
    cpu_per_sweep = [value / sweeps for value in cpu_by_sample.values()]
    allocation = float(setup.group(1))
    static_h2d = float(setup.group(2)) + float(setup.group(3))
    graph_build = float(setup.group(4))
    row = {
        "mesh": mesh, "cells": int(mesh_info.group(1)),
        "internalFaces": int(mesh_info.group(2)),
        "nLevels": int(schedule.group(2)),
        "nonEmptyLevels": int(schedule.group(3)),
        "rowsLevelMin": float(schedule.group(4)),
        "rowsLevelMean": float(schedule.group(5)),
        "rowsLevelMedian": float(schedule.group(6)),
        "rowsLevelP10": float(schedule.group(7)),
        "rowsLevelP90": float(schedule.group(8)),
        "rowsLevelP95": float(schedule.group(9)),
        "rowsLevelMax": float(schedule.group(10)),
        "levelsLt32Count": int(schedule.group(11)), "levelsLt32Pct": float(schedule.group(12)),
        "levelsLt128Count": int(schedule.group(13)), "levelsLt128Pct": float(schedule.group(14)),
        "levelsLt256Count": int(schedule.group(15)), "levelsLt256Pct": float(schedule.group(16)),
        "levelsLt1024Count": int(schedule.group(17)), "levelsLt1024Pct": float(schedule.group(18)),
        "permutationHash": mesh_info.group(4), "sweepsPerSample": sweeps,
        "samplesPerMode": 7, "randomizedOrderSeed": 0xC0DA1234,
        "direct": direct, "graph": graph,
        "graphDirectEventSpeedup": direct["eventMsPerSweep"] / graph["eventMsPerSweep"],
        "graphDirectLaunchWallSpeedup": direct["launchWallMsPerSweep"] / graph["launchWallMsPerSweep"],
        "cpuIh1MsPerSweep": median(cpu_per_sweep), "cpuCvPct": cv(cpu_per_sweep),
        "graphBuildInstantiateMs": graph_build,
        "deviceAllocationMs": allocation, "staticH2DMs": static_h2d,
        "maxAbsDiff1Direct": correct[("direct", 1)],
        "maxAbsDiff64Direct": correct[("direct", 64)],
        "maxAbsDiff1Graph": correct[("graph", 1)],
        "maxAbsDiff64Graph": correct[("graph", 64)],
        "graphColdTotalMs": allocation + static_h2d + graph_build + graph["steadyTotalMsPerCall"],
    }
    rows.append(row)

csv_rows = []
for r in rows:
    out = {k: v for k, v in r.items() if k not in ("direct", "graph")}
    for variant in ("direct", "graph"):
        for key, value in r[variant].items():
            out[f"{variant}_{key}"] = value
    csv_rows.append(out)
fields = list(csv_rows[0])
summary_csv = HERE / "cuda_ih1_graph_summary.csv"
with summary_csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(csv_rows)
(HERE / "cuda_ih1_graph_summary.json").write_text(json.dumps(rows, indent=2) + "\n")

print("mesh,cpu_ms/sweep,direct_ms/sweep,graph_ms/sweep,graph/direct,CV_direct/graph,nLevels,meanRows,medianRows,lt256%,lt1024%,graphBuildMs")
for r in rows:
    d, g = r["direct"], r["graph"]
    print(
        f"{r['mesh']},{r['cpuIh1MsPerSweep']:.6f},{d['eventMsPerSweep']:.6f},"
        f"{g['eventMsPerSweep']:.6f},{r['graphDirectEventSpeedup']:.4f},"
        f"{d['eventCvPct']:.2f}/{g['eventCvPct']:.2f},"
        f"{r['nLevels']},{r['rowsLevelMean']:.2f},{r['rowsLevelMedian']:.1f},"
        f"{r['levelsLt256Pct']:.2f},{r['levelsLt1024Pct']:.2f},"
        f"{r['graphBuildInstantiateMs']:.3f}"
    )
