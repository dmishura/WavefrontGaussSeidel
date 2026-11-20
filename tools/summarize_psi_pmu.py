#!/usr/bin/env python3
"""Join VTune uarch exports for the GS/Original-IH1 psi locality study.

The input tree contains one directory per mesh/variant, with VTune's
``hotspots.csv``, ``hw-events.csv`` and ``console.log`` exports.  Hardware
event counts are kept verbatim in a long-form output; missing event columns
are reported as NA rather than interpreted as zero.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


EVENTS = {
    "retired_instructions": "INST_RETIRED.ANY",
    "unhalted_cycles": "CPU_CLK_UNHALTED.THREAD",
    "l1d_load_miss": "MEM_LOAD_RETIRED.L1_MISS",
    "l2_load_hit": "MEM_LOAD_RETIRED.L2_HIT",
    "l3_load_hit": "MEM_LOAD_RETIRED.L3_HIT",
    "l3_load_miss": "MEM_LOAD_RETIRED.L3_MISS",
    "dtlb_load_walk_active": "DTLB_LOAD_MISSES.WALK_ACTIVE",
    "dtlb_load_walk_completed_4k": "DTLB_LOAD_MISSES.WALK_COMPLETED_4K",
    "stlb_miss_loads": "MEM_INST_RETIRED.STLB_MISS_LOADS",
    "scoreboard_stalls": "BE_STALLS.SCOREBOARD",
    "demand_data_read_outstanding_cycles": "OFFCORE_REQUESTS_OUTSTANDING.CYCLES_WITH_DATA_RD",
}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def number(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(value.replace(",", ""))
    except ValueError:
        return None


def first_number(row: dict[str, str], *needles: str) -> float | None:
    for key, value in row.items():
        folded = key.casefold()
        if all(needle.casefold() in folded for needle in needles):
            result = number(value)
            if result is not None:
                return result
    return None


def target_function(mesh: str, variant: str) -> str:
    return (
        "smootherTest::gamg::gaussSeidelSmooth"
        if variant == "gs"
        else "smootherTest::serialGatherSmooth"
    )


def find_target(rows: list[dict[str, str]], target: str) -> dict[str, str] | None:
    for row in rows:
        if target in row.get("Function", ""):
            return row
    return None


def parse_roi(console: str) -> dict[str, object]:
    match = re.search(
        r"VTune smoother ROI variant=(\S+) mesh=(\S+) level=(\d+) "
        r"cells=(\d+) faces=(\d+) nnz=(\d+) "
        r"originalIh1PermutationHash=(\d+) warmupSweeps=(\d+) "
        r"sweeps=(\d+) elapsed=([0-9.eE+-]+)",
        console,
    )
    if not match:
        return {}
    names = (
        "variant", "mesh", "level", "cells", "faces", "nnz",
        "permutation_hash", "warmup_sweeps", "sweeps", "roi_elapsed_s",
    )
    result: dict[str, object] = dict(zip(names, match.groups()))
    for key in ("level", "cells", "faces", "nnz", "permutation_hash", "warmup_sweeps", "sweeps"):
        result[key] = int(str(result[key]))
    result["roi_elapsed_s"] = float(str(result["roi_elapsed_s"]))
    correctness_match = re.search(r"VTune smoother correctness (.*)", console)
    result["correctness"] = correctness_match.group(1).strip() if correctness_match else "NA"
    return result


def as_csv_value(value: object) -> object:
    if value is None:
        return "NA"
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="directory containing mesh/variant profiles")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timing-context", type=Path)
    args = parser.parse_args()

    timing: dict[tuple[str, str], dict[str, str]] = {}
    if args.timing_context:
        with args.timing_context.open(newline="", encoding="utf-8") as stream:
            for record in csv.DictReader(stream):
                mesh_key = record.get("mesh", "").removesuffix("_L0")
                variant_key = "gs" if record.get("variant") == "GS-natural-psi" else (
                    "original_ih1" if record.get("variant") == "Original-IH1-natural-psi" else ""
                )
                if variant_key:
                    timing[(mesh_key, variant_key)] = record

    profile_dirs = sorted({p.parent for p in args.root.rglob("hw-events.csv")})
    summaries: list[dict[str, object]] = []
    raw_events: list[dict[str, object]] = []

    for directory in profile_dirs:
        events_path = directory / "hw-events.csv"
        hotspots_path = directory / "hotspots.csv"
        console_path = directory / "console.log"
        if not (hotspots_path.exists() and console_path.exists()):
            continue
        mesh, variant = directory.parent.name, directory.name
        target = target_function(mesh, variant)
        hot = find_target(read_tsv(hotspots_path), target)
        ev_rows = read_tsv(events_path)
        ev = find_target(ev_rows, target)
        summary_rows = read_tsv(directory / "summary.csv") if (directory / "summary.csv").exists() else []
        summary_metrics = {r.get("Metric Name", ""): number(r.get("Metric Value")) for r in summary_rows}
        roi = parse_roi(console_path.read_text(encoding="utf-8", errors="replace"))
        if hot is None or ev is None or not roi:
            summaries.append({"mesh": mesh, "variant": variant, "profile_status": "TARGET_ROW_OR_ROI_MISSING"})
            continue

        cells = int(roi["cells"])
        sweeps = int(roi["sweeps"])
        roi_ms_sweep = float(roi["roi_elapsed_s"]) * 1000.0 / sweeps
        cycles = first_number(hot, "Clockticks:Performance-core (P-core)")
        instructions = first_number(hot, "Instructions Retired:Performance-core (P-core)")
        cpi = first_number(hot, "CPI Rate:Performance-core (P-core)")
        event_values: dict[str, float | None] = {}
        for short_name, event_name in EVENTS.items():
            column = f"Hardware Event Count:{event_name}"
            event_values[short_name] = number(ev.get(column)) if column in ev else None
        row: dict[str, object] = {
            "mesh": mesh,
            "variant": variant,
            "profile_status": "PASS" if "PASS" in str(roi.get("correctness", "")) else "CHECK",
            "cells": cells,
            "faces": roi["faces"],
            "sweeps": sweeps,
            "permutation_hash": roi["permutation_hash"],
            "roi_elapsed_s": roi["roi_elapsed_s"],
            "roi_ms_per_sweep": roi_ms_sweep,
            "function_cpu_time_s": first_number(hot, "CPU Time"),
            "average_cpu_frequency_mhz": first_number(hot, "Average CPU Frequency"),
            "mux_reliability": summary_metrics.get("MUX Reliability"),
            "p_core_cycles_est": cycles,
            "p_core_instructions_est": instructions,
            "p_core_cpi_est": cpi,
            "p_core_ipc_est": (instructions / cycles) if cycles else None,
            "cycles_per_cell_sweep_est": (cycles / (cells * sweeps)) if cycles is not None and cells and sweeps else None,
            "instructions_per_cell_sweep_est": (instructions / (cells * sweeps)) if instructions is not None and cells and sweeps else None,
            "frontend_bound_pct": first_number(hot, "Performance-core (P-core):Front-End Bound"),
            "backend_bound_pct": first_number(hot, "Performance-core (P-core):Back-End Bound"),
            "retiring_pct": first_number(hot, "Performance-core (P-core):Retiring"),
            "bad_speculation_pct": first_number(hot, "Performance-core (P-core):Bad Speculation"),
            "memory_bound_pct": first_number(hot, "Performance-core (P-core):Back-End Bound:Memory Bound"),
            "l1_bound_pct": first_number(hot, "Performance-core (P-core):Back-End Bound:Memory Bound:L1 Bound"),
            "l2_bound_pct": first_number(hot, "Performance-core (P-core):Back-End Bound:Memory Bound:L2 Bound"),
            "l3_bound_pct": first_number(hot, "Performance-core (P-core):Back-End Bound:Memory Bound:L3 Bound"),
            "dram_bound_pct": first_number(hot, "Performance-core (P-core):Back-End Bound:Memory Bound:DRAM Bound"),
            "source_file": hot.get("Source File", "NA"),
            "function": hot.get("Function (Full)", hot.get("Function", "NA")),
            "correctness_log": roi.get("correctness", "NA"),
        }
        benchmark = timing.get((mesh, variant), {})
        row["benchmark_median_ms"] = number(benchmark.get("median_ms"))
        row["benchmark_cv_percent"] = number(benchmark.get("cv_percent"))
        row["benchmark_source"] = benchmark.get("source", "NA")
        row.update(event_values)
        cell_visits = cells * sweeps
        for metric in ("l1d_load_miss", "l3_load_miss", "dtlb_load_walk_completed_4k", "stlb_miss_loads"):
            value = event_values[metric]
            row[f"{metric}_per_1000_cell_visits"] = (
                value * 1000.0 / cell_visits if value is not None and cell_visits else None
            )
        summaries.append(row)

        for column, value in ev.items():
            if column.startswith("Hardware Event Count:"):
                raw_events.append({
                    "mesh": mesh,
                    "variant": variant,
                    "function": ev.get("Function", "NA"),
                    "event": column.removeprefix("Hardware Event Count:"),
                    "count_estimate": value,
                })

    args.output.mkdir(parents=True, exist_ok=True)
    if summaries:
        columns = sorted({key for row in summaries for key in row})
        with (args.output / "pmu_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in summaries:
                writer.writerow({k: as_csv_value(v) for k, v in row.items()})
    with (args.output / "pmu_raw_events.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["mesh", "variant", "function", "event", "count_estimate"])
        writer.writeheader()
        writer.writerows(raw_events)
    print(f"profiles={len(profile_dirs)} summary_rows={len(summaries)} raw_event_rows={len(raw_events)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
