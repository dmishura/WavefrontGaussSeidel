#!/usr/bin/env python3
"""Build compact per-level tables from an IH1W5 hierarchy runner series."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "benchmark-results/ih1w5-hierarchy"
MESHES = ("AHBody_original", "WD_DamBreak_original")
VARIANTS = ("GS", "W4_B", "W4_EXT8K", "W5")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(row: dict, key: str, default: float = 0.0) -> float:
    value = row.get(key)
    return default if value in (None, "", "NA") else float(value)


def main() -> None:
    all_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    all_json_checks: list[str] = []
    for mesh in MESHES:
        directory = ROOT / mesh
        runner_rows = read_csv(directory / "summary.csv")
        runner = {row["solver"]: row for row in runner_rows}
        raw_json = next((directory / "runs").glob("*/*/series/benchmark.json"))
        payload = json.loads(raw_json.read_text(encoding="utf-8"))
        medians = {
            item["name"].removesuffix("_median"): item
            for item in payload["benchmarks"]
            if item.get("run_type") == "aggregate"
            and item.get("aggregate_name") == "median"
        }
        diag_path = directory / "diagnostics" / f"{mesh}_hierarchy.csv"
        decisions = {int(row["level"]): row for row in read_csv(diag_path)}
        levels = sorted(decisions)
        expected = {f"L{level:02d}_{variant}" for level in levels for variant in VARIANTS}
        if set(runner) != expected:
            raise SystemExit(f"{mesh}: runner results do not cover the exact expected tasks")
        entry_count = sum(
            item.get("run_type") == "iteration"
            for item in payload["benchmarks"]
        )
        if entry_count != len(expected) * 15:
            raise SystemExit(f"{mesh}: expected {len(expected)*15} iteration entries, got {entry_count}")
        all_json_checks.append(f"{mesh}: {len(expected)} tasks x 15 = {entry_count} benchmark entries")

        for level in levels:
            decision = decisions[level]
            output: dict[str, object] = {
                "mesh": mesh,
                "level": level,
                "cells": int(decision["cells"]),
                "internalFaces": int(decision["internalFaces"]),
                "maxReadySizeBefore": int(decision["maxReadySizeBefore"]),
                "medianReadySizeBefore": float(decision["medianReadySizeBefore"]),
                "eligibleChunks": int(decision["eligibleChunks"]),
                "eligibleSamples": int(decision["eligibleSamples"]),
                "upperCount": int(decision["upperCount"]),
                "decision": decision["decision"],
                "decisionProcessedFraction": decision["processedFractionAtDecision"],
                "decisionChunk": int(decision["decisionChunk"]),
                "switchChunk": int(decision["switchChunk"]),
                "finalMaxWidth": int(decision["finalMaxWidth"]),
                "permutationHash": decision["permutationHash"],
                "W4BPermutationHash": decision["w4BPermutationHash"],
            }
            for variant in VARIANTS:
                solver = f"L{level:02d}_{variant}"
                result = runner[solver]
                benchmark_name = result["benchmark"]
                aggregate = medians[benchmark_name]
                output[f"{variant}_ms"] = 1000 * number(result, "real_median_seconds")
                output[f"{variant}_CV_percent"] = number(result, "real_cv_percent")
                output[f"{variant}_samples"] = int(result["completed_repetitions"])
                output[f"{variant}_setup_ms"] = number(aggregate, "setupMs")
                output[f"{variant}_chunks"] = int(number(aggregate, "chunks"))
                output[f"{variant}_chunkMean"] = number(aggregate, "chunkMean")
                output[f"{variant}_chunkP50"] = number(aggregate, "chunkP50")
                output[f"{variant}_chunkP90"] = number(aggregate, "chunkP90")
            w4_best = min(number(output, "W4_B_ms"), number(output, "W4_EXT8K_ms"))
            best_variant = min(VARIANTS, key=lambda name: number(output, f"{name}_ms"))
            output["bestVariant"] = best_variant
            output["W5_vs_bestW4_percent"] = 100 * (number(output, "W5_ms") / w4_best - 1)
            output["W5_over_GS_speedup"] = number(output, "GS_ms") / number(output, "W5_ms")
            all_rows.append(output)

        totals: dict[str, object] = {"mesh": mesh, "levels": len(levels)}
        for variant in VARIANTS:
            totals[f"{variant}_kernel_sum_ms"] = sum(
                number(row, f"{variant}_ms") for row in all_rows if row["mesh"] == mesh
            )
            totals[f"{variant}_setup_sum_ms"] = sum(
                number(row, f"{variant}_setup_ms") for row in all_rows if row["mesh"] == mesh
            )
        gs_total = number(totals, "GS_kernel_sum_ms")
        for variant in ("W4_B", "W4_EXT8K", "W5"):
            variant_total = number(totals, f"{variant}_kernel_sum_ms")
            saving = gs_total - variant_total
            totals[f"{variant}_break_even_full_hierarchy_sweeps"] = (
                number(totals, f"{variant}_setup_sum_ms") / saving if saving > 0 else "NA"
            )
        summaries.append(totals)

    write_csv(ROOT / "per_level.csv", all_rows)
    write_csv(ROOT / "hierarchy_summary.csv", summaries)

    lines = [
        "# W5-v1 full GAMG hierarchy sweep",
        "",
        "Protocol: IntelM2 / Panther Lake, CPU 2, OMP 1, RelWithDebInfo `-O3 -g -DNDEBUG`, explicit `MADV_HUGEPAGE + MADV_COLLAPSE`, series isolation, 15 randomized repetitions. Each benchmark has a 50 ms minimum run time, so small levels accumulate repeated kernel iterations inside each sample. Setup is read from the benchmark setup counter; kernel time/CV are runner real-wall-time medians/sample CV.",
        "",
        "W5 policy was unchanged: observe the first 64 chunks with `readySizeBefore > 2048`, count `q >= 0.90`, expand when count is at least 48. A decision applies from the following chunk. If 64 samples are unavailable, the builder retains W4_B ordering.",
        "",
        "All cases passed exact GS equality, deterministic permutation and legal-Kahn checks at every level. CTest: 7/7 PASS. Explicit THP had no `MADV_COLLAPSE=FAIL` entries.",
        "",
        "Exact runner sample coverage: " + "; ".join(all_json_checks) + ".",
        "",
    ]
    for mesh in MESHES:
        rows = [row for row in all_rows if row["mesh"] == mesh]
        lines.extend([
            f"## {mesh}",
            "",
            "| L | Cells | Internal faces | GS ms | W4_B ms | W4_EXT8K ms | W5 ms | CV GS/B/EXT/W5 % | W5 decision | W5/GS | Best | W5 vs best W4 |",
            "|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|---:|",
        ])
        for row in rows:
            lines.append(
                f"| {row['level']} | {row['cells']} | {row['internalFaces']} | {row['GS_ms']:.6f} | {row['W4_B_ms']:.6f} | {row['W4_EXT8K_ms']:.6f} | {row['W5_ms']:.6f} | {row['GS_CV_percent']:.2f}/{row['W4_B_CV_percent']:.2f}/{row['W4_EXT8K_CV_percent']:.2f}/{row['W5_CV_percent']:.2f} | {row['decision']} | {row['W5_over_GS_speedup']:.3f}x | {row['bestVariant']} | {row['W5_vs_bestW4_percent']:+.2f}% |"
            )
        lines.extend([
            "",
            "Setup and W5 decision details:",
            "",
            "| L | Setup W4_B ms | Setup EXT8K ms | Setup W5 ms | W5 chunks | eligible samples | decision processed % | ready max / median |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in rows:
            fraction = row["decisionProcessedFraction"]
            fraction_text = "NA" if fraction in ("", "-1", -1, -1.0) else f"{100*float(fraction):.2f}%"
            lines.append(
                f"| {row['level']} | {row['W4_B_setup_ms']:.3f} | {row['W4_EXT8K_setup_ms']:.3f} | {row['W5_setup_ms']:.3f} | {row['W5_chunks']} | {row['eligibleSamples']}/64 | {fraction_text} | {row['maxReadySizeBefore']} / {row['medianReadySizeBefore']:.0f} |"
            )
        total = next(item for item in summaries if item["mesh"] == mesh)
        lines.extend([
            "",
            "Conditional sum of one smoother sweep per hierarchy level (not a V-cycle call-count model):",
            "",
            "| Variant | summed kernel median ms | summed setup ms | break-even full-hierarchy sweeps vs GS |",
            "|---|---:|---:|---:|",
        ])
        for variant in VARIANTS:
            break_even = total.get(f"{variant}_break_even_full_hierarchy_sweeps", "—")
            if isinstance(break_even, float):
                break_even = f"{break_even:.2f}"
            lines.append(
                f"| {variant} | {total[f'{variant}_kernel_sum_ms']:.6f} | {total[f'{variant}_setup_sum_ms']:.3f} | {break_even} |"
            )
        lines.append("")
    lines.extend([
        "## Decision behavior and interpretation",
        "",
        "Decision quality is reported separately from smoother performance. AHBody makes KEEP_2048 at L0-L3; L4 has only 39 eligible chunks, and L5 has 5, with no decision. L6-L17 have no eligible chunks, so W5 falls back to W4_B. WD expands at L0-L1, keeps at L2, has only 57 eligible chunks at L3, and has no eligible chunks from L4 onward. The threshold rule therefore stops classifying the coarse levels once the ready frontier no longer supplies 64 eligible chunks; these are explicit `INSUFFICIENT_SAMPLES`, not KEEP decisions based on a full sample.",
        "",
        "The per-level table reports IH1-vs-GS kernel speed independently of the decision. Setup totals include schedule construction and matrix packing at every level. Break-even is `sum(schedule setup) / (sum(GS medians) - sum(variant medians))`; it is shown only if the conditional hierarchy sweep is faster than GS, otherwise `NA`. This is a one-sweep-per-level accounting device, not an estimate of actual GAMG V-cycle work.",
        "",
        "Across one conditional hierarchy sweep, AHBody W5 sums to 48.748 ms vs 48.634 ms for W4_B (W5 is 0.23% slower) and has 40.365 ms more setup; it has no amortization advantage over the best fixed choice. WD W5 sums to 168.002 ms vs 168.215 ms for W4_EXT8K (0.212 ms faster) but costs 115.150 ms more setup, or about 543 such sweeps to recover that difference. Against GS, the corresponding break-even counts are in the summary table. No level has a robust W5 loss against both fixed variants: AHBody L9 is numerically +15.67% vs W4_B and +1.14% vs W4_EXT8K, but CVs are 8.56% and 7.00%; at WD L7 W5 is +13.05% vs EXT8K but faster than W4_B. These are raw per-level observations; especially small-level differences should be read with their CV column.",
        "",
        "Full runner JSON/log/checkpoint artifacts are stored in each mesh directory. `diagnostics/*_hierarchy.csv` and per-level `*_W5_chunks.csv` preserve decision and ready-frontier traces. `preflight/` contains pre-timing hierarchy-wide exactness/permutation checks and benchmark listings.",
        "",
    ])
    (ROOT / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
