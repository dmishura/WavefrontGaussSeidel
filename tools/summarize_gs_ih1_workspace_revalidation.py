#!/usr/bin/env python3
"""Summarize matrix-workspace GS vs natural-psi IH1 revalidation samples."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    index = max(0, min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1))
    return ordered[index]


def load_samples(directory: Path) -> list[dict[str, object]]:
    result = []
    for path in sorted(directory.glob("*.csv")):
        if path.name in {"summary.csv", "page_faults.csv", "historical_comparison.csv"}:
            continue
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                for field in (
                    "rep", "orderInRep", "msPerSweep",
                    "minorFaults", "majorFaults", "setupMs", "cells", "faces",
                    "chunks", "meanChunk", "p50Chunk", "p90Chunk",
                ):
                    row[field] = float(row[field])
                for field in ("elapsedMs128", "elapsedMsTotal", "callsPerSample",
                              "sweepsPerCall", "totalSweeps"):
                    if row.get(field, ""):
                        row[field] = float(row[field])
                row.setdefault("callsPerSample", 128.0)
                row.setdefault("sweepsPerCall", 1.0)
                row.setdefault("totalSweeps", 128.0)
                row["permutationHash"] = int(row["permutationHash"])
                result.append(row)
    return result


def summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["mesh"]), str(row["variant"]))].append(row)
    output = []
    for (mesh, variant), group in sorted(groups.items()):
        times = [float(row["msPerSweep"]) for row in group]
        mean = statistics.mean(times)
        std = statistics.stdev(times) if len(times) > 1 else 0.0
        representative = group[0]
        output.append({
            "mesh": mesh,
            "variant": variant,
            "samples": len(group),
            "calls_per_sample": int(float(representative["callsPerSample"])),
            "sweeps_per_call": int(float(representative["sweepsPerCall"])),
            "total_sweeps": int(float(representative["totalSweeps"])),
            "median_ms_sweep": statistics.median(times),
            "mean_ms_sweep": mean,
            "cv_percent": 100.0 * std / mean if mean else math.nan,
            "p10_ms_sweep": percentile(times, 0.10),
            "p90_ms_sweep": percentile(times, 0.90),
            "ns_per_cell": statistics.median(times) * 1e6 / float(representative["cells"]),
            "setup_ms": float(representative["setupMs"]),
            "cells": int(representative["cells"]),
            "faces": int(representative["faces"]),
            "permutation_hash": str(representative["permutationHash"]),
            "chunks": int(representative["chunks"]),
            "mean_chunk": float(representative["meanChunk"]),
            "p50_chunk": float(representative["p50Chunk"]),
            "p90_chunk": float(representative["p90Chunk"]),
        })
    return output


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_bar_svg(path: Path, title: str, groups: list[tuple[str, list[tuple[str, float]]]], unit: str = "ms") -> None:
    width = 1200
    max_items = max((len(items) for _, items in groups), default=1)
    height = max(210, 70 + len(groups) * (30 + 20 * max_items))
    left, right = 225, 100
    max_value = max((value for _, items in groups for _, value in items), default=1.0)
    plot_width = width - left - right
    colors = ["#6875d9", "#22a884", "#e89b35", "#ce5a6b", "#6d91b5", "#8c6bb1"]
    pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    pieces.append('<rect width="100%" height="100%" fill="#ffffff"/>')
    pieces.append(f'<text x="{left}" y="32" font-family="sans-serif" font-size="22" font-weight="bold">{title}</text>')
    for gi, (label, items) in enumerate(groups):
        y0 = 58 + gi * (30 + 20 * max_items)
        pieces.append(f'<text x="12" y="{y0 + 22}" font-family="sans-serif" font-size="16">{label}</text>')
        for j, (name, value) in enumerate(items):
            y = y0 + j * 20
            bar_width = max(0.0, plot_width * value / max_value)
            pieces.append(f'<text x="{left - 8}" y="{y + 14}" text-anchor="end" font-family="sans-serif" font-size="13">{name}</text>')
            pieces.append(f'<rect x="{left}" y="{y}" width="{bar_width:.2f}" height="16" fill="{colors[j % len(colors)]}"/>')
            pieces.append(f'<text x="{left + bar_width + 6:.2f}" y="{y + 13}" font-family="sans-serif" font-size="12">{value:.3f} {unit}</text>')
    pieces.append('</svg>')
    path.write_text("\n".join(pieces) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--historical-gs", type=Path, required=True)
    parser.add_argument("--adjacency-locality", type=Path, required=True)
    parser.add_argument("--psi-locality", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    samples = load_samples(args.raw_dir)
    stats = summary(samples)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "summary.csv", stats)

    faults = []
    for (mesh, variant), group in sorted(
        ((key, [r for r in samples if (str(r["mesh"]), str(r["variant"])) == key])
         for key in {(str(r["mesh"]), str(r["variant"])) for r in samples})
    ):
        minor = [int(float(r["minorFaults"])) for r in group]
        major = [int(float(r["majorFaults"])) for r in group]
        faults.append({
            "mesh": mesh, "variant": variant, "samples": len(group),
            "minor_faults_median": statistics.median(minor),
            "minor_faults_p90": percentile([float(x) for x in minor], 0.90),
            "minor_faults_max": max(minor),
            "samples_with_minor_faults": sum(x > 0 for x in minor),
            "major_faults_median": statistics.median(major),
            "major_faults_max": max(major),
        })
    write_csv(args.output_dir / "page_faults.csv", faults)

    with args.historical.open(newline="", encoding="utf-8") as stream:
        historical = list(csv.DictReader(stream))
    old: dict[tuple[str, str], float] = {}
    old_gs: dict[str, float] = {}
    expected_hashes: dict[tuple[str, str], str] = {}
    for row in historical:
        variant = row["variant"]
        if variant == "GS-natural-psi":
            old_gs[row["mesh"].removesuffix("_L0")] = float(row["median_ms"])
            continue
        name = {
            "Original-IH1-natural-psi": "Original_IH1",
            "W1024-natural-psi": "IH1W1024",
            "IH1W1024-natural-psi": "IH1W1024",
            "W4_B-natural-psi": "IH1W4_B",
            "IH1W4-B-natural-psi": "IH1W4_B",
            "W5-natural-psi": "IH1W5_oneshot",
            "IH1W5-oneshot-natural-psi": "IH1W5_oneshot",
        }.get(variant)
        if name:
            old[(row["mesh"].removesuffix("_L0"), name)] = float(row["median_ms"])
            if row.get("permutation_hash") not in (None, "", "NA"):
                expected_hashes[(row["mesh"].removesuffix("_L0"), name)] = str(int(row["permutation_hash"]))
    # Per-case benchmark metadata is the authoritative permutation provenance.
    # The older cross-series timing context contains one known copied hash for
    # Cavity3d_original/Original_IH1, so prefer matching per-case metadata when
    # it exists without editing that historical source file.
    metadata_variant_names = {
        "Original_IH1": "Original_IH1",
        "IH1W1024": "IH1W1024",
        "IH1W4_B": "IH1W4_B",
        "IH1W5_oneshot": "IH1W5_oneshot",
    }
    metadata_root = next(
        (parent for parent in args.raw_dir.parents if parent.name == "analysis-results"),
        args.raw_dir.parent,
    )
    for metadata_path in metadata_root.rglob("metadata.csv"):
        case_name = metadata_path.parent.name.removesuffix("_L0")
        try:
            with metadata_path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    variant = row.get("variant", "")
                    value = row.get("permutation_hash", "")
                    if variant in metadata_variant_names and value:
                        expected_hashes[(case_name, variant)] = str(int(value))
        except (OSError, ValueError):
            continue
    with args.historical_gs.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            old_gs[row["mesh"]] = float(row["gs_legacy_ms"])

    by_key = {(str(row["mesh"]), str(row["variant"])): row for row in stats}
    comparisons = []
    meshes = sorted({str(row["mesh"]) for row in stats})
    natural_variants = [
        "Original_IH1_natural_psi", "IH1W1024_natural_psi",
        "IH1W4_B_natural_psi", "IH1W5_oneshot_natural_psi",
    ]
    for mesh in meshes:
        gs = by_key.get((mesh, "GS_matrix_workspace"))
        legacy = by_key.get((mesh, "GS_local_allocation_diagnostic"))
        for variant in natural_variants:
            ih = by_key.get((mesh, variant))
            if not gs or not ih:
                continue
            comparison_name = variant.replace("_natural_psi", "")
            legacy_ms = float(legacy["median_ms_sweep"]) if legacy else math.nan
            workspace_ms = float(gs["median_ms_sweep"])
            ih_ms = float(ih["median_ms_sweep"])
            prior = old.get((mesh.removesuffix("_L0"), comparison_name), math.nan)
            comparisons.append({
                "mesh": mesh, "variant": comparison_name,
                "gs_legacy_local_ms": legacy_ms,
                "gs_matrix_workspace_ms": workspace_ms,
                "gs_workspace_improvement_percent":
                    100.0 * (legacy_ms / workspace_ms - 1.0) if math.isfinite(legacy_ms) else math.nan,
                "ih1_ms": ih_ms,
                "ih1_speedup_vs_workspace_gs": workspace_ms / ih_ms,
                "ih1_delta_percent_vs_workspace_gs": 100.0 * (ih_ms / workspace_ms - 1.0),
                "historical_ih1_ms": prior,
                "historical_gs_legacy_ms": old_gs.get(mesh.removesuffix("_L0"), math.nan),
                "fresh_vs_historical_percent":
                    100.0 * (ih_ms / prior - 1.0) if math.isfinite(prior) else math.nan,
            })
    write_csv(args.output_dir / "historical_comparison.csv", comparisons)

    display_names = {
        "MotorBike": "motorBike / MTB_example",
        "AHBody_original": "AHBody original",
        "AHBody_renumbered": "AHBody renumbered",
        "MTBHPC_small_original": "MTBHPC_small original",
        "MTBHPC_small_renumbered": "MTBHPC_small renumbered",
        "WD_DamBreak_original": "WD_DamBreak original",
        "WD_DamBreak_renumbered": "WD_DamBreak renumbered",
        "Cavity3d_original": "Cavity3d original",
        "Cavity3d_renumbered": "Cavity3d renumbered",
        "ConicalDiffuser_original": "ConicalDiffuser original",
        "ConicalDiffuser_renumbered": "ConicalDiffuser renumbered",
    }
    with args.adjacency_locality.open(newline="", encoding="utf-8") as stream:
        adjacency_rows = list(csv.DictReader(stream))
    adjacency = {
        row["mesh"]: row for row in adjacency_rows if row["numbering"] == "Original"
    }
    with args.psi_locality.open(newline="", encoding="utf-8") as stream:
        psi_rows = list(csv.DictReader(stream))
    psi = {}
    for row in psi_rows:
        if int(row["rowsWindow"]) != 1024:
            continue
        psi[(row["mesh"], row["variant"])] = row
    locality_context = []
    for mesh in meshes:
        label = display_names.get(mesh, mesh)
        adj = adjacency.get(label)
        gs_psi = psi.get((label, "GS"))
        ih_psi = psi.get((label, "IH1"))
        ih = by_key.get((mesh, "Original_IH1_natural_psi"))
        gs = by_key.get((mesh, "GS_matrix_workspace"))
        locality_context.append({
            "mesh": mesh,
            "natural_mean_edge_delta_over_N": adj.get("normalized_mean_edge_delta", "") if adj else "",
            "natural_same64B": adj.get("same64b", "") if adj else "",
            "natural_same4KiB": adj.get("same4kib", "") if adj else "",
            "natural_same2MiB": adj.get("same2mib", "") if adj else "",
            "natural_stream_roughness": adj.get("stream_roughness", "") if adj else "",
            "GS_psi_reuse_distance_P90": gs_psi.get("cacheReuseP90", "") if gs_psi else "",
            "IH1_psi_reuse_distance_P90": ih_psi.get("cacheReuseP90", "") if ih_psi else "",
            "GS_psi_1024row_window_lines_P90": gs_psi.get("windowCacheLinesP90", "") if gs_psi else "",
            "IH1_psi_1024row_window_lines_P90": ih_psi.get("windowCacheLinesP90", "") if ih_psi else "",
            "fresh_Original_IH1_speedup_vs_workspace_GS":
                float(gs["median_ms_sweep"]) / float(ih["median_ms_sweep"])
                if gs and ih else "",
            "locality_source": "existing analyses; no locality recomputation",
        })
    write_csv(args.output_dir / "locality_context.csv", locality_context)

    calls_per_sample = int(float(samples[0]["callsPerSample"])) if samples else 128
    sweeps_per_call = int(float(samples[0]["sweepsPerCall"])) if samples else 1
    total_sweeps = int(float(samples[0]["totalSweeps"])) if samples else 128
    text = [
        "# GS vs IH1: Revalidated Natural-Psi Performance with OpenFOAM-Equivalent Workspace",
        "",
        "## Method",
        "",
        f"IntelM2 CPU 2, one thread, RelWithDebInfo (-O3 -g -DNDEBUG), explicit THP. Each timed sample resets psi, runs four untimed warmup sweeps in calls of {sweeps_per_call}, resets psi again, then measures {calls_per_sample} consecutive smoother calls with nSweeps={sweeps_per_call} ({total_sweeps} total sweeps) and continuous psi evolution. Variants are shuffled independently per repetition; 15 repetitions are required. Mesh/matrix construction, schedule construction, workspace allocation, correctness checks, warmup and resets are outside timing. Page faults are sampled immediately around each timed block with getrusage.",
        "",
        "GS_matrix_workspace is the primary baseline. GS_local_allocation_diagnostic is retained only to quantify the old per-invocation bPrime lifecycle; it shares the exact GS sweep body with the workspace implementation. The matrix-owned workspace remains allocated while the local diagnostic runs, so that arm also has one extra live nCells-sized field relative to a local-only historical process. IH1 variants retain natural psi/source indices.",
        "",
        "## Corrected baseline and natural-psi variants",
        "",
        "| Mesh | Variant | Median ms/sweep | CV % | ns/cell | Speedup vs GS | Setup ms | chunks | mean / P50 / P90 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in stats:
        if row["variant"] == "GS_local_allocation_diagnostic":
            continue
        gs = by_key.get((str(row["mesh"]), "GS_matrix_workspace"))
        speedup = float(gs["median_ms_sweep"]) / float(row["median_ms_sweep"]) if gs else math.nan
        chunks = "—" if int(row["chunks"]) == 1 else str(int(row["chunks"]))
        sizes = "—" if int(row["chunks"]) == 1 else f'{float(row["mean_chunk"]):.1f} / {float(row["p50_chunk"]):.0f} / {float(row["p90_chunk"]):.0f}'
        text.append(
            f'| {row["mesh"]} | {row["variant"]} | {float(row["median_ms_sweep"]):.4f} | '
            f'{float(row["cv_percent"]):.3f} | {float(row["ns_per_cell"]):.3f} | '
            f'{speedup:.3f}x | {float(row["setup_ms"]):.3f} | {chunks} | {sizes} |'
        )
    text += [
        "",
        "## Workspace lifecycle vs local allocation",
        "",
        "| Mesh | Historical GS legacy ms | Same-series GS local ms | GS matrix-workspace ms | Local → workspace time reduction | Local minor faults/sample | Workspace minor faults/sample |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    fault_map = {(str(row["mesh"]), str(row["variant"])): row for row in faults}
    for mesh in meshes:
        local = by_key.get((mesh, "GS_local_allocation_diagnostic"))
        ws = by_key.get((mesh, "GS_matrix_workspace"))
        if not local or not ws:
            continue
        historical_gs = old_gs.get(mesh.removesuffix("_L0"), math.nan)
        lf = fault_map[(mesh, "GS_local_allocation_diagnostic")]
        wf = fault_map[(mesh, "GS_matrix_workspace")]
        improvement = 100 * (float(local["median_ms_sweep"]) - float(ws["median_ms_sweep"])) / float(local["median_ms_sweep"])
        text.append(
            f'| {mesh} | {historical_gs:.4f} | {float(local["median_ms_sweep"]):.4f} | {float(ws["median_ms_sweep"]):.4f} | '
            f'{improvement:.2f}% | {lf["minor_faults_median"]:.0f} | {wf["minor_faults_median"]:.0f} |'
        )
    text += [
        "",
        "## Best natural-psi ordering per mesh",
        "",
        "| Mesh | Best among Original / W1024 / W4_B / W5 | Median ms/sweep | Speedup vs corrected GS |",
        "|---|---|---:|---:|",
    ]
    for mesh in meshes:
        candidates = [by_key[(mesh, variant)] for variant in natural_variants if (mesh, variant) in by_key]
        gs = by_key.get((mesh, "GS_matrix_workspace"))
        if candidates and gs:
            best = min(candidates, key=lambda row: float(row["median_ms_sweep"]))
            text.append(
                f'| {mesh} | {best["variant"]} | {float(best["median_ms_sweep"]):.4f} | '
                f'{float(gs["median_ms_sweep"])/float(best["median_ms_sweep"]):.3f}x |'
            )
    text += [
        "",
        "## Original vs renumbered",
        "",
        "| Pair | Variant | Original ms | Renumbered ms | Original speedup | Renumbered speedup |",
        "|---|---|---:|---:|---:|---:|",
    ]
    pair_names = [
        ("AHBody", "AHBody_original", "AHBody_renumbered"),
        ("MTBHPC_small", "MTBHPC_small_original", "MTBHPC_small_renumbered"),
        ("WD_DamBreak", "WD_DamBreak_original", "WD_DamBreak_renumbered"),
        ("Cavity3d", "Cavity3d_original", "Cavity3d_renumbered"),
        ("ConicalDiffuser", "ConicalDiffuser_original", "ConicalDiffuser_renumbered"),
    ]
    for label, original, renumbered in pair_names:
        for variant in ["GS_matrix_workspace", *natural_variants]:
            a = by_key.get((original, variant))
            b = by_key.get((renumbered, variant))
            if not a or not b:
                continue
            gs_a = by_key[(original, "GS_matrix_workspace")]
            gs_b = by_key[(renumbered, "GS_matrix_workspace")]
            speed_a = float(gs_a["median_ms_sweep"]) / float(a["median_ms_sweep"])
            speed_b = float(gs_b["median_ms_sweep"]) / float(b["median_ms_sweep"])
            text.append(f'| {label} | {variant} | {float(a["median_ms_sweep"]):.4f} | {float(b["median_ms_sweep"]):.4f} | {speed_a:.3f}x | {speed_b:.3f}x |')
    text += [
        "",
        "## Existing locality context (not recomputed)",
        "",
        "| Mesh | Natural mean edge Δ/N | same64B % | roughness | GS psi reuse P90 | IH1 psi reuse P90 | IH1 1024-row working set P90 (lines) | Fresh Original IH1/GS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in locality_context:
        def fmt(value: object) -> str:
            if value in (None, ""):
                return "NA"
            try:
                return f"{float(value):.4g}"
            except (TypeError, ValueError):
                return str(value)
        same64 = row["natural_same64B"]
        same64_pct = f"{100.0*float(same64):.4g}%" if same64 not in (None, "") else "NA"
        ih_ws = row["IH1_psi_1024row_window_lines_P90"]
        text.append(
            f'| {row["mesh"]} | {fmt(row["natural_mean_edge_delta_over_N"])} | '
            f'{same64_pct} | {fmt(row["natural_stream_roughness"])} | '
            f'{fmt(row["GS_psi_reuse_distance_P90"])} | '
            f'{fmt(row["IH1_psi_reuse_distance_P90"])} | {fmt(ih_ws)} | '
            f'{fmt(row["fresh_Original_IH1_speedup_vs_workspace_GS"])} |'
        )
    text += [
        "",
        "## Interpretation",
        "",
        f"For this {calls_per_sample}×{sweeps_per_call} series, the main comparison is matrix-workspace GS against the four natural-psi IH1 arms; all values below are medians from this series.",
        "",
        "| Mesh | GS workspace ms | Best natural-psi IH1 | IH1 ms | GS / IH1 |",
        "|---|---:|---|---:|---:|",
    ]
    for mesh in meshes:
        gs = by_key.get((mesh, "GS_matrix_workspace"))
        candidates = [by_key[(mesh, variant)] for variant in natural_variants
                      if (mesh, variant) in by_key]
        if gs and candidates:
            best = min(candidates, key=lambda row: float(row["median_ms_sweep"]))
            text.append(
                f'| {mesh} | {float(gs["median_ms_sweep"]):.4f} | {best["variant"]} | '
                f'{float(best["median_ms_sweep"]):.4f} | '
                f'{float(gs["median_ms_sweep"])/float(best["median_ms_sweep"]):.3f}× |'
            )
    local_fault_cases = [row["mesh"] for row in faults
                         if row["variant"] == "GS_local_allocation_diagnostic"
                         and float(row["minor_faults_median"]) > 0]
    workspace_fault_cases = [row["mesh"] for row in faults
                             if row["variant"] == "GS_matrix_workspace"
                             and float(row["minor_faults_median"]) > 0]
    text += [
        "",
        f"The local-allocation GS arm has nonzero median timed minor faults on: {', '.join(local_fault_cases) if local_fault_cases else 'none'}. The matrix-workspace arm has nonzero median timed minor faults on: {', '.join(workspace_fault_cases) if workspace_fault_cases else 'none'}. This is a measured association with the workspace lifecycle, not a global timing correction; both arms execute the same GS sweep arithmetic, including source-to-bPrime initialization each sweep.",
        "",
        "Ordering and workspace setup are outside smoother timing and reported separately. This is a kernel comparison and does not amortize setup into a full-solver speedup.",
        "",
        "## Historical IH1 timing context",
        "",
        "Historical IH1 measurements are shown in historical_comparison.csv; historical GS baselines are recorded separately in historical_legacy_gs.csv with per-row provenance. They used earlier benchmark series/protocols, not this series; use them only to spot broad environmental drift, not as an apples-to-apples significance test. Historical GS values are legacy local-allocation results and are not used as the corrected denominator.",
        "",
        "## Validation and provenance",
        "",
        "The executable emits a preflight line with GS workspace-vs-local bitwise equality after 1 and 4 sweeps. The progression fixture validates each natural-psi schedule for legal dependencies, bijective deterministic permutation, per-row contribution ordering, and bitwise equality to GS at 1 and 4 sweeps. Known saved permutation hashes are cross-checked in the accompanying build log.",
        "",
        "For Cavity3d_original, the broad historical timing-context CSV contained an incorrect Original-IH1 hash copied from another case. This validation uses the case-specific raw metadata hash instead; it matches the observed permutation. No historical source result was edited.",
        "",
        "The locality_context.csv joins unchanged natural-adjacency and chronological psi-locality results to the new timings. These are contextual associations, not measured cache-hit rates and not a causal prediction model. Raw rows are in raw/*.csv; full per-case stdout and build/run logs are kept in logs/*.log. summary.csv contains sample statistics; page_faults.csv contains per-variant minor/major fault distributions; correctness.json captures validation markers parsed from each complete log. Original historical files remain untouched.",
        "",
    ]
    (args.output_dir / "report.md").write_text("\n".join(text), encoding="utf-8")

    # Natural ordering / renumbered pairs plot; use the four requested variants
    # and corrected GS baseline in a directly comparable scale.
    for label, original, renumbered in pair_names:
        group = []
        for variant in ["GS_matrix_workspace", *natural_variants]:
            a = by_key.get((original, variant))
            b = by_key.get((renumbered, variant))
            if a and b:
                group.append((variant.replace("_natural_psi", ""), float(a["median_ms_sweep"])))
                group.append((variant.replace("_natural_psi", "") + " renum", float(b["median_ms_sweep"])))
        if group:
            write_bar_svg(args.output_dir / f"{label}_original_vs_renumbered.svg", f"{label}: corrected GS and natural-psi IH1", [(label, group)])
    for mesh in meshes:
        gs = by_key.get((mesh, "GS_matrix_workspace"))
        local = by_key.get((mesh, "GS_local_allocation_diagnostic"))
        if gs and local:
            write_bar_svg(args.output_dir / f"{mesh}_GS_workspace_vs_legacy.svg", f"{mesh}: GS workspace lifecycle", [(mesh, [("matrix workspace", float(gs["median_ms_sweep"])), ("local allocation", float(local["median_ms_sweep"]))])])
        if gs:
            speedups = [("GS workspace", 1.0)]
            speedups.extend(
                (variant.replace("_natural_psi", ""),
                 float(gs["median_ms_sweep"]) / float(by_key[(mesh, variant)]["median_ms_sweep"]))
                for variant in natural_variants if (mesh, variant) in by_key
            )
            write_bar_svg(args.output_dir / f"{mesh}_natural_psi_speedup.svg", f"{mesh}: speedup vs corrected GS", [(mesh, speedups)], unit="x")

    status = {
        "raw_samples": len(samples),
        "mesh_count": len(meshes),
        "summary_rows": len(stats),
        "calls_per_sample": calls_per_sample,
        "sweeps_per_call": sweeps_per_call,
        "total_sweeps_per_sample": total_sweeps,
        "meshes": meshes,
        "incomplete_or_non_15_sample_groups": [
            {"mesh": row["mesh"], "variant": row["variant"], "samples": row["samples"]}
            for row in stats if int(row["samples"]) != 15
        ],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    correctness = []
    for log_path in sorted(args.log_dir.glob("*.log")):
        content = log_path.read_text(encoding="utf-8", errors="replace")
        variant_lines = [line for line in content.splitlines() if line.startswith("IH1_NATURAL_VARIANT ")]
        preflight = next((line for line in content.splitlines() if line.startswith("WORKSPACE_REVALIDATION_PREFLIGHT ")), "")
        done = next((line for line in content.splitlines() if line.startswith("GS_IH1_REVALIDATION_DONE ")), "")
        checks = {
            "workspace_gs1_gs4": "GS1=PASS" in preflight and "GS4=PASS" in preflight,
            "natural_psi": "naturalPsi=PASS" in preflight and "packedPsi=excluded" in preflight,
            "schedule_variants": len(variant_lines) == 4 and all(
                "legalPermutation=PASS" in line
                and "deterministicPermutation=PASS" in line
                and "contributionOrder=PASS" in line
                and "bitwise1=PASS" in line
                and "bitwise4=PASS" in line
                for line in variant_lines
            ),
            "completed_15_repetitions": "reps=15" in done and "sweepsPerSample=128" in done,
        }
        saved_name_map = {
            "Original_IH1": "Original_IH1",
            "IH1W1024": "IH1W1024",
            "IH1W4_B": "IH1W4_B",
            "IH1W5_oneshot": "IH1W5_oneshot",
        }
        observed_hashes = {}
        for line in variant_lines:
            fields = dict(part.split("=", 1) for part in line.split() if "=" in part)
            if "variant" in fields and "permutationHash" in fields:
                observed_hashes[fields["variant"]] = fields["permutationHash"]
        mesh_hash_checks = {}
        for actual_name, saved_name in saved_name_map.items():
            expected = expected_hashes.get((log_path.stem, saved_name))
            if expected is None:
                continue
            observed = observed_hashes.get(actual_name)
            mesh_hash_checks[actual_name] = {
                "expected": expected,
                "observed": observed,
                "match": observed == expected,
            }
        checks["stored_permutation_hashes_match"] = (
            all(item["match"] for item in mesh_hash_checks.values())
            if mesh_hash_checks else None
        )
        correctness.append({
            "mesh": log_path.stem,
            "status": "PASS" if (
                all(value for key, value in checks.items()
                    if key != "stored_permutation_hashes_match")
                and checks["stored_permutation_hashes_match"] is not False
            ) else "INCOMPLETE_OR_FAIL",
            "checks": checks,
            "stored_hash_checks": mesh_hash_checks,
            "natural_variants": [line.split("variant=", 1)[1].split()[0]
                                 for line in variant_lines if "variant=" in line],
        })
    (args.output_dir / "correctness.json").write_text(
        json.dumps(correctness, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
