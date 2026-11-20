#!/usr/bin/env python3
"""Offline analysis of bad-psi-locality cell concentration in execution order.

The intrinsic per-cell psiP90 values are reconstructed with the existing
visualizer helper and remain indexed by original cell ID. Only the binary
execution stream changes between identity/original and IH1 permutations.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from cell_centres import read_cell_centres  # noqa: E402
from ih_permutation import read_ih_permutation  # noqa: E402
from openfoam_mesh_reader import read_poly_mesh  # noqa: E402
from visualize_ih1_locality import psi_jump_fields  # noqa: E402


WINDOWS = (64, 256, 1024, 4096, 16384)
PERCENTILES = (1, 5, 10, 20)
CLUSTER_GAPS = (8, 32, 128)
DISPERSION_GAPS = (4, 16, 64, 256)
REPRESENTATIVE_THRESHOLDS = (10_000, 50_000, 100_000, 250_000, 500_000)
# One shared quasi-log grid for all meshes. 16M is above the maximum possible
# cell-index jump in the available hierarchies, so its bad mask is empty.
ABSOLUTE_THRESHOLDS = tuple(sorted(set(
    REPRESENTATIVE_THRESHOLDS + tuple(2**power for power in range(10, 25))
)))
PROFILE_WINDOW = 1024
PROFILE_THRESHOLD = 50_000
PAIR_WINDOWS = (1024, 4096)


def percentile(values: np.ndarray, pct: float) -> float:
    if not values.size:
        return math.nan
    return float(np.percentile(values, pct, method="linear"))


def distribution(values: np.ndarray) -> dict[str, float | int]:
    clean = np.asarray(values, dtype=np.float64)
    clean = clean[np.isfinite(clean)]
    if not clean.size:
        return {"count": 0, "mean": None, "p50": None,
                "p90": None, "p99": None, "max": None}
    return {
        "count": int(clean.size),
        "mean": float(clean.mean(dtype=np.float64)),
        "p50": percentile(clean, 50),
        "p90": percentile(clean, 90),
        "p99": percentile(clean, 99),
        "max": float(clean.max()),
    }


def exact_top_fraction_mask(values: np.ndarray, percent: int) -> tuple[np.ndarray, float]:
    """Select exactly ceil(percent*N/100), breaking equal-value ties by cell ID."""
    if not 0 < percent <= 100 or not values.size:
        raise ValueError("percent must be in 1..100 and values must be nonempty")
    count = max(1, (percent*values.size + 99)//100)
    cutoff = float(np.partition(values, values.size - count)[values.size - count])
    mask = values > cutoff
    tied = np.flatnonzero(values == cutoff)
    remaining = count - int(np.count_nonzero(mask))
    if remaining > 0:
        mask[tied[:remaining]] = True
    if int(np.count_nonzero(mask)) != count:
        raise AssertionError("top-percent mask did not select the requested count")
    return mask, cutoff


def sliding_density(bad_stream: np.ndarray, window: int) -> np.ndarray:
    if window < 1 or window > bad_stream.size:
        raise ValueError("window must fit the execution stream")
    prefix = np.empty(bad_stream.size + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(bad_stream, dtype=np.int64, out=prefix[1:])
    return (prefix[window:] - prefix[:-window]).astype(np.float64)/window


def bad_run_metrics(positions: np.ndarray) -> dict[str, object]:
    if not positions.size:
        empty = distribution(np.empty(0))
        return {"badSpan": 0, "firstBadPos": None, "lastBadPos": None,
                "occupancyWithinSpan": None, "contiguousRunCount": 0,
                "runLength": empty, "goodGap": empty,
                "badPositionGaps": empty, "gapFractions": {str(g): 0.0 for g in DISPERSION_GAPS},
                "clusters": {str(g): {"count": 0, "span": empty, "badCells": empty}
                             for g in CLUSTER_GAPS}}
    gaps = np.diff(positions).astype(np.int64)
    run_breaks = np.flatnonzero(gaps > 1) + 1
    run_lengths = np.diff(np.concatenate(([0], run_breaks, [positions.size])))
    good_gaps = gaps - 1
    span = int(positions[-1] - positions[0] + 1)
    clusters = {}
    for allowed_good_gap in CLUSTER_GAPS:
        breaks = np.flatnonzero(good_gaps > allowed_good_gap) + 1
        starts = np.concatenate(([0], breaks))
        ends = np.concatenate((breaks, [positions.size]))
        counts = ends - starts
        spans = positions[ends - 1] - positions[starts] + 1
        clusters[str(allowed_good_gap)] = {
            "count": int(counts.size),
            "span": distribution(spans),
            "badCells": distribution(counts),
        }
    return {
        "badSpan": span,
        "firstBadPos": int(positions[0]),
        "lastBadPos": int(positions[-1]),
        "occupancyWithinSpan": float(positions.size/span),
        "contiguousRunCount": int(run_lengths.size),
        "runLength": distribution(run_lengths),
        "goodGap": distribution(good_gaps[good_gaps > 0]),
        "badPositionGaps": distribution(gaps),
        "gapFractions": {
            str(limit): float(np.count_nonzero(gaps <= limit)/gaps.size)
            for limit in DISPERSION_GAPS
        } if gaps.size else {str(g): 0.0 for g in DISPERSION_GAPS},
        "clusters": clusters,
    }


def geometric_extent(centres: np.ndarray, bad_mask: np.ndarray) -> dict[str, object]:
    if centres.shape != (bad_mask.size, 3):
        raise ValueError("centroid array must be cells x 3")
    mesh_min = centres.min(axis=0)
    mesh_max = centres.max(axis=0)
    mesh_extent = mesh_max - mesh_min
    selected = centres[bad_mask]
    if not selected.size:
        return {"badCells": 0, "extentXYZNormalized": [0.0, 0.0, 0.0],
                "bboxVolumeNormalized": 0.0}
    bad_extent = selected.max(axis=0) - selected.min(axis=0)
    normalized = np.divide(
        bad_extent, mesh_extent, out=np.zeros(3, dtype=np.float64), where=mesh_extent > 0
    )
    mesh_volume = float(np.prod(mesh_extent))
    bad_volume = float(np.prod(bad_extent))
    return {
        "badCells": int(selected.shape[0]),
        "extentXYZNormalized": normalized.tolist(),
        "bboxVolumeNormalized": bad_volume/mesh_volume if mesh_volume > 0 else math.nan,
    }


def _csv_write(path: Path, fields: tuple[str, ...], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: ("" if isinstance(value, (float, np.floating))
                      and not math.isfinite(float(value)) else value)
                for key, value in row.items()
            })


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    if isinstance(value, np.integer):
        return int(value)
    return value


def ratio_or_none(numerator: float, denominator: float) -> float | None:
    return numerator/denominator if denominator else None


def csv_na(value):
    return "NA" if value is None else value


def log_threshold_integral(thresholds: np.ndarray, values: np.ndarray) -> float:
    """Trapezoidal area on the natural-log threshold axis."""
    valid = np.isfinite(values) & np.isfinite(thresholds) & (thresholds > 0)
    if np.count_nonzero(valid) < 2:
        return 0.0
    x = np.log(thresholds[valid].astype(np.float64))
    y = values[valid].astype(np.float64)
    return float(np.trapz(y, x))


def paired_threshold_curves(
    mesh_name: str,
    absolute_rows: list[dict[str, object]],
    dispersion_rows: list[dict[str, object]],
    runtime: dict[str, object],
) -> list[dict[str, object]]:
    """Join order-specific density and run metrics into cross-order curves."""
    density = {
        (str(row["criterion"]), str(row["order"]), int(row["window"])): row
        for row in absolute_rows
    }
    dispersion = {
        (str(row["criterion"]), str(row["order"])): row
        for row in dispersion_rows
    }
    result = []
    for key, original_density in density.items():
        criterion, order, window = key
        if order != "Original_LDU":
            continue
        ih1_density = density[(criterion, "IH1W1024", window)]
        original_runs = dispersion[(criterion, "Original_LDU")]
        ih1_runs = dispersion[(criterion, "IH1W1024")]
        bad_count = int(original_density["badCells"])
        cells = int(round(bad_count/float(original_density["globalBadFraction"]))) \
            if float(original_density["globalBadFraction"]) else 0
        p99_gain = ratio_or_none(
            float(original_density["densityP99"])-float(ih1_density["densityP99"]),
            float(original_density["densityP99"]),
        )
        max_gain = ratio_or_none(
            float(original_density["densityMax"])-float(ih1_density["densityMax"]),
            float(original_density["densityMax"]),
        )
        threshold = int(float(original_density["cutoffPsiP90"]))
        result.append({
            "mesh": mesh_name,
            "threshold": threshold,
            "K": window,
            "cells": cells,
            "Nbad": bad_count,
            "badFraction": original_density["globalBadFraction"],
            "goodPerBad": csv_na(ratio_or_none(cells-bad_count, bad_count)),
            "maxDensity_LDU": original_density["densityMax"],
            "maxDensity_IH1": ih1_density["densityMax"],
            "P99Density_LDU": original_density["densityP99"],
            "P99Density_IH1": ih1_density["densityP99"],
            "concentrationFactorMax_LDU": original_density["concentrationFactorMax"],
            "concentrationFactorMax_IH1": ih1_density["concentrationFactorMax"],
            "concentrationFactorP99_LDU": original_density["concentrationFactorP99"],
            "concentrationFactorP99_IH1": ih1_density["concentrationFactorP99"],
            "dispersionGainMax": csv_na(max_gain),
            "dispersionGainP99": csv_na(p99_gain),
            "badGapP50_LDU": original_runs["badPositionGapP50"],
            "badGapP90_LDU": original_runs["badPositionGapP90"],
            "badGapP99_LDU": original_runs["badPositionGapP99"],
            "badGapP50_IH1": ih1_runs["badPositionGapP50"],
            "badGapP90_IH1": ih1_runs["badPositionGapP90"],
            "badGapP99_IH1": ih1_runs["badPositionGapP99"],
            "maxBadRun_LDU": original_runs["runMax"],
            "maxBadRun_IH1": ih1_runs["runMax"],
            "runtimeGS_median_ms": csv_na(runtime.get("gsMedianMs")),
            "runtimeIH1_median_ms": csv_na(runtime.get("ih1MedianMs")),
            "runtimeSpeedupIH1vsGS": csv_na(runtime.get("speedupIH1vsGS")),
            "runtimeDeltaPercent": csv_na(runtime.get("deltaPercent")),
            "runtimeSource": runtime.get("source") or "NA",
        })
    return result


def _order_stream(mask: np.ndarray, order: str, new_to_old: np.ndarray) -> np.ndarray:
    if order == "Original_LDU":
        return mask
    if order == "IH1W1024":
        return mask[new_to_old]
    raise ValueError(order)


def _density_summary(stream: np.ndarray, window: int, global_fraction: float):
    density = sliding_density(stream, window)
    stats = distribution(density)
    stats.update({
        "window": window,
        "globalBadFraction": global_fraction,
        "concentrationFactorP99": stats["p99"]/global_fraction if global_fraction else None,
        "concentrationFactorMax": stats["max"]/global_fraction if global_fraction else None,
    })
    return stats, density


def _profile_plot(path: Path, original: np.ndarray, ih1: np.ndarray, title: str):
    width, height, margin = 1800, 620, 36
    plot_h = height - margin - 36
    image = Image.new("RGB", (width, height), (9, 12, 18))
    draw = ImageDraw.Draw(image)
    x0, y0 = margin, 20
    x1, y1 = width - 20, y0 + plot_h
    draw.line((x0, y0, x0, y1), fill=(85, 205, 235), width=1)
    draw.line((x0, y1, x1, y1), fill=(85, 205, 235), width=1)
    max_value = max(float(original.max(initial=0)), float(ih1.max(initial=0)), 1e-12)

    def points(values):
        result = []
        for group in np.array_split(values, width - margin - 20):
            if group.size:
                result.append(max(0.0, float(group.mean())))
        xs = np.linspace(x0, x1, len(result), dtype=np.int32)
        ys = y1 - np.rint(np.asarray(result)/max_value*(plot_h - 1)).astype(np.int32)
        return list(zip(xs.tolist(), ys.tolist()))

    draw.line(points(original), fill=(80, 210, 130), width=2)
    draw.line(points(ih1), fill=(255, 170, 70), width=2)
    draw.text((x0, y1 + 8), title, fill=(180, 245, 150))
    draw.text((width - 410, 5), "Original: green   IH1: orange", fill=(180, 245, 150))
    image.save(path)


def analyze_mesh(name: str, mesh_path: Path, permutation_path: Path,
                 output_dir: Path, absolute_thresholds: tuple[int, ...],
                 centroids_path: Path | None,
                 runtime: dict[str, object] | None = None) -> dict[str, object]:
    mesh = read_poly_mesh(mesh_path)
    permutation = read_ih_permutation(permutation_path)
    if permutation.variant != "IH1W1024" or permutation.level != 0:
        raise ValueError(f"{name}: expected L0 IH1W1024 permutation")
    if permutation.n_cells != mesh.n_cells:
        raise ValueError(f"{name}: mesh/permutation cell count mismatch")
    if not np.array_equal(np.sort(permutation.new_to_old), np.arange(mesh.n_cells)):
        raise ValueError(f"{name}: permutation is not bijective")

    # This existing helper returns its arrays in original cell-ID space; its
    # psiP90 is therefore intrinsic and the same mask applies to both orders.
    _, psi_p90, _, psi_reads = psi_jump_fields(mesh, permutation)
    out = output_dir / name
    out.mkdir(parents=True, exist_ok=True)

    masks: dict[str, np.ndarray] = {}
    thresholds: dict[str, float] = {}
    for pct in PERCENTILES:
        mask, threshold = exact_top_fraction_mask(psi_p90, pct)
        masks[f"isBad{pct}"] = mask
        thresholds[f"top{pct}Percent"] = threshold
    for threshold in absolute_thresholds:
        masks[f"absolute_{threshold}"] = psi_p90 >= threshold
    np.savez_compressed(
        out / f"{name}_psiP90_bad_masks.npz",
        cellId=np.arange(mesh.n_cells, dtype=np.int32),
        psiP90=psi_p90.astype(np.float64, copy=False),
        **masks,
    )

    orders = {
        "Original_LDU": np.arange(mesh.n_cells, dtype=np.int32),
        "IH1W1024": permutation.new_to_old,
    }
    percentile_rows = []
    absolute_rows = []
    dispersion_rows = []
    profiles = {}
    all_metrics: dict[str, object] = {}

    def process_mask(key: str, criterion: str, cutoff: float, mask: np.ndarray,
                     target_rows: list[dict[str, object]]):
        global_fraction = float(mask.mean())
        positions_by_order = {}
        for order_name, order in orders.items():
            stream = _order_stream(mask, order_name, permutation.new_to_old)
            positions = np.flatnonzero(stream)
            positions_by_order[order_name] = positions
            windows_summary = {}
            for window in WINDOWS:
                density_stats, density_values = _density_summary(
                    stream, window, global_fraction
                )
                windows_summary[str(window)] = density_stats
                target_rows.append({
                    "mesh": name, "order": order_name, "criterion": criterion,
                    "cutoffPsiP90": cutoff, "badCells": int(mask.sum()),
                    "globalBadFraction": global_fraction, "window": window,
                    "goodPerBad": ratio_or_none(mesh.n_cells-int(mask.sum()), int(mask.sum())),
                    "densityMean": density_stats["mean"],
                    "densityP50": density_stats["p50"],
                    "densityP90": density_stats["p90"],
                    "densityP99": density_stats["p99"],
                    "densityMax": density_stats["max"],
                    "concentrationFactorP99": density_stats["concentrationFactorP99"],
                    "concentrationFactorMax": density_stats["concentrationFactorMax"],
                })
                if criterion == "absolute_50000" and window == PROFILE_WINDOW:
                    profiles[order_name] = density_values
            run_info = bad_run_metrics(positions)
            dispersion_rows.append({
                "mesh": name, "order": order_name, "criterion": criterion,
                "cutoffPsiP90": cutoff, "badCells": int(mask.sum()),
                "globalBadFraction": global_fraction,
                "firstBadPos": run_info["firstBadPos"],
                "lastBadPos": run_info["lastBadPos"],
                "badSpan": run_info["badSpan"],
                "occupancyWithinSpan": run_info["occupancyWithinSpan"],
                "contiguousBadRuns": run_info["contiguousRunCount"],
                "runP50": run_info["runLength"]["p50"],
                "runP90": run_info["runLength"]["p90"],
                "runP99": run_info["runLength"]["p99"],
                "runMax": run_info["runLength"]["max"],
                "goodGapP50": run_info["goodGap"]["p50"],
                "goodGapP90": run_info["goodGap"]["p90"],
                "goodGapP99": run_info["goodGap"]["p99"],
                "badPositionGapP50": run_info["badPositionGaps"]["p50"],
                "badPositionGapP90": run_info["badPositionGaps"]["p90"],
                "badPositionGapP99": run_info["badPositionGaps"]["p99"],
                "badPositionGapMax": run_info["badPositionGaps"]["max"],
                **{f"gapFractionLE{g}": run_info["gapFractions"][str(g)]
                   for g in DISPERSION_GAPS},
                **{f"clustersG{g}": run_info["clusters"][str(g)]["count"]
                   for g in CLUSTER_GAPS},
                **{f"clustersG{g}SpanP50": run_info["clusters"][str(g)]["span"]["p50"]
                   for g in CLUSTER_GAPS},
                **{f"clustersG{g}SpanP90": run_info["clusters"][str(g)]["span"]["p90"]
                   for g in CLUSTER_GAPS},
                **{f"clustersG{g}BadP50": run_info["clusters"][str(g)]["badCells"]["p50"]
                   for g in CLUSTER_GAPS},
                **{f"clustersG{g}BadP90": run_info["clusters"][str(g)]["badCells"]["p90"]
                   for g in CLUSTER_GAPS},
            })
            all_metrics[f"{key}/{order_name}"] = {
                "globalBadFraction": global_fraction,
                "badCells": int(mask.sum()),
                "windows": windows_summary,
                "runsAndClusters": run_info,
            }
        return positions_by_order

    for pct in PERCENTILES:
        key = f"top{pct}Percent"
        process_mask(key, key, thresholds[key], masks[f"isBad{pct}"], percentile_rows)
    for threshold in absolute_thresholds:
        key = f"absolute_{threshold}"
        process_mask(key, key, float(threshold), masks[key], absolute_rows)

    # Span expansion is reported against the same fixed bad-cell set.
    span_expansion = {}
    for criterion in [f"top{pct}Percent" for pct in PERCENTILES] + [
        f"absolute_{t}" for t in absolute_thresholds
    ]:
        original = all_metrics[f"{criterion}/Original_LDU"]["runsAndClusters"]["badSpan"]
        ih1 = all_metrics[f"{criterion}/IH1W1024"]["runsAndClusters"]["badSpan"]
        span_expansion[criterion] = {
            "originalSpan": original,
            "ih1Span": ih1,
            "spanExpansion": ih1/original if original else None,
            "originalOccupancy": all_metrics[f"{criterion}/Original_LDU"]["runsAndClusters"]["occupancyWithinSpan"],
            "ih1Occupancy": all_metrics[f"{criterion}/IH1W1024"]["runsAndClusters"]["occupancyWithinSpan"],
        }

    if PROFILE_THRESHOLD not in absolute_thresholds:
        raise ValueError("profile threshold must be among absolute thresholds")
    profile_orig = profiles["Original_LDU"]
    profile_ih1 = profiles["IH1W1024"]
    profile_path = out / f"{name}_absolute{PROFILE_THRESHOLD}_density{PROFILE_WINDOW}.csv"
    _csv_write(profile_path,
               ("execPos", "originalBadDensity1024", "ih1BadDensity1024"),
               ({"execPos": i, "originalBadDensity1024": f"{profile_orig[i]:.9g}",
                 "ih1BadDensity1024": f"{profile_ih1[i]:.9g}"}
                for i in range(profile_orig.size)))
    plot_path = out / f"{name}_absolute{PROFILE_THRESHOLD}_density{PROFILE_WINDOW}.png"
    _profile_plot(plot_path, profile_orig, profile_ih1,
                  f"{name}: psiP90 >= {PROFILE_THRESHOLD}, window {PROFILE_WINDOW}")

    extents = None
    if centroids_path is not None:
        centres = read_cell_centres(centroids_path)
        extents = {
            str(t): geometric_extent(centres, psi_p90 >= t)
            for t in REPRESENTATIVE_THRESHOLDS if t in absolute_thresholds
        }

    _csv_write(out / f"{name}_percentile_density.csv", tuple(percentile_rows[0]), percentile_rows)
    _csv_write(out / f"{name}_absolute_density.csv", tuple(absolute_rows[0]), absolute_rows)
    _csv_write(out / f"{name}_dispersion.csv", tuple(dispersion_rows[0]), dispersion_rows)

    runtime = runtime or {}
    curve_rows = paired_threshold_curves(name, absolute_rows, dispersion_rows, runtime)
    _csv_write(out / f"{name}_threshold_curve.csv", tuple(curve_rows[0]), curve_rows)

    summary = {
        "mesh": name,
        "polyMeshPath": str(mesh.poly_mesh_dir),
        "cells": mesh.n_cells,
        "internalFaces": mesh.n_internal_faces,
        "topologySha256": mesh.topology_checksum(),
        "ih1PermutationPath": str(permutation_path),
        "psiReads": psi_reads,
        "intrinsicPsiP90": distribution(psi_p90),
        "percentileThresholdPsiP90": thresholds,
        "absoluteThresholdsPsiP90": list(absolute_thresholds),
        "thresholdGridPolicy": (
            "shared powers of two from 2^10 through 2^24 plus representative "
            "thresholds 10000, 50000, 100000, 250000, 500000"
        ),
        "maskPolicy": "exact top ceil(percent*N); ties resolved by lower original cell ID",
        "orders": list(orders),
        "windows": list(WINDOWS),
        "clusterMergeMaxGoodGap": list(CLUSTER_GAPS),
        "dispersionGapThresholds": list(DISPERSION_GAPS),
        "metrics": all_metrics,
        "spanExpansion": span_expansion,
        "spatialExtent": extents,
        "spatialExtentNote": (
            "No centroid input supplied; skipped." if extents is None else None
        ),
        "profile": {
            "threshold": PROFILE_THRESHOLD,
            "window": PROFILE_WINDOW,
            "csv": str(profile_path),
            "png": str(plot_path),
            "plotDownsampling": "mean density per horizontal pixel bin",
        },
        "badMaskArchive": str(out / f"{name}_psiP90_bad_masks.npz"),
        "thresholdCurveCsv": str(out / f"{name}_threshold_curve.csv"),
        "runtimeContext": runtime,
    }
    (out / f"{name}_summary.json").write_text(
        json.dumps(json_safe(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def parse_named(items: list[str], flag: str) -> dict[str, Path]:
    result = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"{flag} requires NAME=PATH")
        name, path = item.split("=", 1)
        if name in result:
            raise SystemExit(f"duplicate {flag} name {name}")
        result[name] = Path(path)
    return result


def read_runtime_context(path: Path | None, mesh_names: set[str]) -> dict[str, dict[str, object]]:
    """Read only previously saved benchmark summaries; missing pairs stay NA."""
    result = {
        name: {"gsMedianMs": None, "ih1MedianMs": None,
               "speedupIH1vsGS": None, "deltaPercent": None,
               "source": None}
        for name in mesh_names
    }
    if path is None:
        return result
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            name = row["mesh"]
            if name not in result:
                continue
            def parse_optional(field):
                raw = row.get(field, "").strip()
                return float(raw) if raw and raw.upper() != "NA" else None
            gs = parse_optional("gsMedianMs")
            ih1 = parse_optional("ih1MedianMs")
            result[name] = {
                "gsMedianMs": gs,
                "ih1MedianMs": ih1,
                "speedupIH1vsGS": gs/ih1 if gs is not None and ih1 else None,
                "deltaPercent": (ih1/gs-1.0)*100 if gs and ih1 is not None else None,
                "source": row.get("source", "") or None,
            }
    return result


def _write_cross_mesh_outputs(output_dir: Path,
                              summaries: list[dict[str, object]],
                              runtime: dict[str, dict[str, object]]) -> None:
    curves: list[dict[str, object]] = []
    integrated_rows = []
    family_rows = []
    family_delta_rows = []
    for summary in summaries:
        name = str(summary["mesh"])
        runtime_info = runtime.get(name, {})
        mesh_curve_path = Path(str(summary["thresholdCurveCsv"]))
        with mesh_curve_path.open(newline="", encoding="utf-8") as source:
            mesh_curves = list(csv.DictReader(source))
        for row in mesh_curves:
            row["runtimeGS_median_ms"] = csv_na(runtime_info.get("gsMedianMs"))
            row["runtimeIH1_median_ms"] = csv_na(runtime_info.get("ih1MedianMs"))
            row["runtimeSpeedupIH1vsGS"] = csv_na(runtime_info.get("speedupIH1vsGS"))
            row["runtimeDeltaPercent"] = csv_na(runtime_info.get("deltaPercent"))
            row["runtimeSource"] = runtime_info.get("source") or "NA"
            curves.append(row)
            if int(row["K"]) in PAIR_WINDOWS:
                family_rows.append({
                    "family": name.split("_", 1)[0],
                    "variant": name,
                    "threshold": row["threshold"],
                    "badFraction": row["badFraction"],
                    "dispersionGainMax": row["dispersionGainMax"],
                    "runtimeDeltaPercent": csv_na(runtime_info.get("deltaPercent")),
                    "K": row["K"],
                })

        for window in PAIR_WINDOWS:
            selected = [row for row in mesh_curves if int(row["K"]) == window]
            selected.sort(key=lambda row: int(row["threshold"]))
            thresholds = np.asarray([int(row["threshold"]) for row in selected])
            fractions = np.asarray([float(row["badFraction"]) for row in selected])
            gains = np.asarray([
                float(row["dispersionGainMax"])
                if row["dispersionGainMax"] not in ("", "None", "NA")
                else math.nan for row in selected
            ])
            weighted_positive = np.where(np.isfinite(gains), np.maximum(gains, 0)*fractions, 0)
            weighted_signed = np.where(np.isfinite(gains), gains*fractions, 0)
            integrated_rows.append({
                "mesh": name,
                "K": window,
                "badMassScore": log_threshold_integral(thresholds, fractions),
                "dispersionBenefitScore": log_threshold_integral(thresholds, weighted_positive),
                "dispersionSignedScore": log_threshold_integral(thresholds, weighted_signed),
                "runtimeSpeedupIH1vsGS": csv_na(runtime_info.get("speedupIH1vsGS")),
                "runtimeDeltaPercent": csv_na(runtime_info.get("deltaPercent")),
            })

    if curves:
        by_name = {str(summary["mesh"]): summary for summary in summaries}
        for family in ("AHBody", "MTBHPC", "WD_DamBreak"):
            original_name = f"{family}_original"
            renumbered_name = f"{family}_renumbered"
            if original_name not in by_name or renumbered_name not in by_name:
                continue
            def family_index(mesh_name):
                with Path(str(by_name[mesh_name]["thresholdCurveCsv"])).open(
                    newline="", encoding="utf-8"
                ) as source:
                    return {
                        (int(row["threshold"]), int(row["K"])): row
                        for row in csv.DictReader(source)
                    }
            original_map = family_index(original_name)
            renumbered_map = family_index(renumbered_name)
            for key in sorted(original_map.keys() & renumbered_map.keys()):
                before = original_map[key]
                after = renumbered_map[key]
                family_delta_rows.append({
                    "family": family,
                    "threshold": key[0],
                    "K": key[1],
                    "badFraction_original": before["badFraction"],
                    "badFraction_renumbered": after["badFraction"],
                    "badFractionDelta_renumberedMinusOriginal": (
                        float(after["badFraction"])-float(before["badFraction"])
                    ),
                    "dispersionGainMax_original": before["dispersionGainMax"],
                    "dispersionGainMax_renumbered": after["dispersionGainMax"],
                    "dispersionGainMaxDelta_renumberedMinusOriginal": (
                        float(after["dispersionGainMax"])-float(before["dispersionGainMax"])
                        if before["dispersionGainMax"] not in ("", "NA")
                        and after["dispersionGainMax"] not in ("", "NA") else "NA"
                    ),
                    "runtimeDeltaPercent_original": before["runtimeDeltaPercent"],
                    "runtimeDeltaPercent_renumbered": after["runtimeDeltaPercent"],
                })
        _csv_write(output_dir / "cross_mesh_threshold_sweep.csv", tuple(curves[0]), curves)
        _csv_write(output_dir / "integrated_score_summary.csv", tuple(integrated_rows[0]), integrated_rows)
        _csv_write(output_dir / "family_original_renumbered.csv", tuple(family_rows[0]), family_rows)
        _csv_write(output_dir / "family_renumbering_deltas.csv",
                   tuple(family_delta_rows[0]), family_delta_rows)
        representatives = []
        wanted = set(REPRESENTATIVE_THRESHOLDS)
        for row in curves:
            if int(row["threshold"]) in wanted and int(row["K"]) in PAIR_WINDOWS:
                representatives.append(row)
        _csv_write(output_dir / "representative_thresholds.csv",
                   tuple(representatives[0]), representatives)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", action="append", default=[], metavar="NAME=POLYMESH")
    parser.add_argument("--permutation", action="append", default=[], metavar="NAME=IHPERM")
    parser.add_argument("--centroids", action="append", default=[], metavar="NAME=FILE")
    parser.add_argument("--runtime-csv", type=Path,
                        help="saved benchmark context CSV: mesh,gsMedianMs,ih1MedianMs,source")
    parser.add_argument("--absolute-thresholds", type=int, nargs="+",
                        default=list(ABSOLUTE_THRESHOLDS))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    meshes = parse_named(args.mesh, "--mesh")
    permutations = parse_named(args.permutation, "--permutation")
    centroids = parse_named(args.centroids, "--centroids")
    if not meshes or meshes.keys() != permutations.keys():
        raise SystemExit("--mesh and --permutation names must match")
    if centroids and not centroids.keys() <= meshes.keys():
        raise SystemExit("centroid names must be a subset of mesh names")
    runtime_context = read_runtime_context(args.runtime_csv, set(meshes))
    summaries = []
    for name in meshes:
        print(f"ANALYZE {name}", flush=True)
        summary = analyze_mesh(
            name, meshes[name], permutations[name], args.output_dir,
            tuple(args.absolute_thresholds), centroids.get(name), runtime_context[name],
        )
        summaries.append(summary)
        print(json.dumps({"mesh": name, "cells": summary["cells"],
                          "psiP90": summary["intrinsicPsiP90"],
                          "spanExpansion": summary["spanExpansion"]}, indent=2), flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_cross_mesh_outputs(args.output_dir, summaries, runtime_context)
    (args.output_dir / "summary.json").write_text(
        json.dumps(json_safe(summaries), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"SUMMARY {args.output_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
