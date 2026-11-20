#!/usr/bin/env python3
"""Visualize IH1 execution and psi-read locality in physical mesh space."""

from __future__ import annotations

import argparse
from collections import Counter, deque
import csv
from dataclasses import dataclass
from typing import Iterable
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

from analyze_mesh_ordering import _build_ldu_adjacency_stream
from cell_centres import read_cell_centres
from ih_permutation import IHPermutation, read_ih_permutation
from openfoam_mesh_reader import PolyMeshTopology, read_poly_mesh


@dataclass
class LocalityFields:
    row_prev_jump: np.ndarray
    chunk_boundary: np.ndarray
    chunk_boundary_jump: np.ndarray
    psi_jump_mean: np.ndarray
    psi_jump_p90: np.ndarray
    psi_jump_max: np.ndarray


@dataclass
class CaseData:
    name: str
    mesh: PolyMeshTopology
    permutation: IHPermutation
    centres: np.ndarray
    fields: LocalityFields
    statistics: dict[str, object]
    is_original: bool = False


def lower_percentile(values: np.ndarray, fraction: float) -> float:
    if values.size == 0:
        return 0.0
    index = int(fraction*(values.size - 1))
    return float(np.partition(values, index)[index])


def percentile_summary(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean(dtype=np.float64)) if values.size else 0.0,
        "p50": lower_percentile(values, 0.50),
        "p90": lower_percentile(values, 0.90),
        "p99": lower_percentile(values, 0.99),
        "max": float(values.max(initial=0)),
    }


def execution_row_jumps(new_to_old: np.ndarray) -> np.ndarray:
    jumps = np.zeros(new_to_old.size, dtype=np.float64)
    if new_to_old.size > 1:
        jumps[1:] = np.abs(
            new_to_old[1:].astype(np.int64)
            - new_to_old[:-1].astype(np.int64)
        )
    return jumps


def execution_to_original(
    execution_values: np.ndarray, new_to_old: np.ndarray
) -> np.ndarray:
    result = np.empty_like(execution_values)
    result[new_to_old] = execution_values
    return result


def chunk_boundary_fields(
    new_to_old: np.ndarray, level_starts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if level_starts is None:
        raise ValueError("permutation file has no levelStarts; regenerate as v2")
    row_jumps = execution_row_jumps(new_to_old)
    boundary_execution = np.zeros(new_to_old.size, dtype=np.float64)
    boundary_execution[level_starts[:-1]] = 1.0
    boundary_jump_execution = boundary_execution*row_jumps
    return (
        execution_to_original(row_jumps, new_to_old),
        execution_to_original(boundary_execution, new_to_old),
        execution_to_original(boundary_jump_execution, new_to_old),
    )


def psi_jump_fields(
    mesh: PolyMeshTopology, permutation: IHPermutation
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Calculate per-physical-cell jumps from actual incoming|outgoing rows.

    Rows are visited in IH execution order, but columns remain original cell
    indices.  Neighbours are never sorted: incoming and outgoing groups retain
    internal-face ID order, matching the packed IH1 construction.
    """
    n_faces = mesh.n_internal_faces
    owner = np.frombuffer(mesh.owner, dtype=np.int32, count=n_faces)
    neighbour = np.frombuffer(mesh.neighbour, dtype=np.int32)
    stream, degree = _build_ldu_adjacency_stream(
        mesh.n_cells, owner, neighbour
    )
    row_starts = np.empty(mesh.n_cells + 1, dtype=np.int64)
    row_starts[0] = 0
    np.cumsum(degree, out=row_starts[1:])

    means = np.zeros(mesh.n_cells, dtype=np.float64)
    p90s = np.zeros(mesh.n_cells, dtype=np.float64)
    maxima = np.zeros(mesh.n_cells, dtype=np.float64)
    execution_degree = degree[permutation.new_to_old]
    max_degree = int(execution_degree.max(initial=0))
    batch = 250_000
    for row_degree in range(2, max_degree + 1):
        rows = np.flatnonzero(execution_degree == row_degree)
        for begin in range(0, rows.size, batch):
            selected_rows = rows[begin : begin + batch]
            old_cells = permutation.new_to_old[selected_rows]
            positions = (
                row_starts[old_cells, None]
                + np.arange(row_degree, dtype=np.int64)[None, :]
            )
            columns = stream[positions].astype(np.int64, copy=False)
            jumps = np.abs(np.diff(columns, axis=1))
            means[old_cells] = jumps.mean(axis=1)
            maxima[old_cells] = jumps.max(axis=1)
            p90_index = int(0.9*(jumps.shape[1] - 1))
            p90s[old_cells] = np.partition(
                jumps, p90_index, axis=1
            )[:, p90_index]
    return means, p90s, maxima, int(stream.size)


def log_brightness(values: np.ndarray, threshold: float) -> np.ndarray:
    if threshold <= 0:
        return np.zeros(values.shape, dtype=np.uint8)
    scaled = np.log1p(np.maximum(values, 0))/math.log1p(threshold)
    return np.rint(255*np.minimum(scaled, 1.0)).astype(np.uint8)


def normalization_threshold(values: np.ndarray) -> float:
    threshold = lower_percentile(values, 0.99)
    if threshold <= 0:
        threshold = float(values.max(initial=0))
    return threshold if threshold > 0 else 1.0


def projection_coordinates(
    centres: np.ndarray,
    axes: tuple[int, int],
    panel_size: int,
    margin: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    first = centres[:, axes[0]]
    second = centres[:, axes[1]]
    first_min, first_max = float(first.min()), float(first.max())
    second_min, second_max = float(second.min()), float(second.max())
    first_range = max(first_max - first_min, np.finfo(float).eps)
    second_range = max(second_max - second_min, np.finfo(float).eps)
    usable = panel_size - 2*margin
    scale = min(usable/first_range, usable/second_range)
    first_offset = margin + 0.5*(usable - scale*first_range)
    second_offset = margin + 0.5*(usable - scale*second_range)
    x = np.rint(first_offset + scale*(first - first_min)).astype(np.int32)
    y = np.rint(
        panel_size - 1 - (second_offset + scale*(second - second_min))
    ).astype(np.int32)
    np.clip(x, 0, panel_size - 1, out=x)
    np.clip(y, 0, panel_size - 1, out=y)
    return x, y, scale


def save_execution_raster(
    path: Path,
    permutation: IHPermutation,
    width: int,
    threshold: float,
    show_markers: bool,
) -> None:
    jumps = execution_row_jumps(permutation.new_to_old)
    pixels = log_brightness(jumps, threshold)
    height = (pixels.size + width - 1)//width
    raster = np.zeros(height*width, dtype=np.uint8)
    raster[: pixels.size] = pixels
    raster = raster.reshape((height, width))
    if show_markers:
        markers = np.zeros_like(raster)
        positions = permutation.level_starts[:-1]
        if getattr(permutation, "variant", "") == "Original":
            positions = np.empty(0, dtype=np.int64)
        markers[positions//width, positions % width] = 255
        canvas = np.zeros((2*height + 1, width), dtype=np.uint8)
        canvas[:height] = raster
        canvas[height + 1 :] = markers
    else:
        canvas = raster
    Image.fromarray(canvas, mode="L").save(path)


def save_scalar_execution_raster(
    path: Path, values: np.ndarray, width: int, low: float, high: float
) -> None:
    """Write a row-major execution raster with a fixed, absolute scale."""
    if width < 1 or high <= low:
        raise ValueError("invalid raster width or scalar range")
    scaled = np.clip((np.asarray(values, dtype=np.float64) - low)/(high - low), 0, 1)
    pixels = np.rint(255*scaled).astype(np.uint8)
    height = (pixels.size + width - 1)//width
    raster = np.zeros(height*width, dtype=np.uint8)
    raster[:pixels.size] = pixels
    Image.fromarray(raster.reshape((height, width)), mode="L").save(path)


def synthetic_ldu_coefficients(
    mesh: PolyMeshTopology,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce the numeric matrix built by harness::makeMatrix exactly.

    The returned arrays correspond to the actual benchmark LDU arrays:
    ``diag``, ``lower`` and ``upper``. Coefficients are independent of the
    visual metric, but reconstructing them ties the access model to the same
    workload values and array lengths used by the smoother.
    """
    n_cells = mesh.n_cells
    n_faces = mesh.n_internal_faces
    owners = np.frombuffer(mesh.owner, dtype=np.int32, count=n_faces)
    neighbours = np.frombuffer(mesh.neighbour, dtype=np.int32, count=n_faces)
    edge_values = np.empty(n_faces, dtype=np.float64)
    diag = np.zeros(n_cells, dtype=np.float64)
    for face in range(n_faces):
        owner = int(owners[face])
        neighbour = int(neighbours[face])
        value = 1.0 + 0.001*((17*owner + 13*neighbour) % 101)
        edge_values[face] = value
        # Keep the same per-face accumulation order as ScheduleBuilder.C.
        diag[owner] += value
        diag[neighbour] += value
    total = 0.0
    for value in diag:
        total += float(value)
    mean_diag = total/n_cells
    diag += 0.25*mean_diag
    upper = -edge_values
    lower = -edge_values.copy()
    return diag, lower, upper


def _owner_face_addressing(
    owners: np.ndarray, n_cells: int
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(owners, kind="stable")
    counts = np.bincount(owners, minlength=n_cells).astype(np.int64)
    starts = np.empty(n_cells + 1, dtype=np.int64)
    starts[0] = 0
    np.cumsum(counts, out=starts[1:])
    grouped = order.astype(np.int64, copy=False)
    for row in range(n_cells):
        if np.any(owners[grouped[starts[row]:starts[row + 1]]] != row):
            raise ValueError("failed to construct owner face addressing")
    return starts, grouped


def _cache_line_bases(array_lengths: list[int]) -> list[int]:
    """Give each physical coefficient array a disjoint line-ID namespace."""
    bases: list[int] = []
    next_base = 0
    for length in array_lengths:
        bases.append(next_base)
        next_base += (length + 7)//8
    return bases


def _row_locality_records(
    rows: Iterable[tuple[int, list[int], int]],
    row_count: int,
    history_rows: int = 32,
) -> dict[str, np.ndarray]:
    """Measure unique coefficient-line touches using a rolling row window.

    Each tuple is ``(originalCell, coefficientLineIds, rawCoefficientReads)``.
    Array namespaces must already be encoded in each line ID.
    """
    if history_rows < 0:
        raise ValueError("history_rows must be non-negative")
    history: Counter[int] = Counter()
    recent: deque[list[int]] = deque()
    records = {
        "rowId": np.empty(row_count, dtype=np.int32),
        "totalCoeffLines": np.empty(row_count, dtype=np.int32),
        "coldCoeffLines32": np.empty(row_count, dtype=np.int32),
        "coldCoeffFrac32": np.empty(row_count, dtype=np.float64),
        "hotCoeffFrac32": np.empty(row_count, dtype=np.float64),
        "rawCoeffReads": np.empty(row_count, dtype=np.int32),
    }
    seen_rows = 0
    for exec_pos, (row_id, line_ids, raw_reads) in enumerate(rows):
        if exec_pos >= row_count:
            raise ValueError("coefficient row stream exceeded expected size")
        seen_rows += 1
        unique_lines = sorted(set(line_ids))
        cold = sum(1 for line in unique_lines if history[line] == 0)
        total = len(unique_lines)
        cold_fraction = cold/total if total else 0.0
        hot_fraction = 1.0 - cold_fraction if total else 0.0
        records["rowId"][exec_pos] = row_id
        records["totalCoeffLines"][exec_pos] = total
        records["coldCoeffLines32"][exec_pos] = cold
        records["coldCoeffFrac32"][exec_pos] = cold_fraction
        records["hotCoeffFrac32"][exec_pos] = hot_fraction
        records["rawCoeffReads"][exec_pos] = raw_reads
        if history_rows:
            for line in unique_lines:
                history[line] += 1
            recent.append(unique_lines)
            if len(recent) > history_rows:
                expired = recent.popleft()
                for line in expired:
                    history[line] -= 1
                    if history[line] == 0:
                        del history[line]
    if seen_rows != row_count:
        raise ValueError("coefficient row stream ended before expected size")
    return records


def _coefficient_summary(
    records: dict[str, np.ndarray], key: str
) -> dict[str, float]:
    values = records[key].astype(np.float64, copy=False)
    if values.size == 0:
        return {name: 0.0 for name in ("min", "mean", "p50", "p90", "p99", "max")}
    return {
        "min": float(values.min()),
        "mean": float(values.mean(dtype=np.float64)),
        "p50": lower_percentile(values, 0.50),
        "p90": lower_percentile(values, 0.90),
        "p99": lower_percentile(values, 0.99),
        "max": float(values.max()),
    }


def coefficient_locality_records(
    mesh: PolyMeshTopology,
    permutation: IHPermutation,
    kind: str,
) -> tuple[dict[str, np.ndarray], dict[str, object], list[str]]:
    """Build per-row coefficient locality for the native LDU or IH1 smoother."""
    n_cells = mesh.n_cells
    n_faces = mesh.n_internal_faces
    owners = np.frombuffer(mesh.owner, dtype=np.int32, count=n_faces)
    neighbours = np.frombuffer(mesh.neighbour, dtype=np.int32, count=n_faces)
    diag, lower, upper = synthetic_ldu_coefficients(mesh)
    owner_starts, owner_faces = _owner_face_addressing(owners, n_cells)

    row_count = n_cells
    diagnostics: list[str] = []
    if kind == "LDU":
        bases = _cache_line_bases([diag.size, lower.size, upper.size])
        diag_base, lower_base, upper_base = bases
        execution = range(n_cells)
        def ldu_rows() -> Iterable[tuple[int, list[int], int]]:
            for exec_pos, cell in enumerate(execution):
                face_ids = owner_faces[
                    owner_starts[cell]:owner_starts[cell + 1]
                ].tolist()
                line_ids = [diag_base + cell//8]
                line_ids.extend(lower_base + face//8 for face in face_ids)
                line_ids.extend(upper_base + face//8 for face in face_ids)
                yield cell, line_ids, 1 + 2*len(face_ids)
                if exec_pos < 3:
                    diagnostics.append(
                        f"ROW_CHECK variant=LDU execPos={exec_pos} rowId={cell} "
                        f"diagIndex={cell} ownerFaces={face_ids[:12]} "
                        f"lowerLines={[lower_base + face//8 for face in face_ids[:12]]} "
                        f"upperLines={[upper_base + face//8 for face in face_ids[:12]]} "
                        f"diagValue={diag[cell]:.17g} "
                        f"lowerValues={[float(lower[face]) for face in face_ids[:12]]} "
                        f"upperValues={[float(upper[face]) for face in face_ids[:12]]} "
                        f"uniqueLines={len(set(line_ids))} rawCoeffReads={1 + 2*len(face_ids)}"
                    )
        rows = ldu_rows()
        arrays = ["diag", "lower", "upper"]
        lengths = [diag.size, lower.size, upper.size]
    elif kind == "IH1":
        if permutation.n_cells != n_cells:
            raise ValueError("mesh/permutation cell count mismatch")
        # The production smoother reads Matrix::diag_ and the packed
        # incoming|outgoing Matrix::coeffs_. Direct-flat coefficients are
        # consumed by the separate SpMV, not by IH1, and are intentionally
        # not mixed into this per-row smoother metric.
        packed_starts = np.empty(n_cells + 1, dtype=np.int64)
        packed_starts[0] = 0
        incoming_counts = np.bincount(neighbours, minlength=n_cells)
        degree = incoming_counts + np.bincount(owners, minlength=n_cells)
        execution_degree = degree[permutation.new_to_old]
        np.cumsum(execution_degree, out=packed_starts[1:])
        incoming_order = np.argsort(neighbours, kind="stable").astype(
            np.int64, copy=False
        )
        incoming_starts = np.empty(n_cells + 1, dtype=np.int64)
        incoming_starts[0] = 0
        np.cumsum(incoming_counts, out=incoming_starts[1:])
        if packed_starts[-1] != 2*n_faces:
            raise ValueError("packed IH1 coefficients do not cover two face sides")
        packed_coefficients = np.empty(2*n_faces, dtype=np.float64)
        packed_cursor = 0
        for old_cell_value in permutation.new_to_old:
            old_cell = int(old_cell_value)
            for face in incoming_order[
                incoming_starts[old_cell]:incoming_starts[old_cell + 1]
            ]:
                packed_coefficients[packed_cursor] = upper[int(face)]
                packed_cursor += 1
            for face in owner_faces[
                owner_starts[old_cell]:owner_starts[old_cell + 1]
            ]:
                packed_coefficients[packed_cursor] = upper[int(face)]
                packed_cursor += 1
        if packed_cursor != packed_coefficients.size:
            raise ValueError("failed to reproduce packed IH1 coefficients")
        bases = _cache_line_bases([diag.size, 2*n_faces])
        diag_base, coeff_base = bases
        def ih1_rows() -> Iterable[tuple[int, list[int], int]]:
            for exec_pos, old_cell_value in enumerate(permutation.new_to_old):
                old_cell = int(old_cell_value)
                begin = int(packed_starts[exec_pos])
                end = int(packed_starts[exec_pos + 1])
                line_ids = [diag_base + exec_pos//8]
                line_ids.extend(coeff_base + p//8 for p in range(begin, end))
                yield old_cell, line_ids, 1 + end - begin
                if exec_pos < 3:
                    incoming = incoming_order[
                        incoming_starts[old_cell]:incoming_starts[old_cell + 1]
                    ].tolist()
                    outgoing = owner_faces[
                        owner_starts[old_cell]:owner_starts[old_cell + 1]
                    ].tolist()
                    diagnostics.append(
                        f"ROW_CHECK variant=IH1 execPos={exec_pos} rowId={old_cell} "
                        f"diagIndex={exec_pos} packedCoeffRange=[{begin},{end}) "
                        f"incomingFaces={incoming[:12]} outgoingFaces={outgoing[:12]} "
                        f"packedLines={[coeff_base + p//8 for p in range(begin, min(end, begin + 12))]} "
                        f"diagValue={diag[old_cell]:.17g} "
                        f"packedValues={[float(packed_coefficients[p]) for p in range(begin, min(end, begin + 12))]} "
                        f"uniqueLines={len(set(line_ids))} rawCoeffReads={1 + end - begin}"
                    )
        rows = ih1_rows()
        arrays = ["diag", "packedCoeffs"]
        lengths = [diag.size, 2*n_faces]
    else:
        raise ValueError(f"unknown coefficient locality kind: {kind}")

    # Namespaces are disjoint even when arrays have identical local line IDs.
    line_bases = _cache_line_bases(lengths)
    line_spans = [(base, base + (length + 7)//8) for base, length in zip(line_bases, lengths)]
    if any(left[1] > right[0] for left, right in zip(line_spans, line_spans[1:])):
        raise AssertionError("coefficient array cache-line namespaces collide")
    records = _row_locality_records(rows, row_count, 32)
    summary = {
        key: _coefficient_summary(records, key)
        for key in (
            "totalCoeffLines", "coldCoeffLines32", "coldCoeffFrac32",
            "hotCoeffFrac32",
        )
    }
    summary.update({
        "rows": row_count,
        "coefficientArrays": arrays,
        "arrayLengths": dict(zip(arrays, map(int, lengths))),
        "arrayLineBases": dict(zip(arrays, map(int, line_bases))),
        "metric": "coldCoeffFrac32",
        "history": 32,
        "cacheLineBytes": 64,
        "normalization": "fixed [0,1]",
    })
    return records, summary, diagnostics


def write_coefficient_locality(
    output_dir: Path,
    name: str,
    mesh: PolyMeshTopology,
    permutation: IHPermutation,
    width: int,
) -> dict[str, dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, dict[str, object]] = {}
    for kind in ("LDU", "IH1"):
        records, summary, diagnostics = coefficient_locality_records(
            mesh, permutation, kind
        )
        variant_name = "LDU" if kind == "LDU" else permutation.variant
        prefix = (
            f"{safe_name(name)}_L{permutation.level}_"
            f"{safe_name(variant_name)}_coeff_cold32"
        )
        csv_path = output_dir/f"{prefix}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow((
                "execPos", "rowId", "variant", "totalCoeffLines",
                "coldCoeffLines32", "coldCoeffFrac32", "hotCoeffFrac32",
            ))
            for exec_pos in range(summary["rows"]):
                writer.writerow((
                    exec_pos, int(records["rowId"][exec_pos]), variant_name,
                    int(records["totalCoeffLines"][exec_pos]),
                    int(records["coldCoeffLines32"][exec_pos]),
                    f'{records["coldCoeffFrac32"][exec_pos]:.17g}',
                    f'{records["hotCoeffFrac32"][exec_pos]:.17g}',
                ))
        image_path = output_dir/f"{prefix}.png"
        values = records["coldCoeffFrac32"]
        save_scalar_execution_raster(image_path, values, width, 0.0, 1.0)
        print(
            f"COEFFICIENT_LOCALITY variant={kind} metric=coldCoeffFrac32 "
            "history=32 executed rows cacheLine=64 B normalization=fixed [0,1] "
            f"arrays={','.join(summary['coefficientArrays'])}"
        )
        for key in (
            "totalCoeffLines", "coldCoeffLines32", "coldCoeffFrac32",
            "hotCoeffFrac32",
        ):
            print(f"COEFF_STATS variant={kind} field={key} "
                  + json.dumps(summary[key], sort_keys=True))
        print("COEFF_ARRAY_LAYOUT " + json.dumps({
            "variant": kind,
            "lengths": summary["arrayLengths"],
            "lineBases": summary["arrayLineBases"],
            "namespacesDisjoint": True,
        }, sort_keys=True))
        for line in diagnostics:
            print(line)
        print(f"COEFFICIENT_CSV {csv_path}")
        print(f"COEFFICIENT_PNG {image_path}")
        result[kind] = summary
    return result


def save_projection_triptych(
    path: Path,
    centres: np.ndarray,
    values: np.ndarray,
    threshold: float,
    panel_size: int = 900,
    margin: int = 18,
) -> None:
    brightness = log_brightness(values, threshold)
    projections = ((0, 1, "XY"), (0, 2, "XZ"), (1, 2, "YZ"))
    panels: list[Image.Image] = []
    for first, second, label in projections:
        x, y, _ = projection_coordinates(
            centres, (first, second), panel_size, margin
        )
        panel = np.zeros((panel_size, panel_size), dtype=np.uint8)
        np.maximum.at(panel, (y, x), brightness)
        image = Image.fromarray(panel, mode="L").convert("RGB")

        # Add labels and axes last, after all cell points have been rasterized.
        draw = ImageDraw.Draw(image)
        light_green = (144, 238, 144)
        cyan = (0, 220, 255)
        draw.text((6, 5), label, fill=light_green, stroke_width=1,
                  stroke_fill=(0, 0, 0))
        origin_x = margin + 10
        origin_y = panel_size - margin - 10
        axis_length = 54
        draw.line((origin_x, origin_y, origin_x + axis_length, origin_y),
                  fill=cyan, width=2)
        draw.line((origin_x, origin_y, origin_x, origin_y - axis_length),
                  fill=cyan, width=2)
        draw.polygon(
            [(origin_x + axis_length, origin_y),
             (origin_x + axis_length - 7, origin_y - 4),
             (origin_x + axis_length - 7, origin_y + 4)], fill=cyan
        )
        draw.polygon(
            [(origin_x, origin_y - axis_length),
             (origin_x - 4, origin_y - axis_length + 7),
             (origin_x + 4, origin_y - axis_length + 7)], fill=cyan
        )
        draw.text((origin_x + axis_length + 3, origin_y - 7), "XYZ"[first],
                  fill=light_green, stroke_width=1, stroke_fill=(0, 0, 0))
        draw.text((origin_x - 4, origin_y - axis_length - 15), "XYZ"[second],
                  fill=light_green, stroke_width=1, stroke_fill=(0, 0, 0))
        panels.append(image)
    canvas = Image.new("RGB", (panel_size*len(panels), panel_size))
    for index, panel in enumerate(panels):
        canvas.paste(panel, (index*panel_size, 0))
    canvas.save(path)


def transition_statistics(
    permutation: IHPermutation,
) -> dict[str, object]:
    jumps = execution_row_jumps(permutation.new_to_old)
    boundaries = np.zeros(jumps.size, dtype=bool)
    boundaries[permutation.level_starts[:-1]] = True
    transition = np.arange(jumps.size) > 0
    boundary_values = jumps[transition & boundaries]
    intra_values = jumps[transition & ~boundaries]
    total = float(jumps.sum(dtype=np.float64))
    return {
        "all": {
            **percentile_summary(jumps),
            "totalMagnitude": total,
        },
        "intraChunk": {
            "count": int(intra_values.size),
            **percentile_summary(intra_values),
        },
        "chunkBoundary": {
            "count": int(boundary_values.size),
            **percentile_summary(boundary_values),
        },
        "chunkBoundaryMagnitudeFraction": (
            float(boundary_values.sum(dtype=np.float64))/total
            if total else 0.0
        ),
    }


def chunk_size_statistics(level_starts: np.ndarray) -> dict[str, float | int]:
    sizes = np.diff(level_starts.astype(np.int64, copy=False))
    if sizes.size == 0:
        return {"count": 0, "min": 0, "max": 0, "mean": 0.0,
                "p50": 0.0, "p90": 0.0}
    return {
        "count": int(sizes.size),
        "min": int(sizes.min()),
        "max": int(sizes.max()),
        "mean": float(sizes.mean()),
        "p50": float(np.percentile(sizes, 50, method="lower")),
        "p90": float(np.percentile(sizes, 90, method="lower")),
    }


def aligned_boundary_profile(
    permutation: np.ndarray,
    reference_boundaries: np.ndarray,
    radius: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average row jump at offsets around fixed reference boundaries."""
    if radius < 0:
        raise ValueError("boundary profile radius must be non-negative")
    jumps = execution_row_jumps(permutation)
    offsets = np.arange(-radius, radius + 1, dtype=np.int64)
    sums = np.zeros(offsets.size, dtype=np.float64)
    counts = np.zeros(offsets.size, dtype=np.int64)
    for boundary in np.asarray(reference_boundaries, dtype=np.int64):
        positions = boundary + offsets
        valid = (positions >= 0) & (positions < jumps.size)
        sums[valid] += jumps[positions[valid]]
        counts[valid] += 1
    means = np.divide(
        sums,
        counts,
        out=np.zeros_like(sums),
        where=counts != 0,
    )
    return offsets, means, counts


def build_case(
    name: str,
    mesh_path: Path,
    permutation_path: Path | None,
    centres_path: Path,
) -> CaseData:
    mesh = read_poly_mesh(mesh_path)
    is_original = permutation_path is None
    if is_original:
        identity = np.arange(mesh.n_cells, dtype="<i4")
        permutation = IHPermutation(
            path=Path("<identity>"),
            variant="Original",
            level=0,
            level_starts=np.array([0, mesh.n_cells], dtype="<i4"),
            new_to_old=identity,
            old_to_new=identity.copy(),
        )
    else:
        permutation = read_ih_permutation(permutation_path)
    if permutation.level_starts is None:
        raise ValueError(f"{permutation_path} is v1 and lacks levelStarts")
    if permutation.n_cells != mesh.n_cells:
        raise ValueError("mesh/permutation cell count mismatch")
    centres = read_cell_centres(centres_path)
    if centres.shape != (mesh.n_cells, 3):
        raise ValueError("mesh/centroid cell count mismatch")

    row_jump = execution_row_jumps(permutation.new_to_old)
    if is_original:
        boundary = np.zeros(mesh.n_cells, dtype=np.float64)
        boundary_jump = np.zeros(mesh.n_cells, dtype=np.float64)
    else:
        row_jump, boundary, boundary_jump = chunk_boundary_fields(
            permutation.new_to_old, permutation.level_starts
        )
    psi_mean, psi_p90, psi_max, reads = psi_jump_fields(mesh, permutation)
    fields = LocalityFields(
        row_jump, boundary, boundary_jump, psi_mean, psi_p90, psi_max
    )
    transitions = transition_statistics(permutation)
    log_row = np.log1p(row_jump)
    log_psi = np.log1p(psi_p90)
    locality_correlation = float(np.corrcoef(log_row, log_psi)[0, 1])
    row_top = row_jump >= normalization_threshold(row_jump)
    psi_top = psi_p90 >= normalization_threshold(psi_p90)
    top_intersection = int(np.count_nonzero(row_top & psi_top))
    top_psi_count = int(np.count_nonzero(psi_top))
    statistics: dict[str, object] = {
        "mesh": name,
        "cells": mesh.n_cells,
        "internalFaces": mesh.n_internal_faces,
        "chunks": 0 if is_original else int(permutation.level_starts.size - 1),
        "chunkSize": (
            {"count": 0, "min": 0, "max": 0, "mean": 0.0,
             "p50": 0.0, "p90": 0.0}
            if is_original else chunk_size_statistics(permutation.level_starts)
        ),
        "rowPrevJump": transitions["all"],
        "intraChunk": transitions["intraChunk"],
        "chunkBoundary": transitions["chunkBoundary"],
        "chunkBoundaryMagnitudeFraction": transitions[
            "chunkBoundaryMagnitudeFraction"
        ],
        "psiReads": reads,
        "psiJumpMean": percentile_summary(psi_mean),
        "psiJumpP90": percentile_summary(psi_p90),
        "psiJumpMax": percentile_summary(psi_max),
        "logRowPsiP90Correlation": locality_correlation,
        "psiTop1AlsoRowTop1Fraction": (
            top_intersection/top_psi_count if top_psi_count else 0.0
        ),
    }
    return CaseData(
        name, mesh, permutation, centres, fields, statistics, is_original
    )


def parse_named(values: list[str], option: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"{option} requires NAME=PATH")
        name, path = value.split("=", 1)
        if name in result:
            raise SystemExit(f"duplicate {option} name: {name}")
        result[name] = Path(path)
    return result


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument(
        "--permutation", action="append", default=[], metavar="NAME=FILE"
    )
    parser.add_argument(
        "--centroids", action="append", default=[], metavar="NAME=FILE"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raster-width", type=int, default=2048)
    parser.add_argument(
        "--normalization", choices=("local", "shared"), default="local"
    )
    parser.add_argument("--level-markers", action="store_true")
    parser.add_argument(
        "--include-original", action="store_true",
        help=(
            "include identity-order baseline for shared normalization; "
            "identity execution rasters are never written"
        ),
    )
    parser.add_argument(
        "--coefficient-locality",
        action="store_true",
        help="write LDU and IH1 coefficient cold-line rasters and per-row CSVs",
    )
    parser.add_argument(
        "--execution-only",
        action="store_true",
        help="write execution rasters but skip physical projection PNGs",
    )
    parser.add_argument(
        "--boundary-reference",
        help="case NAME whose chunk boundaries align all execution profiles",
    )
    parser.add_argument("--boundary-profile-radius", type=int, default=256)
    arguments = parser.parse_args()

    meshes = parse_named(arguments.mesh, "--mesh")
    permutations = parse_named(arguments.permutation, "--permutation")
    centroids = parse_named(arguments.centroids, "--centroids")
    if not meshes or meshes.keys() != permutations.keys() or meshes.keys() != centroids.keys():
        raise SystemExit("--mesh, --permutation and --centroids names must match")
    if arguments.raster_width < 1:
        raise SystemExit("--raster-width must be positive")
    if arguments.boundary_profile_radius < 0:
        raise SystemExit("--boundary-profile-radius must be non-negative")

    cases = []
    if arguments.include_original:
        cases.extend(
            build_case(
                f"{name}_original", meshes[name], None, centroids[name]
            )
            for name in meshes
        )
    cases.extend(
        build_case(name, meshes[name], permutations[name], centroids[name])
        for name in meshes
    )
    reference = None
    if arguments.boundary_reference:
        reference = next(
            (case for case in cases if case.name == arguments.boundary_reference),
            None,
        )
        if reference is None:
            raise SystemExit(
                f"unknown --boundary-reference: {arguments.boundary_reference}"
            )
        large_jump_threshold = float(
            reference.statistics["rowPrevJump"]["p99"]
        )
        for case in cases:
            jumps = execution_row_jumps(case.permutation.new_to_old)
            case.statistics["largeJumpThreshold"] = large_jump_threshold
            case.statistics["largeJumpCount"] = int(
                np.count_nonzero(jumps >= large_jump_threshold)
            )
    field_names = {
        "chunkBoundary": "chunk_boundary",
        "psiP90": "psi_jump_p90",
    }
    thresholds: dict[tuple[str, str], float] = {}
    for output_name, attribute in field_names.items():
        if arguments.normalization == "shared":
            combined = np.concatenate(
                [getattr(case.fields, attribute) for case in cases]
            )
            threshold = normalization_threshold(combined)
            del combined
            for case in cases:
                thresholds[(case.name, output_name)] = threshold
        else:
            for case in cases:
                thresholds[(case.name, output_name)] = normalization_threshold(
                    getattr(case.fields, attribute)
                )
    row_threshold = normalization_threshold(
        np.concatenate([case.fields.row_prev_jump for case in cases])
        if arguments.normalization == "shared"
        else cases[0].fields.row_prev_jump
    )
    if arguments.normalization == "local":
        row_thresholds = {
            case.name: normalization_threshold(case.fields.row_prev_jump)
            for case in cases
        }
    else:
        row_thresholds = {case.name: row_threshold for case in cases}

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        # Identity row jumps are almost constant (=1) and carry no useful
        # information. Keep the identity case available for the existing
        # shared normalization semantics, but never emit Original_execution.
        if case.is_original:
            continue
        prefix = (
            f"{safe_name(case.name)}_L{case.permutation.level}_"
            f"{safe_name(case.permutation.variant)}"
        )
        execution_path = arguments.output_dir/f"{prefix}_execution.png"
        save_execution_raster(
            execution_path,
            case.permutation,
            arguments.raster_width,
            row_thresholds[case.name],
            arguments.level_markers,
        )
        print(f"PNG {execution_path}")
        if not arguments.execution_only:
            for output_name, attribute in field_names.items():
                path = arguments.output_dir/f"{prefix}_mesh_{output_name}.png"
                save_projection_triptych(
                    path,
                    case.centres,
                    getattr(case.fields, attribute),
                    thresholds[(case.name, output_name)],
                )
                print(f"PNG {path}")
        print("LOCALITY_STATS " + json.dumps(case.statistics, sort_keys=True))
        if arguments.coefficient_locality:
            write_coefficient_locality(
                arguments.output_dir,
                case.name,
                case.mesh,
                case.permutation,
                arguments.raster_width,
            )

    if arguments.boundary_reference:
        assert reference is not None
        reference_boundaries = reference.permutation.level_starts[1:-1]
        profiles = {
            case.name: aligned_boundary_profile(
                case.permutation.new_to_old,
                reference_boundaries,
                arguments.boundary_profile_radius,
            )
            for case in cases
        }
        profile_path = arguments.output_dir / (
            f"{safe_name(reference.name)}_aligned_boundary_profile.csv"
        )
        offsets = profiles[reference.name][0]
        with profile_path.open("w", encoding="utf-8") as stream:
            stream.write("offset," + ",".join(case.name for case in cases) + "\n")
            for index, offset in enumerate(offsets):
                values = ",".join(
                    f"{profiles[case.name][1][index]:.17g}" for case in cases
                )
                stream.write(f"{int(offset)},{values}\n")
        print(f"BOUNDARY_PROFILE {profile_path}")

    print()
    print(
        "| Mesh | Cells | Faces | Chunks | row P50 | row P90 | row P99 | "
        "boundary | boundary total Δ | psi reads | psiP90 P90 |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for case in cases:
        item = case.statistics
        row = item["rowPrevJump"]
        print(
            f"| {case.name} | {item['cells']} | {item['internalFaces']} | "
            f"{item['chunks']} | {row['p50']:.0f} | {row['p90']:.0f} | "
            f"{row['p99']:.0f} | {item['chunkBoundary']['count']} | "
            f"{100*item['chunkBoundaryMagnitudeFraction']:.3f}% | "
            f"{item['psiReads']} | {item['psiJumpP90']['p90']:.0f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
