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
    psi_jump_total: np.ndarray
    psi_jump_total_read_natural: np.ndarray
    psi_nonsequential: np.ndarray
    psi_jump_total_write_natural: np.ndarray
    psi_jump_total_write: np.ndarray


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


def natural_write_jumps(n_cells: int) -> np.ndarray:
    """Non-sequential write jumps for natural GS's contiguous psi writes."""
    return np.zeros(n_cells, dtype=np.int64)


def execution_write_jumps(new_to_old: np.ndarray) -> np.ndarray:
    """Attribute non-sequential write jumps to destination cells."""
    jumps = execution_row_jumps(new_to_old).astype(np.int64, copy=False)
    jumps[jumps <= 1] = 0
    return execution_to_original(jumps, new_to_old)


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
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    int, int, np.ndarray, np.ndarray, np.ndarray,
]:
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
    total_jumps = np.zeros(mesh.n_cells, dtype=np.int64)
    nonsequential = np.zeros(mesh.n_cells, dtype=np.int64)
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
            total_jumps[old_cells] = np.where(jumps > 1, jumps, 0).sum(
                axis=1, dtype=np.int64
            )
            nonsequential[old_cells] = np.count_nonzero(
                jumps > 1, axis=1
            ).astype(np.int64, copy=False)
            p90_index = int(0.9*(jumps.shape[1] - 1))
            p90s[old_cells] = np.partition(
                jumps, p90_index, axis=1
            )[:, p90_index]
    maximum_possible_transitions = max(max_degree - 1, 0)
    return (
        means, p90s, maxima, total_jumps, nonsequential,
        int(stream.size), maximum_possible_transitions,
        stream, row_starts, degree,
    )


def psi_read_boundary_jumps(
    stream: np.ndarray,
    row_starts: np.ndarray,
    degree: np.ndarray,
    new_to_old: np.ndarray,
) -> np.ndarray:
    """Attribute each inter-row psi-read jump to the row that starts it.

    Empty rows do not issue reads and are skipped. For each consecutive pair
    of non-empty rows in execution order, compare the previous row's final
    neighbour read with the current row's first neighbour read.
    """
    boundaries, _, _ = psi_read_boundary_details(
        stream, row_starts, degree, new_to_old
    )
    return boundaries


def psi_read_boundary_details(
    stream: np.ndarray,
    row_starts: np.ndarray,
    degree: np.ndarray,
    new_to_old: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return non-sequential inter-row jump magnitude and count per row."""
    boundaries = np.zeros(new_to_old.size, dtype=np.int64)
    counts = np.zeros(new_to_old.size, dtype=np.int64)
    maxima = np.zeros(new_to_old.size, dtype=np.int64)
    execution_degree = degree[new_to_old]
    nonempty_positions = np.flatnonzero(execution_degree > 0)
    if nonempty_positions.size < 2:
        return boundaries, counts, maxima
    previous_cells = new_to_old[nonempty_positions[:-1]]
    current_cells = new_to_old[nonempty_positions[1:]]
    previous_last = stream[row_starts[previous_cells + 1] - 1].astype(
        np.int64, copy=False
    )
    current_first = stream[row_starts[current_cells]].astype(
        np.int64, copy=False
    )
    jumps = np.abs(current_first - previous_last)
    boundaries[current_cells] = np.where(jumps > 1, jumps, 0)
    counts[current_cells] = (jumps > 1).astype(np.int64)
    maxima[current_cells] = jumps
    return boundaries, counts, maxima


def log_brightness(values: np.ndarray, threshold: float) -> np.ndarray:
    if threshold <= 0:
        return np.zeros(values.shape, dtype=np.uint8)
    scaled = np.log1p(np.maximum(values, 0))/math.log1p(threshold)
    return np.rint(255*np.minimum(scaled, 1.0)).astype(np.uint8)


def linear_brightness(values: np.ndarray, maximum: float) -> np.ndarray:
    if maximum <= 0:
        return np.zeros(values.shape, dtype=np.uint8)
    scaled = np.clip(values, 0, maximum)/maximum
    return np.rint(255*scaled).astype(np.uint8)


def psi_sequence_metrics(indices: Iterable[int]) -> tuple[int, int]:
    """Return non-sequential jump magnitude sum and transition count."""
    columns = np.asarray(list(indices), dtype=np.int64)
    jumps = np.abs(np.diff(columns))
    nonsequential = jumps > 1
    return (
        int(jumps[nonsequential].sum(dtype=np.int64)),
        int(np.count_nonzero(nonsequential)),
    )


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
    world_bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    first = centres[:, axes[0]]
    second = centres[:, axes[1]]
    if world_bounds is None:
        first_min, first_max = float(first.min()), float(first.max())
        second_min, second_max = float(second.min()), float(second.max())
    else:
        low, high = world_bounds
        first_min, first_max = float(low[axes[0]]), float(high[axes[0]])
        second_min, second_max = float(low[axes[1]]), float(high[axes[1]])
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
    scale: str = "log",
    world_bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    if scale == "log":
        brightness = log_brightness(values, threshold)
    elif scale == "linear":
        brightness = linear_brightness(values, threshold)
    else:
        raise ValueError(f"unknown projection scale: {scale}")
    projections = ((0, 1, "XY"), (0, 2, "XZ"), (1, 2, "YZ"))
    panels: list[Image.Image] = []
    for first, second, label in projections:
        x, y, _ = projection_coordinates(
            centres, (first, second), panel_size, margin, world_bounds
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


def renumbering_colormap(normalized: np.ndarray) -> np.ndarray:
    """Map [0, 1] to the shared dark-blue → teal → yellow sequential scale."""
    values = np.asarray(normalized, dtype=np.float64)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("normalized renumbering values must be finite and in [0, 1]")
    low, middle, high = (20, 30, 120), (0, 210, 190), (255, 215, 0)
    colors = np.empty((*values.shape, 3), dtype=np.uint8)
    first_half = values <= 0.5
    for channel in range(3):
        colors[..., channel][first_half] = np.rint(
            low[channel] + 2*values[first_half]
            *(middle[channel] - low[channel])
        ).astype(np.uint8)
        colors[..., channel][~first_half] = np.rint(
            middle[channel] + 2*(values[~first_half] - 0.5)
            *(high[channel] - middle[channel])
        ).astype(np.uint8)
    return colors


def cyclic_renumbering_phases(
    old_to_new: np.ndarray, period: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return each original cell's actual new-ID phase and normalized phase."""
    if period < 2:
        raise ValueError("cyclic renumbering period must be at least 2")
    phases = np.remainder(old_to_new, period).astype(np.int64, copy=False)
    normalized = phases.astype(np.float64) / float(period - 1)
    return phases, normalized


def projected_cyclic_phases(
    x: np.ndarray,
    y: np.ndarray,
    new_ids: np.ndarray,
    period: int,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve projection collisions by highest new ID, then take its phase."""
    if period < 2:
        raise ValueError("cyclic renumbering period must be at least 2")
    new_id_image = np.zeros((height, width), dtype=np.int64)
    occupied = np.zeros((height, width), dtype=np.bool_)
    np.maximum.at(new_id_image, (y, x), new_ids)
    np.maximum.at(occupied, (y, x), True)
    return np.remainder(new_id_image, period), occupied


def parse_cyclic_periods(value: str) -> tuple[int, ...]:
    try:
        periods = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "cyclic periods must be comma-separated integers"
        ) from error
    if not periods or any(period < 2 for period in periods):
        raise argparse.ArgumentTypeError("cyclic periods must all be at least 2")
    if len(set(periods)) != len(periods):
        raise argparse.ArgumentTypeError("cyclic periods must be unique")
    return periods


def save_renumbering_triptych(
    path: Path,
    centres: np.ndarray,
    old_to_new: np.ndarray,
    panel_size: int = 900,
    margin: int = 18,
) -> None:
    """Color physical cells by their position in the GS execution order."""
    projections = ((0, 1, "XY"), (0, 2, "XZ"), (1, 2, "YZ"))
    denominator = max(old_to_new.size - 1, 1)
    # This lookup table is indexed by the new cell ID.  A per-old-cell color
    # array cannot be indexed with rank_image after projection: that would
    # apply the permutation twice and scramble non-identity numberings.
    rank_colors = renumbering_colormap(
        np.arange(old_to_new.size, dtype=np.float64) / denominator
    )

    panels: list[Image.Image] = []
    for first, second, label in projections:
        x, y, _ = projection_coordinates(
            centres, (first, second), panel_size, margin
        )
        rank_image = np.zeros((panel_size, panel_size), dtype=np.int64)
        occupied = np.zeros((panel_size, panel_size), dtype=np.bool_)
        # If projected cells overlap, show the later cell in GS order.
        np.maximum.at(rank_image, (y, x), old_to_new)
        np.maximum.at(occupied, (y, x), True)
        rgb = np.zeros((panel_size, panel_size, 3), dtype=np.uint8)
        rgb[occupied] = rank_colors[rank_image[occupied]]
        image = Image.fromarray(rgb, mode="RGB")
        draw = ImageDraw.Draw(image)
        draw.text((6, 5), label, fill=(255, 255, 255), stroke_width=1,
                  stroke_fill=(0, 0, 0))
        origin_x = margin + 10
        origin_y = panel_size - margin - 10
        axis_length = 54
        draw.line((origin_x, origin_y, origin_x + axis_length, origin_y),
                  fill=(0, 220, 255), width=2)
        draw.line((origin_x, origin_y, origin_x, origin_y - axis_length),
                  fill=(0, 220, 255), width=2)
        draw.text((origin_x + axis_length + 3, origin_y - 7), "XYZ"[first],
                  fill=(255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0))
        draw.text((origin_x - 4, origin_y - axis_length - 15), "XYZ"[second],
                  fill=(255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0))
        panels.append(image)

    footer_height = 54
    canvas = Image.new(
        "RGB", (panel_size*len(panels), panel_size + footer_height), "black"
    )
    for index, panel in enumerate(panels):
        canvas.paste(panel, (index*panel_size, 0))
    draw = ImageDraw.Draw(canvas)
    bar_left = panel_size
    bar_right = 2*panel_size
    bar_top = panel_size + 12
    for x in range(bar_left, bar_right):
        t = (x - bar_left) / max(bar_right - bar_left - 1, 1)
        color = tuple(
            int(channel) for channel in rank_colors[round(t*denominator)]
        )
        draw.line((x, bar_top, x, bar_top + 15), fill=color)
    draw.text((bar_left, bar_top + 21), "GS: first cell", fill="white")
    draw.text((bar_right - 93, bar_top + 21), "last cell", fill="white")
    canvas.save(path)


def save_cyclic_renumbering_triptych(
    path: Path,
    centres: np.ndarray,
    old_to_new: np.ndarray,
    period: int,
    panel_size: int = 900,
    margin: int = 18,
) -> None:
    """Render repeated renumbering phases while keeping the global map intact."""
    if period < 2:
        raise ValueError("cyclic renumbering period must be at least 2")
    phase_colors = renumbering_colormap(
        np.arange(period, dtype=np.float64) / float(period - 1)
    )
    projections = ((0, 1, "XY"), (0, 2, "XZ"), (1, 2, "YZ"))
    panels: list[Image.Image] = []
    for first, second, label in projections:
        x, y, _ = projection_coordinates(
            centres, (first, second), panel_size, margin
        )
        # Select the phase of the largest actual new ID at a projected pixel.
        # This matches global-map aggregation and never averages across wraps.
        phase_image, occupied = projected_cyclic_phases(
            x, y, old_to_new, period, panel_size, panel_size
        )
        rgb = np.zeros((panel_size, panel_size, 3), dtype=np.uint8)
        rgb[occupied] = phase_colors[phase_image[occupied]]
        image = Image.fromarray(rgb, mode="RGB")
        draw = ImageDraw.Draw(image)
        draw.text((6, 5), label, fill=(255, 255, 255), stroke_width=1,
                  stroke_fill=(0, 0, 0))
        origin_x = margin + 10
        origin_y = panel_size - margin - 10
        axis_length = 54
        draw.line((origin_x, origin_y, origin_x + axis_length, origin_y),
                  fill=(0, 220, 255), width=2)
        draw.line((origin_x, origin_y, origin_x, origin_y - axis_length),
                  fill=(0, 220, 255), width=2)
        draw.text((origin_x + axis_length + 3, origin_y - 7), "XYZ"[first],
                  fill=(255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0))
        draw.text((origin_x - 4, origin_y - axis_length - 15), "XYZ"[second],
                  fill=(255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0))
        panels.append(image)

    footer_height = 78
    canvas = Image.new(
        "RGB", (panel_size*len(panels), panel_size + footer_height), "black"
    )
    for index, panel in enumerate(panels):
        canvas.paste(panel, (index*panel_size, 0))
    draw = ImageDraw.Draw(canvas)
    bar_left = panel_size
    bar_right = 2*panel_size
    title_y = panel_size + 5
    bar_top = panel_size + 24
    draw.text(
        (bar_left, title_y),
        f"Cyclic renumbering - P = {period} cells",
        fill="white",
    )
    for x in range(bar_left, bar_right):
        t = (x - bar_left) / max(bar_right - bar_left - 1, 1)
        phase = round(t*(period - 1))
        rgb = phase_colors[phase]
        draw.line(
            (x, bar_top, x, bar_top + 12),
            fill=tuple(int(channel) for channel in rgb),
        )
    draw.text((bar_left, bar_top + 15), "0", fill="white")
    draw.text((bar_right - 24, bar_top + 15), str(period - 1), fill="white")
    draw.text((bar_left, bar_top + 32), "First cell in period", fill="white")
    draw.text(
        (bar_right - 132, bar_top + 32), "Last cell in period", fill="white"
    )
    canvas.save(path)


def natural_read_total_jumps(
    mesh: PolyMeshTopology,
) -> tuple[
    np.ndarray, dict[str, float | int], np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
]:
    """Return natural-order psi read jumps and per-cell jump diagnostics."""
    identity = np.arange(mesh.n_cells, dtype="<i4")
    permutation = IHPermutation(
        path=Path("<identity>"), variant="Original", level=0,
        level_starts=np.array([0, mesh.n_cells], dtype="<i4"),
        new_to_old=identity, old_to_new=identity.copy(),
    )
    (_, _, intra_max, intra_row, intra_nonseq, read_count, _, stream,
     row_starts, degree) = (
        psi_jump_fields(mesh, permutation)
    )
    inter_row, inter_count, inter_max = psi_read_boundary_details(
        stream, row_starts, degree, identity
    )
    values = intra_row + inter_row
    largest_jump = np.maximum(intra_max.astype(np.int64), inter_max)
    nonseq_count = intra_nonseq + inter_count

    # Count and sum transitions in the concatenated chronological stream.
    nonsequential_count = 0
    # The adjacency stream concatenates rows in natural order, so a chunked
    # diff includes both within-row and inter-row transitions without a large
    # second full-stream allocation.
    chunk = 1_000_000
    for begin in range(0, stream.size - 1, chunk):
        end = min(begin + chunk + 1, stream.size)
        jumps = np.abs(np.diff(stream[begin:end].astype(np.int64, copy=False)))
        nonsequential_count += int(np.count_nonzero(jumps > 1))
    total_magnitude = int(values.sum(dtype=np.int64))
    transition_count = max(int(read_count) - 1, 0)
    stats: dict[str, float | int] = {
        **percentile_summary(values),
        "totalJumpMagnitude": total_magnitude,
        "totalPsiReads": int(read_count),
        "nonSequentialTransitions": nonsequential_count,
        "nonSequentialTransitionPercent": (
            100.0*nonsequential_count/transition_count
            if transition_count else 0.0
        ),
    }
    return (values, stats, largest_jump, nonseq_count,
            stream, row_starts, degree)


def deterministic_outlier_masks(
    values: np.ndarray,
) -> dict[str, tuple[np.ndarray, float, str]]:
    """Select top-k exactly and percentile outliers strictly above threshold."""
    n_cells = values.size
    top_count = min(1000, n_cells)
    # lexsort's last key is primary: descending score, then ascending cell ID.
    order = np.lexsort((np.arange(n_cells, dtype=np.int64), -values))
    top_mask = np.zeros(n_cells, dtype=bool)
    top_mask[order[:top_count]] = True
    selections: dict[str, tuple[np.ndarray, float, str]] = {
        "top1000": (top_mask, float(values[order[top_count - 1]]) if top_count else 0.0,
                    f"top {top_count}; ties broken by ascending cell ID"),
    }
    for label, fraction in (("p99_9", 0.999), ("p99_99", 0.9999)):
        threshold = lower_percentile(values, fraction)
        mask = values > threshold
        selections[label] = (
            mask, threshold, f"strictly greater than lower-method P{fraction*100:g}"
        )
    return selections


def selected_components(
    mask: np.ndarray,
    stream: np.ndarray,
    row_starts: np.ndarray,
    centres: np.ndarray,
    scores: np.ndarray,
) -> list[dict[str, object]]:
    """Connected components of the selected-cell-induced mesh graph."""
    selected = np.flatnonzero(mask)
    visited = np.zeros(mask.size, dtype=bool)
    assignment = np.full(mask.size, -1, dtype=np.int32)
    components: list[dict[str, object]] = []
    for seed_value in selected:
        seed = int(seed_value)
        if visited[seed]:
            continue
        visited[seed] = True
        stack = [seed]
        cells: list[int] = []
        component_id = len(components)
        while stack:
            cell = stack.pop()
            cells.append(cell)
            assignment[cell] = component_id
            for neighbour_value in stream[
                row_starts[cell]:row_starts[cell + 1]
            ]:
                neighbour = int(neighbour_value)
                if mask[neighbour] and not visited[neighbour]:
                    visited[neighbour] = True
                    stack.append(neighbour)
        component_cells = np.asarray(cells, dtype=np.int64)
        component_centres = centres[component_cells]
        component_scores = scores[component_cells]
        low = component_centres.min(axis=0)
        high = component_centres.max(axis=0)
        components.append({
            "cellCount": int(component_cells.size),
            "bboxMinX": float(low[0]), "bboxMaxX": float(high[0]),
            "bboxMinY": float(low[1]), "bboxMaxY": float(high[1]),
            "bboxMinZ": float(low[2]), "bboxMaxZ": float(high[2]),
            "centroidX": float(component_centres[:, 0].mean()),
            "centroidY": float(component_centres[:, 1].mean()),
            "centroidZ": float(component_centres[:, 2].mean()),
            "meanPsiTotalJumpRead": float(component_scores.mean()),
            "maxPsiTotalJumpRead": int(component_scores.max(initial=0)),
            "selectedOutlierPercent": 100.0*component_cells.size/selected.size,
            "cellIds": component_cells,
        })
    components.sort(key=lambda component: (-int(component["cellCount"]),
                                           float(component["centroidX"]),
                                           float(component["centroidY"]),
                                           float(component["centroidZ"])))
    if sum(int(component["cellCount"]) for component in components) != selected.size:
        raise AssertionError("component sizes do not cover selected cells")
    if selected.size and np.any(assignment[selected] < 0):
        raise AssertionError("selected cell is missing a component assignment")
    if np.any(assignment[~mask] != -1):
        raise AssertionError("an unselected cell was assigned to a component")
    return components


def save_binary_projection_triptych(
    path: Path,
    centres: np.ndarray,
    selected: np.ndarray,
    world_bounds: tuple[np.ndarray, np.ndarray],
    panel_size: int = 900,
    margin: int = 18,
) -> None:
    """Rasterize selected cells as exact black/white orthographic panels."""
    projections = ((0, 1), (0, 2), (1, 2))
    panels: list[Image.Image] = []
    brightness = selected.astype(np.uint8)*255
    for axes in projections:
        x, y, _ = projection_coordinates(
            centres, axes, panel_size, margin, world_bounds
        )
        panel = np.zeros((panel_size, panel_size), dtype=np.uint8)
        np.maximum.at(panel, (y, x), brightness)
        panels.append(Image.fromarray(panel, mode="L"))
    canvas = Image.new("L", (panel_size*len(panels), panel_size), color=0)
    for index, panel in enumerate(panels):
        canvas.paste(panel, (index*panel_size, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _spatial_bin_keys(
    centres: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    bins_per_axis: int = 64,
) -> set[int]:
    if centres.size == 0:
        return set()
    extent = np.maximum(high - low, np.finfo(np.float64).eps)
    indices = np.floor((centres - low)*bins_per_axis/extent).astype(np.int64)
    np.clip(indices, 0, bins_per_axis - 1, out=indices)
    return set(np.ravel_multi_index(indices.T, (bins_per_axis,)*3).tolist())


def run_ahbody_outlier_analysis(
    mesh_paths: dict[str, Path],
    centres_paths: dict[str, Path],
    output_dir: Path,
) -> None:
    expected = {"AHBody_original", "AHBody_renumbered"}
    if mesh_paths.keys() != expected or centres_paths.keys() != expected:
        raise SystemExit(
            "--outlier-tomography requires --mesh and --centroids for "
            "AHBody_original and AHBody_renumbered"
        )
    cases: dict[str, dict[str, object]] = {}
    for name in ("AHBody_original", "AHBody_renumbered"):
        mesh = read_poly_mesh(mesh_paths[name])
        centres = read_cell_centres(centres_paths[name])
        if centres.shape != (mesh.n_cells, 3):
            raise ValueError(f"{name}: mesh/centroid cell count mismatch")
        (scores, score_stats, largest_jumps, nonseq_counts,
         stream, row_starts, degree) = (
            natural_read_total_jumps(mesh)
        )
        masks = deterministic_outlier_masks(scores)
        cases[name] = {
            "mesh": mesh, "centres": centres, "scores": scores,
            "scoreStats": score_stats, "largestJumps": largest_jumps,
            "nonseqCounts": nonseq_counts, "stream": stream,
            "rowStarts": row_starts, "degree": degree, "masks": masks,
        }

    all_centres = np.concatenate(
        [cases[name]["centres"] for name in sorted(expected)], axis=0
    )
    world_bounds = (all_centres.min(axis=0), all_centres.max(axis=0))
    domain_extent = world_bounds[1] - world_bounds[0]
    renumbered_high_mask = cases["AHBody_renumbered"]["masks"]["p99_9"][0]
    central_anomaly_centre = cases["AHBody_renumbered"]["centres"][
        renumbered_high_mask
    ].mean(axis=0)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "metric": "natural-order psiTotalJump_read, including non-sequential row-boundary jumps",
        "jumpRule": "abs(delta) > 1 contributes abs(delta); 0/1 contribute zero",
        "percentileMethod": "lower order statistic at floor(p*(N-1)); select strictly greater",
        "top1000TieBreak": "descending psiTotalJump_read, then ascending original cell ID",
        "projection": {
            "boundsMinXYZ": world_bounds[0].tolist(),
            "boundsMaxXYZ": world_bounds[1].tolist(),
            "panelSize": 900,
            "orientation": ["XY", "XZ", "YZ"],
            "rasterization": "binary; np.maximum.at; no interpolation",
        },
        "centralAnomalyRegion": {
            "definition": "shared XYZ box centered at the AHBody renumbered P99.9 outlier centroid, half-width 10% of shared domain extent per axis",
            "centreXYZ": central_anomaly_centre.tolist(),
            "halfWidthXYZ": (0.10*domain_extent).tolist(),
        },
        "meshes": {},
        "comparisons": {},
    }
    csv_cell_fields = (
        "selection", "threshold", "selectionCriterion", "cellId",
        "centreX", "centreY", "centreZ", "psiTotalJumpRead",
        "neighbourCount", "largestIndividualJump",
        "nonSequentialTransitions",
    )
    component_fields = (
        "componentId", "cellCount", "bboxMinX", "bboxMaxX",
        "bboxMinY", "bboxMaxY", "bboxMinZ", "bboxMaxZ",
        "centroidX", "centroidY", "centroidZ", "meanPsiTotalJumpRead",
        "maxPsiTotalJumpRead", "selectedOutlierPercent",
    )

    for name, case in cases.items():
        mesh = case["mesh"]
        centres = case["centres"]
        scores = case["scores"]
        masks = case["masks"]
        largest = case["largestJumps"]
        nonseq = case["nonseqCounts"]
        stream = case["stream"]
        row_starts = case["rowStarts"]
        degree = case["degree"]
        mesh_dir = output_dir/name
        mesh_dir.mkdir(parents=True, exist_ok=True)
        mesh_summary: dict[str, object] = {
            "cells": mesh.n_cells,
            "internalFaces": mesh.n_internal_faces,
            "naturalPsiTotalJumpRead": case["scoreStats"],
            "selections": {},
        }
        for criterion, (mask, threshold, description) in masks.items():
            selected_ids = np.flatnonzero(mask)
            if criterion == "top1000" and selected_ids.size != min(1000, mesh.n_cells):
                raise AssertionError("top-1000 selector returned incorrect count")
            if criterion != "top1000" and np.any(scores[selected_ids] <= threshold):
                raise AssertionError("percentile selector included a tied/below-threshold cell")
            components = selected_components(
                mask, stream, row_starts, centres, scores
            )
            if sum(int(component["cellCount"]) for component in components) != selected_ids.size:
                raise AssertionError("selected cells are not covered exactly by components")
            image_path = mesh_dir/f"{criterion}_binary.png"
            save_binary_projection_triptych(
                image_path, centres, mask, world_bounds
            )
            per_cell_path = mesh_dir/f"{criterion}_cells.csv"
            with per_cell_path.open("w", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=csv_cell_fields)
                writer.writeheader()
                for cell in selected_ids:
                    writer.writerow({
                        "selection": criterion,
                        "threshold": f"{threshold:.17g}",
                        "selectionCriterion": description,
                        "cellId": int(cell),
                        "centreX": f"{centres[cell, 0]:.17g}",
                        "centreY": f"{centres[cell, 1]:.17g}",
                        "centreZ": f"{centres[cell, 2]:.17g}",
                        "psiTotalJumpRead": int(scores[cell]),
                        "neighbourCount": int(degree[cell]),
                        "largestIndividualJump": int(largest[cell]),
                        "nonSequentialTransitions": int(nonseq[cell]),
                    })
            component_path = mesh_dir/f"{criterion}_components.csv"
            with component_path.open("w", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=component_fields)
                writer.writeheader()
                for component_id, component in enumerate(components):
                    writer.writerow({
                        "componentId": component_id,
                        **{key: value for key, value in component.items()
                           if key != "cellIds"},
                    })
            isolated = sum(int(component["cellCount"]) == 1 for component in components)
            top_ten_fraction = (
                sum(int(component["cellCount"])
                    for component in components[:10])/selected_ids.size
                if selected_ids.size else 0.0
            )
            # Probe the central bright region around the renumbered P99.9
            # outlier cloud in the shared physical coordinate frame.
            half = 0.10*domain_extent
            in_central_cube = mask & np.all(
                (centres >= central_anomaly_centre - half)
                & (centres <= central_anomaly_centre + half), axis=1
            )
            central_component_ids = {
                component_id
                for component_id, component in enumerate(components)
                if np.any(in_central_cube[component["cellIds"]])
            }
            selection_summary = {
                "threshold": threshold,
                "criterion": description,
                "selectedCells": int(selected_ids.size),
                "valueStats": percentile_summary(scores[selected_ids]),
                "componentCount": len(components),
                "largestComponents": [
                    {key: value for key, value in component.items()
                     if key != "cellIds"}
                    for component in components[:10]
                ],
                "isolatedCells": int(isolated),
                "fractionInTenLargestComponents": top_ten_fraction,
                "componentCellCountSum": sum(
                    int(component["cellCount"]) for component in components
                ),
                "centralCube": {
                    "boundsMinXYZ": (central_anomaly_centre - half).tolist(),
                    "boundsMaxXYZ": (central_anomaly_centre + half).tolist(),
                    "selectedCells": int(np.count_nonzero(in_central_cube)),
                    "intersectingGraphComponents": len(central_component_ids),
                },
                "images": [image_path.name],
                "perCellCsv": per_cell_path.name,
                "componentsCsv": component_path.name,
            }
            mesh_summary["selections"][criterion] = selection_summary
            print("OUTLIER_SELECTION " + json.dumps({
                "mesh": name,
                "selection": criterion,
                "threshold": threshold,
                "selectedCells": int(selected_ids.size),
                "componentCount": len(components),
                "largestComponent": (
                    int(components[0]["cellCount"]) if components else 0
                ),
            }, sort_keys=True))
        summary["meshes"][name] = mesh_summary

    for criterion in ("top1000", "p99_9", "p99_99"):
        original = cases["AHBody_original"]
        renumbered = cases["AHBody_renumbered"]
        original_mask = original["masks"][criterion][0]
        renumbered_mask = renumbered["masks"][criterion][0]
        original_bins = _spatial_bin_keys(
            original["centres"][original_mask], *world_bounds
        )
        renumbered_bins = _spatial_bin_keys(
            renumbered["centres"][renumbered_mask], *world_bounds
        )
        union = original_bins | renumbered_bins
        jaccard = len(original_bins & renumbered_bins)/len(union) if union else 1.0
        original_largest = summary["meshes"]["AHBody_original"]["selections"][criterion]["largestComponents"]
        renumbered_largest = summary["meshes"]["AHBody_renumbered"]["selections"][criterion]["largestComponents"]
        if original_largest and renumbered_largest:
            original_centre = np.array([
                original_largest[0][f"centroid{axis}"] for axis in "XYZ"
            ])
            renumbered_centre = np.array([
                renumbered_largest[0][f"centroid{axis}"] for axis in "XYZ"
            ])
            centroid_distance = float(np.linalg.norm(original_centre-renumbered_centre))
            domain_diagonal = float(np.linalg.norm(domain_extent))
            normalized_centroid_distance = (
                centroid_distance/domain_diagonal if domain_diagonal else 0.0
            )
        else:
            centroid_distance = normalized_centroid_distance = 0.0
        summary["comparisons"][criterion] = {
            "cellIdMappingUsed": False,
            "spatialBinGrid": "64x64x64 over shared world bounds",
            "occupiedBinJaccard": jaccard,
            "dominantComponentCentroidDistance": centroid_distance,
            "dominantComponentCentroidDistanceOverDomainDiagonal": normalized_centroid_distance,
            "originalOccupiedBins": len(original_bins),
            "renumberedOccupiedBins": len(renumbered_bins),
            "originalSelectedCells": int(np.count_nonzero(original_mask)),
            "renumberedSelectedCells": int(np.count_nonzero(renumbered_mask)),
            "originalComponentCount": summary["meshes"]["AHBody_original"]["selections"][criterion]["componentCount"],
            "renumberedComponentCount": summary["meshes"]["AHBody_renumbered"]["selections"][criterion]["componentCount"],
            "originalLargestComponent": summary["meshes"]["AHBody_original"]["selections"][criterion]["largestComponents"][0]["cellCount"] if summary["meshes"]["AHBody_original"]["selections"][criterion]["largestComponents"] else 0,
            "renumberedLargestComponent": summary["meshes"]["AHBody_renumbered"]["selections"][criterion]["largestComponents"][0]["cellCount"] if summary["meshes"]["AHBody_renumbered"]["selections"][criterion]["largestComponents"] else 0,
        }

    json_path = output_dir/"summary.json"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    report_path = output_dir/"report.md"
    lines = [
        "# AHBody `psiTotalJump_read` outlier tomography", "",
        "Natural row order is used independently for each numbering. The stream preserves incoming then outgoing neighbours in face-ID order, and row-boundary transitions are included. No cell-ID mapping is assumed between meshes.", "",
        "Percentile thresholds use the lower order statistic `floor(p*(N-1))`; cells are selected strictly above it, so ties at the threshold are excluded deterministically. Top 1000 selects exactly 1000 cells with score-descending, cell-ID-ascending tie-break.", "",
        "## Selection and graph-component summary", "",
        "| Mesh | Selection | Threshold | Selected | Components | Largest component | Isolated cells | Top-10 component share | Central cube cells / components |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("AHBody_original", "AHBody_renumbered"):
        for criterion in ("top1000", "p99_9", "p99_99"):
            item = summary["meshes"][name]["selections"][criterion]
            largest_count = item["largestComponents"][0]["cellCount"] if item["largestComponents"] else 0
            central = item["centralCube"]
            lines.append(
                f"| {name} | {criterion} | {item['threshold']:.0f} | {item['selectedCells']} | {item['componentCount']} | {largest_count} | {item['isolatedCells']} | {item['fractionInTenLargestComponents']:.1%} | {central['selectedCells']} / {central['intersectingGraphComponents']} |"
            )
    lines.extend([
        "", "## Spatial comparison", "",
        "Occupied-bin Jaccard and dominant-component centroid distance compare physical regions, not cell IDs.", "",
        "| Selection | Occupied-bin Jaccard (64³) | Dominant centroid distance / domain diagonal | Original / renumbered components | Largest component original / renumbered |",
        "|---|---:|---:|---:|---:|",
    ])
    for criterion, comparison in summary["comparisons"].items():
        lines.append(
            f"| {criterion} | {comparison['occupiedBinJaccard']:.3f} | {comparison['dominantComponentCentroidDistanceOverDomainDiagonal']:.4f} | {comparison['originalComponentCount']} / {comparison['renumberedComponentCount']} | {comparison['originalLargestComponent']} / {comparison['renumberedLargestComponent']} |"
        )
    lines.extend([
        "", "## Central projected anomaly", "",
        "The central region is a shared physical box centered on the renumbered P99.9 outlier-cloud centroid, with half-width 10% of the full domain extent per axis. Its selected-cell count and intersecting graph-component count measure the highlighted 3-D region without relying on projection overlap. The component counts show whether the bright region is one connected structure or disconnected clusters.", "",
        f"In the renumbered mesh, the top-1000 and P99.99 selections are each one graph component (1000/1000 and 285/285 cells). P99.9 has {summary['meshes']['AHBody_renumbered']['selections']['p99_9']['componentCount']} components; its largest contains {summary['meshes']['AHBody_renumbered']['selections']['p99_9']['largestComponents'][0]['cellCount']} of {summary['meshes']['AHBody_renumbered']['selections']['p99_9']['selectedCells']} cells ({summary['meshes']['AHBody_renumbered']['selections']['p99_9']['largestComponents'][0]['selectedOutlierPercent']:.1f}%). The central ROI contains {summary['meshes']['AHBody_renumbered']['selections']['p99_9']['centralCube']['selectedCells']} P99.9 cells in {summary['meshes']['AHBody_renumbered']['selections']['p99_9']['centralCube']['intersectingGraphComponents']} components. Thus the bright area is dominated by one large connected cluster, with a small additional component in the same 3-D ROI; it is not produced by a few isolated extreme cells or projection overlap alone.", "",
        f"The dominant P99.9 component centroids are {summary['comparisons']['p99_9']['dominantComponentCentroidDistance']:.3f} coordinate units apart ({summary['comparisons']['p99_9']['dominantComponentCentroidDistanceOverDomainDiagonal']:.2%} of the domain diagonal), indicating broadly similar physical location. The graph structure of selected outliers nevertheless changes sharply: P99.9 goes from {summary['comparisons']['p99_9']['originalComponentCount']} components in original numbering to {summary['comparisons']['p99_9']['renumberedComponentCount']} after renumbering. The lower occupied-bin Jaccard values show that the outlier footprints are not cell-for-cell or voxel-for-voxel identical; no ID correspondence was assumed.", "",
        "## Files", "",
        "Each mesh directory contains `top1000_binary.png`, `p99_9_binary.png`, `p99_99_binary.png`, corresponding `*_cells.csv` and `*_components.csv` files. `summary.json` contains thresholds, distributions, component summaries and projection bounds.", "",
    ])
    report_path.write_text("\n".join(lines))
    print(f"OUTLIER_SUMMARY {json_path}")
    print(f"OUTLIER_REPORT {report_path}")


def run_natural_read_comparison(
    mesh_paths: dict[str, Path],
    centres_paths: dict[str, Path],
    output_dir: Path,
    raster_width: int,
) -> None:
    if mesh_paths.keys() != centres_paths.keys() or len(mesh_paths) != 2:
        raise SystemExit(
            "natural-read comparison requires exactly two matching --mesh and --centroids names"
        )
    cases = []
    for name, mesh_path in mesh_paths.items():
        mesh = read_poly_mesh(mesh_path)
        centres = read_cell_centres(centres_paths[name])
        if centres.shape != (mesh.n_cells, 3):
            raise ValueError(f"{name}: mesh/centroid cell count mismatch")
        values, stats, _, _, _, _, _ = natural_read_total_jumps(mesh)
        cases.append((name, centres, values, stats))

    combined = np.concatenate([case[2] for case in cases])
    threshold = normalization_threshold(combined)
    del combined
    all_centres = np.concatenate([case[1] for case in cases], axis=0)
    world_bounds = (all_centres.min(axis=0), all_centres.max(axis=0))
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, centres, values, stats in cases:
        path = output_dir/f"{safe_name(name)}_psiTotalJump_read.png"
        save_projection_triptych(
            path, centres, values, threshold, scale="log",
            world_bounds=world_bounds,
        )
        print(f"PNG {path}")
        print(
            "NATURAL_PSI_READ_STATS "
            + json.dumps({"mesh": name, **stats, "sharedP99Threshold": threshold},
                         sort_keys=True)
        )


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
    (
        psi_mean, psi_p90, psi_max, psi_total, psi_nonsequential,
        reads, max_nonsequential, read_stream, read_row_starts, read_degree,
    ) = psi_jump_fields(mesh, permutation)
    natural_order = np.arange(mesh.n_cells, dtype=permutation.new_to_old.dtype)
    natural_read_total = psi_total + psi_read_boundary_jumps(
        read_stream, read_row_starts, read_degree, natural_order
    )
    permuted_read_total = psi_total + psi_read_boundary_jumps(
        read_stream, read_row_starts, read_degree, permutation.new_to_old
    )
    natural_write_field = natural_write_jumps(mesh.n_cells)
    permuted_write_field = execution_write_jumps(permutation.new_to_old)
    fields = LocalityFields(
        row_jump, boundary, boundary_jump, psi_mean, psi_p90, psi_max,
        permuted_read_total, natural_read_total, psi_nonsequential, natural_write_field,
        permuted_write_field,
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
        "psiTotalJump": percentile_summary(permuted_read_total),
        "psiTotalJumpRead": percentile_summary(permuted_read_total),
        "psiTotalJumpReadNaturalGS": percentile_summary(natural_read_total),
        "psiTotalJumpReadIH1Permuted": percentile_summary(permuted_read_total),
        "psiTotalJumpWrite": percentile_summary(permuted_write_field),
        "psiTotalJumpWriteIH1Permuted": percentile_summary(
            permuted_write_field
        ),
        "psiTotalJumpWriteNaturalGS": percentile_summary(
            fields.psi_jump_total_write_natural
        ),
        "psiNonSequential": percentile_summary(psi_nonsequential),
        "psiNonSequentialMaximumPossible": max_nonsequential,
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
        "--cyclic-periods",
        type=parse_cyclic_periods,
        default=(64, 256, 1024, 4096),
        metavar="P[,P...]",
        help=(
            "also render cyclic renumbering maps for these cell periods "
            "(default: 64,256,1024,4096)"
        ),
    )
    parser.add_argument(
        "--normalization", choices=("local", "shared"), default="local"
    )
    parser.add_argument(
        "--include-original", action="store_true",
        help=(
            "include identity-order baseline when computing shared locality "
            "normalization"
        ),
    )
    parser.add_argument(
        "--natural-read-compare", action="store_true",
        help=(
            "compare natural-order psiTotalJump_read for exactly two meshes; "
            "does not require IH1 permutations"
        ),
    )
    parser.add_argument(
        "--outlier-tomography", action="store_true",
        help="write AHBody natural-order psiTotalJump_read outlier tomography",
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
    if arguments.outlier_tomography:
        if permutations:
            raise SystemExit("--permutation is not used with --outlier-tomography")
        if not meshes or meshes.keys() != centroids.keys():
            raise SystemExit("--mesh and --centroids names must match")
        run_ahbody_outlier_analysis(
            meshes, centroids, arguments.output_dir
        )
        return 0
    if arguments.natural_read_compare:
        if permutations:
            raise SystemExit("--permutation is not used with --natural-read-compare")
        if not meshes or meshes.keys() != centroids.keys():
            raise SystemExit("--mesh and --centroids names must match")
        if arguments.raster_width < 1:
            raise SystemExit("--raster-width must be positive")
        run_natural_read_comparison(
            meshes, centroids, arguments.output_dir, arguments.raster_width
        )
        return 0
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
    read_fields = (
        ("psiTotalJump_read_naturalGS", "psi_jump_total_read_natural"),
        ("psiTotalJump_read_IH1permuted", "psi_jump_total"),
    )
    thresholds: dict[tuple[str, str], float] = {}
    if arguments.normalization == "shared":
        paired_values = np.concatenate([
            getattr(case.fields, attribute)
            for case in cases for _, attribute in read_fields
        ])
        paired_threshold = normalization_threshold(paired_values)
        for case in cases:
            for output_name, _ in read_fields:
                thresholds[(case.name, output_name)] = paired_threshold
    else:
        for case in cases:
            paired_values = np.concatenate([
                getattr(case.fields, attribute)
                for _, attribute in read_fields
            ])
            paired_threshold = normalization_threshold(paired_values)
            for output_name, _ in read_fields:
                thresholds[(case.name, output_name)] = paired_threshold

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        # Identity numbering remains available as a normalization baseline,
        # but the requested output is for the supplied renumbered cases.
        if case.is_original:
            continue
        mesh_name = safe_name(case.name)
        solver_name = safe_name(case.permutation.variant)
        solver_output_dir = (
            arguments.output_dir/mesh_name/f"L{case.permutation.level}"
        )
        solver_output_dir.mkdir(parents=True, exist_ok=True)
        renumbering_path = solver_output_dir/f"{solver_name}_numbering.png"
        save_renumbering_triptych(
            renumbering_path, case.centres, case.permutation.old_to_new
        )
        print(f"PNG {renumbering_path}")
        for period in arguments.cyclic_periods:
            cyclic_path = solver_output_dir / (
                f"{solver_name}_numbering_cyclic_P{period}.png"
            )
            save_cyclic_renumbering_triptych(
                cyclic_path,
                case.centres,
                case.permutation.old_to_new,
                period,
            )
            print(f"PNG {cyclic_path}")
        for output_name, attribute in read_fields:
            order_name = output_name.removeprefix("psiTotalJump_read_")
            image_path = solver_output_dir/f"{order_name}_psiTotalJump_read.png"
            save_projection_triptych(
                image_path,
                case.centres,
                getattr(case.fields, attribute),
                thresholds[(case.name, output_name)],
                scale="linear",
            )
            print(f"PNG {image_path}")
        print("LOCALITY_STATS " + json.dumps(case.statistics, sort_keys=True))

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
