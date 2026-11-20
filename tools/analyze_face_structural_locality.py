#!/usr/bin/env python3
"""Offline logical-face access-stream locality for LDU GS and IH1W.

The metrics operate only in original internal-face ID space. They do not use
packed coefficient offsets, cache-line phase, or cold-line measurements.
"""

from __future__ import annotations

import argparse
from array import array
import bisect
import csv
from collections import Counter, deque
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from ih_permutation import IHPermutation, read_ih_permutation  # noqa: E402
from openfoam_mesh_reader import PolyMeshTopology, read_poly_mesh  # noqa: E402


ROW_FIELDS = (
    "execPos", "rowId", "variant", "faceCount", "firstFace", "lastFace",
    "faceMin", "faceMax", "faceJumpMean", "faceJumpP50", "faceJumpP90",
    "faceJumpMax", "interRowJump", "rangeGap", "rangeCenterJump",
    "recentFaceDistanceP50", "recentFaceDistanceP90",
    "recentFaceDistanceMax", "isChunkBoundary",
)
NUMERIC_FIELDS = tuple(field for field in ROW_FIELDS if field not in ("variant",))
FLOAT_FIELDS = (
    "faceJumpMean", "faceJumpP50", "faceJumpP90", "faceJumpMax",
    "interRowJump", "rangeGap", "rangeCenterJump",
    "recentFaceDistanceP50", "recentFaceDistanceP90", "recentFaceDistanceMax",
)
FIELD_INDEX = {name: index for index, name in enumerate(NUMERIC_FIELDS)}


def lower_percentile(values: list[float] | np.ndarray, fraction: float) -> float:
    if len(values) == 0:
        return math.nan
    ordered = np.asarray(values, dtype=np.float64)
    index = int(fraction * (ordered.size - 1))
    return float(np.partition(ordered, index)[index])


def distribution(values: np.ndarray) -> dict[str, float | int]:
    clean = np.asarray(values, dtype=np.float64)
    clean = clean[np.isfinite(clean)]
    if not clean.size:
        return {"count": 0, "mean": math.nan, "p50": math.nan,
                "p90": math.nan, "p99": math.nan, "max": math.nan}
    return {
        "count": int(clean.size),
        "mean": float(clean.mean(dtype=np.float64)),
        "p50": lower_percentile(clean, 0.50),
        "p90": lower_percentile(clean, 0.90),
        "p99": lower_percentile(clean, 0.99),
        "max": float(clean.max()),
    }


def interval_distance(a_min: int, a_max: int, b_min: int, b_max: int) -> int:
    """Zero for overlapping inclusive intervals, otherwise nearest-ID gap."""
    return max(0, max(a_min, b_min) - min(a_max, b_max))


def inter_row_jump(previous: list[int], current: list[int]) -> int | None:
    if not previous or not current:
        return None
    return abs(current[0] - previous[-1])


def update_face_stream_checksum(digest, face_ids: list[int] | np.ndarray) -> None:
    digest.update(np.asarray(face_ids, dtype="<i4").tobytes())


def distances_to_recent(face_ids: list[int], recent_sorted: list[int]) -> list[int]:
    """Exact nearest absolute distance using binary search over sorted history."""
    result = []
    for face in face_ids:
        pos = bisect.bisect_left(recent_sorted, face)
        best = math.inf
        if pos < len(recent_sorted):
            best = min(best, abs(recent_sorted[pos] - face))
        if pos:
            best = min(best, abs(recent_sorted[pos - 1] - face))
        result.append(int(best) if math.isfinite(best) else math.nan)
    return result


def build_row_entries(
    owners: np.ndarray,
    neighbours: np.ndarray,
    n_cells: int,
    variant: str,
    permutation: np.ndarray | None = None,
):
    """Yield (rowId, faceIds, directions) in the actual coefficient-read order.

    OpenFOAM internal faces have owner < neighbour and are stored in original
    face order. IH1's production rows are stable incoming-by-neighbour faces,
    followed by stable outgoing-by-owner faces.
    """
    n_faces = int(neighbours.size)
    owner_order = np.argsort(owners, kind="stable")
    owner_counts = np.bincount(owners, minlength=n_cells).astype(np.int64)
    owner_starts = np.empty(n_cells + 1, dtype=np.int64)
    owner_starts[0] = 0
    np.cumsum(owner_counts, out=owner_starts[1:])
    incoming_order = np.argsort(neighbours, kind="stable")
    incoming_counts = np.bincount(neighbours, minlength=n_cells).astype(np.int64)
    incoming_starts = np.empty(n_cells + 1, dtype=np.int64)
    incoming_starts[0] = 0
    np.cumsum(incoming_counts, out=incoming_starts[1:])

    if variant == "LDU":
        execution = range(n_cells)
        for cell in execution:
            faces = owner_order[owner_starts[cell]:owner_starts[cell + 1]]
            values = faces.astype(np.int32, copy=False).tolist()
            # GaussSeidelSmoother reads upper[] across the row, then lower[]
            # across the same owner-face range for the bPrime scatter.
            yield cell, values + values, ["upper"]*len(values) + ["lower"]*len(values)
    elif variant == "IH1W1024":
        if permutation is None or permutation.size != n_cells:
            raise ValueError("IH1W1024 requires a matching permutation")
        for row, old_cell_value in enumerate(permutation):
            cell = int(old_cell_value)
            incoming = incoming_order[
                incoming_starts[cell]:incoming_starts[cell + 1]
            ].astype(np.int32, copy=False).tolist()
            outgoing = owner_order[
                owner_starts[cell]:owner_starts[cell + 1]
            ].astype(np.int32, copy=False).tolist()
            yield cell, incoming + outgoing, ["incoming"]*len(incoming) + ["outgoing"]*len(outgoing)
    else:
        raise ValueError(f"unsupported variant: {variant}")


def _row_stream_metrics(face_ids: list[int], recent_sorted: list[int]):
    if not face_ids:
        return None
    jumps = [abs(face_ids[i] - face_ids[i - 1]) for i in range(1, len(face_ids))]
    unique_faces = sorted(set(face_ids))
    distances = distances_to_recent(unique_faces, recent_sorted)
    finite_distances = [value for value in distances if math.isfinite(value)]
    return {
        "firstFace": face_ids[0],
        "lastFace": face_ids[-1],
        "faceMin": min(face_ids),
        "faceMax": max(face_ids),
        "faceJumpMean": (sum(jumps)/len(jumps)) if jumps else math.nan,
        "faceJumpP50": lower_percentile(jumps, 0.50),
        "faceJumpP90": lower_percentile(jumps, 0.90),
        "faceJumpMax": max(jumps) if jumps else math.nan,
        "recentFaceDistanceP50": lower_percentile(finite_distances, 0.50),
        "recentFaceDistanceP90": lower_percentile(finite_distances, 0.90),
        "recentFaceDistanceMax": max(finite_distances) if finite_distances else math.nan,
        "uniqueFaces": unique_faces,
    }


class RecentFaceWindow:
    """Sorted multiset of face IDs seen in the preceding executed rows."""

    def __init__(self, rows: int = 32):
        self.rows = rows
        self.counts: Counter[int] = Counter()
        self.sorted_faces: list[int] = []
        self.recent: deque[list[int]] = deque()

    def advance(self, current: list[int]) -> None:
        unique = sorted(set(current))
        self.recent.append(unique)
        for face in unique:
            if self.counts[face] == 0:
                bisect.insort(self.sorted_faces, face)
            self.counts[face] += 1
        if len(self.recent) > self.rows:
            expired = self.recent.popleft()
            for face in expired:
                self.counts[face] -= 1
                if self.counts[face] == 0:
                    del self.counts[face]
                    index = bisect.bisect_left(self.sorted_faces, face)
                    del self.sorted_faces[index]


def common_p99(left: np.ndarray, right: np.ndarray) -> float:
    values = np.concatenate((left[np.isfinite(left)], right[np.isfinite(right)]))
    if not values.size:
        return 0.0
    return float(np.percentile(values, 99, method="lower"))


def log_scale(values: np.ndarray, threshold: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    result = np.zeros(values.size, dtype=np.uint8)
    valid = np.isfinite(values) & (values > 0)
    if threshold <= 0:
        result[valid] = 255
    else:
        result[valid] = np.rint(
            255*np.minimum(1.0, np.log1p(values[valid])/math.log1p(threshold))
        ).astype(np.uint8)
    return result


def boundary_tail_stats(
    values: np.ndarray, boundary_positions: set[int], threshold: float
) -> dict[str, float | int]:
    """Report tail-row concentration at boundaries and boundary hit rate."""
    high_positions = np.flatnonzero(np.isfinite(values) & (values >= threshold))
    high_at_boundary = sum(
        int(position) in boundary_positions for position in high_positions
    )
    return {
        "largeRows": int(len(high_positions)),
        "largeRowsAtBoundary": int(high_at_boundary),
        "fractionLargeRowsAtBoundary": (
            high_at_boundary / len(high_positions) if len(high_positions) else 0.0
        ),
        "fractionBoundariesWithLargeRow": (
            high_at_boundary / len(boundary_positions) if boundary_positions else 0.0
        ),
    }


def save_execution_raster(
    path: Path, values: np.ndarray, width: int, threshold: float,
    title: str, metric: str,
) -> None:
    pixels = log_scale(values, threshold)
    height = (pixels.size + width - 1)//width
    raw = np.zeros(height*width, dtype=np.uint8)
    raw[:pixels.size] = pixels
    gray = raw.reshape(height, width)
    canvas = Image.new("RGB", (width, height + 48), (0, 0, 0))
    canvas.paste(Image.fromarray(gray, mode="L").convert("RGB"), (0, 0))
    draw = ImageDraw.Draw(canvas)
    cyan = (75, 220, 255)
    light_green = (175, 245, 150)
    axis_y = height + 5
    draw.line((0, axis_y, width - 1, axis_y), fill=cyan, width=1)
    draw.line((0, height, 0, axis_y + 2), fill=cyan, width=1)
    draw.text((5, height + 10), f"{title} | {metric} | common P99={threshold:.6g}",
              fill=light_green, font=ImageFont.load_default())
    draw.text((width - 130, height + 10), f"rows={pixels.size}",
              fill=light_green, font=ImageFont.load_default())
    canvas.save(path)


def _mesh_rows(mesh: PolyMeshTopology, permutation: IHPermutation, variant: str):
    n_faces = mesh.n_internal_faces
    owners = np.frombuffer(mesh.owner, dtype=np.int32, count=n_faces)
    neighbours = np.frombuffer(mesh.neighbour, dtype=np.int32, count=n_faces)
    wave = None if variant == "LDU" else permutation.new_to_old
    return owners, neighbours, build_row_entries(
        owners, neighbours, mesh.n_cells, variant, wave
    )


def analyze_variant(
    mesh: PolyMeshTopology,
    permutation: IHPermutation,
    variant: str,
    output_dir: Path,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    owners, neighbours, rows = _mesh_rows(mesh, permutation, variant)
    n_cells = mesh.n_cells
    n_faces = mesh.n_internal_faces
    level_starts = permutation.level_starts
    if variant == "IH1W1024" and level_starts is None:
        raise ValueError("permutation file has no levelStarts for chunk marking")
    boundaries = set(int(v) for v in (level_starts[:-1] if variant == "IH1W1024" else []))

    # A compact float64 matrix stores row output while allowing CSV/raster fields
    # to be streamed without retaining millions of Python dictionaries.
    data = np.full((n_cells, len(NUMERIC_FIELDS)), np.nan, dtype=np.float64)
    checksum = hashlib.sha256()
    intra_jumps = array("I")
    recent = RecentFaceWindow(32)
    zero_rows = 0
    total_reads = 0
    sample_rows: list[tuple[int, int, list[int], list[str]]] = []
    top_recent = -1.0
    top_sample = None
    previous = None
    cursor = 0

    for exec_pos, (row_id, face_ids, directions) in enumerate(rows):
        count = len(face_ids)
        total_reads += count
        if count:
            row_array = np.asarray(face_ids, dtype="<i4")
            update_face_stream_checksum(checksum, row_array)
            for index in range(1, count):
                intra_jumps.append(abs(face_ids[index] - face_ids[index - 1]))
            row = _row_stream_metrics(face_ids, recent.sorted_faces)
            assert row is not None
            for name in (
                "firstFace", "lastFace", "faceMin", "faceMax", "faceJumpMean",
                "faceJumpP50", "faceJumpP90", "faceJumpMax",
                "recentFaceDistanceP50", "recentFaceDistanceP90",
                "recentFaceDistanceMax",
            ):
                data[exec_pos, FIELD_INDEX[name]] = row[name]
            current_min = int(row["faceMin"])
            current_max = int(row["faceMax"])
            if previous is not None and previous["nonempty"]:
                jump = inter_row_jump([previous["last"]], [int(row["firstFace"])])
                assert jump is not None
                data[exec_pos, FIELD_INDEX["interRowJump"]] = jump
                data[exec_pos, FIELD_INDEX["rangeGap"]] = interval_distance(
                    current_min, current_max, previous["min"], previous["max"]
                )
                data[exec_pos, FIELD_INDEX["rangeCenterJump"]] = abs(
                    0.5*(current_min + current_max) - previous["center"]
                )
            previous = {
                "nonempty": True,
                "last": int(row["lastFace"]),
                "min": current_min,
                "max": current_max,
                "center": 0.5*(current_min + current_max),
            }
            recent.advance(row["uniqueFaces"])
            if len(sample_rows) < 5:
                sample_rows.append((exec_pos, row_id, face_ids.copy(), directions.copy()))
            score = row["recentFaceDistanceP90"]
            if math.isfinite(score) and score > top_recent:
                top_recent = score
                top_sample = (exec_pos, row_id, face_ids.copy(), directions.copy())
        else:
            zero_rows += 1
            previous = {"nonempty": False}
            recent.advance([])
        data[exec_pos, FIELD_INDEX["execPos"]] = exec_pos
        data[exec_pos, FIELD_INDEX["rowId"]] = row_id
        data[exec_pos, FIELD_INDEX["faceCount"]] = count
        data[exec_pos, FIELD_INDEX["isChunkBoundary"]] = int(exec_pos in boundaries)
        cursor += count

    if cursor != 2*n_faces or total_reads != 2*n_faces:
        raise AssertionError(
            f"{variant}: expected 2*nFaces={2*n_faces} coefficient reads, got {cursor}"
        )
    if variant == "IH1W1024":
        # Each original face has exactly one owner/outgoing and one
        # neighbour/incoming directed entry by construction; check orientation.
        if owners.size != neighbours.size or np.any(owners >= neighbours):
            raise AssertionError("invalid owner/neighbour orientation")
    stream_sha = checksum.hexdigest()

    safe = mesh_name(mesh, variant)
    row_path = output_dir / f"{safe}_rows.csv"
    write_rows_csv(row_path, data, variant)
    sample_path = output_dir / f"{safe}_samples.csv"
    chosen = sample_rows + ([top_sample] if top_sample and top_sample not in sample_rows else [])
    write_samples_csv(sample_path, mesh_name(mesh, variant), variant, chosen)

    metrics = {name: data[:, index] for name, index in FIELD_INDEX.items()}
    face_jumps_all = []
    # Reconstruct jump distribution from row-local P90/max arrays is not exact;
    # calculate the coefficient-read adjacent-jump distribution in a second
    # streaming pass and retain only scalar summary values.
    face_jump_summary = distribution(np.frombuffer(intra_jumps, dtype=np.uint32))
    summary = summarize_rows(
        mesh, variant, metrics, face_jump_summary, zero_rows, total_reads,
        stream_sha, row_path, sample_path,
    )
    raster_fields = {
        name: metrics[name].copy()
        for name in ("recentFaceDistanceP90", "recentFaceDistanceMax",
                     "interRowJump", "rangeGap")
    }
    del data, intra_jumps
    return summary, raster_fields


def mesh_name(mesh: PolyMeshTopology, variant: str) -> str:
    base = "MotorBike" if "MotorBike" in str(mesh.poly_mesh_dir) else "AHBody_original"
    return f"{base}_L0_{variant}"


def write_rows_csv(path: Path, data: np.ndarray, variant: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(ROW_FIELDS)
        for row in data:
            output = []
            for name in ROW_FIELDS:
                if name == "variant":
                    output.append(variant)
                else:
                    value = row[FIELD_INDEX[name]]
                    if not math.isfinite(float(value)):
                        output.append("")
                    elif name in ("execPos", "rowId", "faceCount", "firstFace", "lastFace", "faceMin", "faceMax", "isChunkBoundary"):
                        output.append(int(value))
                    else:
                        output.append(f"{float(value):.9g}")
            writer.writerow(output)


def write_samples_csv(path: Path, mesh: str, variant: str, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("mesh", "variant", "execPos", "rowId", "entryInRow", "faceId", "direction"))
        for exec_pos, row_id, faces, directions in rows:
            for entry, (face, direction) in enumerate(zip(faces, directions)):
                writer.writerow((mesh, variant, exec_pos, row_id, entry, face, direction))


def summarize_rows(mesh, variant, metrics, intra, zero_rows, total_reads,
                   stream_sha, row_path, sample_path) -> dict[str, object]:
    n_faces = mesh.n_internal_faces
    summary = {
        "mesh": "MotorBike" if "MotorBike" in str(mesh.poly_mesh_dir) else "AHBody_original",
        "variant": variant,
        "cells": mesh.n_cells,
        "internalFaces": n_faces,
        "rowsWithZeroOffDiagonal": zero_rows,
        "coefficientReads": total_reads,
        "intraRowFaceJump": intra,
        "intraRowFaceJumpP90ByRow": distribution(metrics["faceJumpP90"]),
        "intraRowFaceJumpMaxByRow": distribution(metrics["faceJumpMax"]),
        "interRowJump": distribution(metrics["interRowJump"]),
        "rangeGap": distribution(metrics["rangeGap"]),
        "rangeCenterJump": distribution(metrics["rangeCenterJump"]),
        "recentFaceDistanceP90": distribution(metrics["recentFaceDistanceP90"]),
        "recentFaceDistanceMax": distribution(metrics["recentFaceDistanceMax"]),
        "recentFaceDistanceP90Thresholds": {
            str(threshold): float(np.count_nonzero(
                metrics["recentFaceDistanceP90"] >= threshold
            )/mesh.n_cells)
            for threshold in (64, 256, 1024, 4096, 16384)
        },
        "rangeGapZeroCount": int(np.count_nonzero(metrics["rangeGap"] == 0)),
        "rangeGapPositiveCount": int(np.count_nonzero(metrics["rangeGap"] > 0)),
        "interRowJumpAtLeastFaceRangeFraction": {},
        "sumInterRowJump": float(np.nansum(metrics["interRowJump"])),
        "maxRangeGap": float(np.nanmax(metrics["rangeGap"])) if np.isfinite(metrics["rangeGap"]).any() else 0,
        "streamFaceIdSha256": stream_sha,
        "rowCsv": str(row_path),
        "sampleCsv": str(sample_path),
    }
    jump = metrics["interRowJump"]
    for fraction in (0.01, 0.10, 0.25, 0.50):
        count = int(np.count_nonzero(jump >= fraction*n_faces))
        summary["interRowJumpAtLeastFaceRangeFraction"][str(fraction)] = {
            "count": count,
            "fractionOfTransitions": count/max(1, int(np.isfinite(jump).sum())),
        }
    range_samples = int(np.isfinite(metrics["rangeGap"]).sum())
    summary["rangeGapZeroFraction"] = summary["rangeGapZeroCount"]/max(1, range_samples)
    summary["rangeGapPositiveFraction"] = summary["rangeGapPositiveCount"]/max(1, range_samples)
    return summary


def _common_raster_threshold(left: np.ndarray, right: np.ndarray) -> float:
    return common_p99(left, right)


def render_mesh(mesh_path: Path, permutation_path: Path, output_dir: Path,
                width: int = 2048) -> dict[str, object]:
    mesh = read_poly_mesh(mesh_path)
    permutation = read_ih_permutation(permutation_path)
    if permutation.variant != "IH1W1024" or permutation.level != 0:
        raise ValueError("expected fine-level IH1W1024 permutation")
    if permutation.n_cells != mesh.n_cells:
        raise ValueError("mesh/permutation cell count mismatch")

    output_dir.mkdir(parents=True, exist_ok=True)
    ldu_summary, ldu_fields = analyze_variant(mesh, permutation, "LDU", output_dir)
    ih1_summary, ih1_fields = analyze_variant(mesh, permutation, "IH1W1024", output_dir)
    if ldu_summary["coefficientReads"] != 2*mesh.n_internal_faces:
        raise AssertionError("LDU stream does not have two reads per face")
    if ih1_summary["coefficientReads"] != 2*mesh.n_internal_faces:
        raise AssertionError("IH1 stream does not have two directed reads per face")

    mesh_label = ldu_summary["mesh"]
    common_thresholds = {}
    for metric, suffix in (
        ("recentFaceDistanceP90", "faceJumpP90"),
        ("recentFaceDistanceMax", "faceJumpMax"),
        ("interRowJump", "interRowJump"),
        ("rangeGap", "rangeGap"),
    ):
        threshold = _common_raster_threshold(ldu_fields[metric], ih1_fields[metric])
        common_thresholds[metric] = threshold
        for variant, fields in (("LDU", ldu_fields), ("IH1W1024", ih1_fields)):
            path = output_dir / f"{mesh_label}_L0_{variant}_coeff_{suffix}.png"
            save_execution_raster(
                path, fields[metric], width, threshold,
                f"{mesh_label} L0 {variant}", metric,
            )
    combined_summary = {
        "mesh": mesh_label,
        "cells": mesh.n_cells,
        "internalFaces": mesh.n_internal_faces,
        "logicalSpace": "original internal face ID [0,nInternalFaces)",
        "recentHistoryRows": 32,
        "commonRasterP99Thresholds": common_thresholds,
        "variants": [ldu_summary, ih1_summary],
    }
    # Structural jumps selected by the paired P99/P95 recent-distance field.
    recent_combined = np.concatenate((
        ldu_fields["recentFaceDistanceP90"][np.isfinite(ldu_fields["recentFaceDistanceP90"])],
        ih1_fields["recentFaceDistanceP90"][np.isfinite(ih1_fields["recentFaceDistanceP90"])],
    ))
    p95 = float(np.percentile(recent_combined, 95, method="lower"))
    p99 = common_thresholds["recentFaceDistanceP90"]
    chunk = ih1_fields["recentFaceDistanceP90"]
    # Boundary markers are stored in row CSV; positions are levelStarts.
    # levelStarts includes position zero; it begins the first chunk but is not
    # a transition between two chunks. Keep it out of the boundary denominator.
    boundary_positions = {
        int(value) for value in permutation.level_starts[1:-1]
    }
    combined_summary["chunkBoundaryCount"] = len(boundary_positions)
    for label, threshold in (("P95", p95), ("P99", p99)):
        tail_stats = boundary_tail_stats(chunk, boundary_positions, threshold)
        # These are intentionally separate: one asks what fraction of tail
        # rows occur at boundaries; the other asks what fraction of boundaries
        # contain a tail row.
        combined_summary[f"largeJumpAtBoundaryFraction{label}"] = tail_stats[
            "fractionLargeRowsAtBoundary"
        ]
        combined_summary[f"boundaryLargeJumpRate{label}"] = tail_stats[
            "fractionBoundariesWithLargeRow"
        ]
        combined_summary[f"largeJumpAtBoundaryRows{label}"] = tail_stats[
            "largeRowsAtBoundary"
        ]
        combined_summary[f"largeJumpRows{label}"] = tail_stats["largeRows"]
        combined_summary[f"largeJumpThreshold{label}"] = threshold
    summary_path = output_dir / f"{mesh_label}_L0_face_structural_summary.json"
    summary_path.write_text(json.dumps(combined_summary, indent=2, allow_nan=False) + "\n")
    write_readme(output_dir)
    return combined_summary


def write_readme(output_dir: Path) -> None:
    readme = output_dir / "README.md"
    readme.write_text(
        "# Logical face-order structural locality\n\n"
        "These offline maps compare LDU Gauss-Seidel and IH1W1024 coefficient "
        "traversals in the same logical space: original internal face IDs "
        "`0..nInternalFaces-1`. No physical coefficient offsets, cache-line "
        "phase, coldness, psi data, or metadata addresses enter the metrics.\n\n"
        "## Stream mapping\n\n"
        "LDU follows rows `0..N-1`; for each owner-grouped row it analyses the "
        "actual coefficient read sequence `upper[owner faces]`, then "
        "`lower[owner faces]` used by the bPrime scatter. Both reads map to the "
        "same original face ID, with directions kept distinct in sample CSVs. "
        "IH1 follows `newToOld`; each packed row is incoming faces in stable "
        "original face order followed by outgoing faces in stable owner-face "
        "order, matching `fwGAMG::Matrix::buildWithOrdering`. Every face occurs "
        "once in the incoming row (neighbour endpoint) and once in the outgoing "
        "row (owner endpoint).\n\n"
        "## Metrics and images\n\n"
        "`interRowJump` is the absolute difference from the immediately "
        "previous executed row's last face ID to the current row's first face "
        "ID; it is NA if either row is empty. `rangeGap` is zero for overlapping "
        "inclusive face-ID intervals, otherwise the distance between their "
        "nearest endpoints. `rangeCenterJump` compares interval centers. "
        "`recentFaceDistance*` measures, for each unique current-row face ID, "
        "its exact nearest absolute distance to any face ID used in the previous "
        "32 executed rows, queried by binary search in a rolling sorted "
        "multiset. Empty/first-history values are blank/NA.\n\n"
        "The principal `coeff_faceJumpP90.png` raster shows per-row "
        "`recentFaceDistanceP90`; `coeff_faceJumpMax.png`, `coeff_interRowJump.png`, "
        "and `coeff_rangeGap.png` are secondary views. One execution position "
        "is one row-major pixel (width 2048). For each mesh and metric, LDU and "
        "IH1 share one P99 threshold. Pixel brightness is `round(255 * "
        "min(1, log1p(max(value,0))/log1p(P99)))`; missing/zero values are black. "
        "The footer/axes are added after the raster: cyan axes, light-green "
        "labels. The JSON also reports chunk-tail concentration at P95/P99: "
        "`largeJumpAtBoundaryFraction` is the fraction of high-jump rows that "
        "are chunk starts, while `boundaryLargeJumpRate` is the fraction of "
        "chunk boundaries containing a high-jump row; the first chunk start "
        "is excluded from boundary counts.\n\n"
        "Row CSVs include per-row metrics; stream-sized CSVs are intentionally "
        "omitted because they would contain 2*nFaces records per variant. "
        "Instead, each variant has a SHA-256 over little-endian int32 face IDs "
        "in access order and a sample CSV for manual mapping verification.\n",
        encoding="utf-8",
    )


def parse_named(values: list[str], option: str) -> dict[str, Path]:
    result = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"{option} requires NAME=PATH")
        name, path = value.split("=", 1)
        if name in result:
            raise SystemExit(f"duplicate {option} name {name}")
        result[name] = Path(path)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", action="append", default=[], metavar="NAME=POLYMESH")
    parser.add_argument("--permutation", action="append", default=[], metavar="NAME=IHPERM")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raster-width", type=int, default=2048)
    args = parser.parse_args()
    meshes = parse_named(args.mesh, "--mesh")
    permutations = parse_named(args.permutation, "--permutation")
    if not meshes or meshes.keys() != permutations.keys():
        raise SystemExit("--mesh and --permutation names must match")
    summaries = []
    for name in meshes:
        print(f"ANALYZE mesh={name}", flush=True)
        result = render_mesh(meshes[name], permutations[name], args.output_dir, args.raster_width)
        summaries.append(result)
        for variant in result["variants"]:
            print(
                "SUMMARY " + json.dumps(variant, sort_keys=True), flush=True
            )
        print("RASTER_THRESHOLDS " + json.dumps(result["commonRasterP99Thresholds"], sort_keys=True), flush=True)
        print(
            f"BOUNDARY_HIGH_P99 tailRowsAtBoundary="
            f"{result['largeJumpAtBoundaryFractionP99']:.6g} "
            f"({result['largeJumpAtBoundaryRowsP99']}/{result['largeJumpRowsP99']}), "
            f"boundariesWithTailRow={result['boundaryLargeJumpRateP99']:.6g} "
            f"({result['largeJumpAtBoundaryRowsP99']}/{result['chunkBoundaryCount']})",
            flush=True,
        )
    (args.output_dir / "all_meshes_summary.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"SUMMARY_JSON {args.output_dir / 'all_meshes_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
