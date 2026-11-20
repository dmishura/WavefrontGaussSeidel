#!/usr/bin/env python3
"""Offline structural analysis of packed IH1 coefficient-line locality."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from collections import deque

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from ih_permutation import IHPermutation, read_ih_permutation  # noqa: E402
from openfoam_mesh_reader import PolyMeshTopology, read_poly_mesh  # noqa: E402
from visualize_ih1_locality import (  # noqa: E402
    _cache_line_bases,
    _owner_face_addressing,
    _row_locality_records,
    synthetic_ldu_coefficients,
)


def _percentile(values: np.ndarray, fraction: float) -> float:
    if values.size == 0:
        return 0.0
    index = int(fraction*(values.size - 1))
    return float(np.partition(values, index)[index])


def _summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {key: 0.0 for key in ("min", "mean", "p50", "p90", "p99", "max")}
    return {
        "min": float(values.min()),
        "mean": float(values.mean(dtype=np.float64)),
        "p50": _percentile(values, 0.50),
        "p90": _percentile(values, 0.90),
        "p99": _percentile(values, 0.99),
        "max": float(values.max()),
    }


def _corr(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def _group_table(
    key: np.ndarray, values: np.ndarray, group_count: int
) -> list[dict[str, int | float]]:
    result = []
    for group in range(group_count):
        selected = values[key == group]
        result.append({
            "group": group,
            "count": int(selected.size),
            "mean": float(selected.mean()) if selected.size else 0.0,
            "p50": _percentile(selected, 0.50),
            "p90": _percentile(selected, 0.90),
        })
    return result


def _categorical_r2(labels: np.ndarray, values: np.ndarray) -> float:
    total = float(np.square(values - values.mean()).sum())
    if total == 0:
        return 0.0
    residual = 0.0
    for label in np.unique(labels):
        group = values[labels == label]
        if group.size:
            residual += float(np.square(group - group.mean()).sum())
    return 1.0 - residual/total


def _pair_group_predictor_r2(
    row_length: np.ndarray, begin_mod: np.ndarray, values: np.ndarray
) -> float:
    total = float(np.square(values - values.mean()).sum())
    if total == 0:
        return 0.0
    residual = 0.0
    keys = np.rec.fromarrays((row_length, begin_mod), names="length,mod")
    for key in np.unique(keys):
        group = values[(row_length == key["length"]) & (begin_mod == key["mod"])]
        residual += float(np.square(group - group.mean()).sum())
    return 1.0 - residual/total


def analyze_ih1(
    mesh: PolyMeshTopology, permutation: IHPermutation
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    n_cells = mesh.n_cells
    n_faces = mesh.n_internal_faces
    if permutation.n_cells != n_cells:
        raise ValueError("mesh/permutation cell count mismatch")
    owners = np.frombuffer(mesh.owner, dtype=np.int32, count=n_faces)
    neighbours = np.frombuffer(mesh.neighbour, dtype=np.int32, count=n_faces)

    # Reconstruct and validate the workload's actual numerical LDU value arrays.
    diag, lower, upper = synthetic_ldu_coefficients(mesh)
    if lower.size != n_faces or upper.size != n_faces or diag.size != n_cells:
        raise ValueError("synthetic LDU coefficient array size mismatch")
    if not np.array_equal(lower, upper):
        raise ValueError("the benchmark matrix is expected to be symmetric")
    del diag, lower, upper

    incoming_counts = np.bincount(neighbours, minlength=n_cells)
    outgoing_counts = np.bincount(owners, minlength=n_cells)
    cell_degree = incoming_counts + outgoing_counts
    row_length = cell_degree[permutation.new_to_old].astype(np.int32)
    packed_begin = np.empty(n_cells, dtype=np.int64)
    packed_begin[0] = 0
    if n_cells > 1:
        np.cumsum(row_length[:-1], out=packed_begin[1:])
    packed_end = packed_begin + row_length
    if int(packed_end[-1]) != 2*n_faces:
        raise ValueError("packed IH1 row ranges do not cover 2*nFaces")
    begin_mod = (packed_begin % 8).astype(np.int8)
    end_mod = (packed_end % 8).astype(np.int8)
    nonempty = row_length > 0
    packed_line_count = np.zeros(n_cells, dtype=np.int32)
    packed_line_count[nonempty] = (
        (packed_end[nonempty] - 1)//8 - packed_begin[nonempty]//8 + 1
    ).astype(np.int32)
    ideal_lines = ((row_length + 7)//8).astype(np.int32)
    extra_lines = packed_line_count - ideal_lines

    # diag_ and packed coeffs_ are separate allocations/namespaces. The
    # denominator and cold fraction are identical to the production metric:
    # all unique coefficient lines in the current row, cold against 32 rows.
    bases = _cache_line_bases([n_cells, 2*n_faces])
    diag_base, packed_base = bases
    def ih1_rows():
        for exec_pos in range(n_cells):
            begin = int(packed_begin[exec_pos])
            end = int(packed_end[exec_pos])
            lines = [diag_base + exec_pos//8]
            if end > begin:
                lines.extend(packed_base + p//8 for p in range(begin, end))
            yield int(permutation.new_to_old[exec_pos]), lines, 1 + end - begin

    locality = _row_locality_records(ih1_rows(), n_cells, 32)

    # Independently track each physical coefficient array. Their union equals
    # total coldCoeffFrac32, while these arrays attribute its numerator.
    diag_cold = np.zeros(n_cells, dtype=np.int8)
    packed_cold_lines = np.zeros(n_cells, dtype=np.int32)
    diag_history: dict[int, int] = {}
    packed_history: dict[int, int] = {}
    diag_recent = deque()
    packed_recent = deque()
    for exec_pos in range(n_cells):
        diag_line = exec_pos//8
        diag_cold[exec_pos] = int(diag_history.get(diag_line, 0) == 0)
        diag_history[diag_line] = diag_history.get(diag_line, 0) + 1
        diag_recent.append(diag_line)
        if len(diag_recent) > 32:
            expired = diag_recent.popleft()
            diag_history[expired] -= 1
            if diag_history[expired] == 0:
                del diag_history[expired]

        begin = int(packed_begin[exec_pos])
        end = int(packed_end[exec_pos])
        line_range = range(begin//8, (end - 1)//8 + 1) if end > begin else range(0)
        packed_cold_lines[exec_pos] = sum(
            1 for line in line_range if packed_history.get(line, 0) == 0
        )
        line_list = list(line_range)
        packed_recent.append(line_list)
        for line in line_list:
            packed_history[line] = packed_history.get(line, 0) + 1
        if len(packed_recent) > 32:
            expired_lines = packed_recent.popleft()
            for line in expired_lines:
                packed_history[line] -= 1
                if packed_history[line] == 0:
                    del packed_history[line]

    diag_frac = diag_cold.astype(np.float64)
    packed_frac = np.divide(
        packed_cold_lines,
        packed_line_count,
        out=np.zeros(n_cells, dtype=np.float64),
        where=packed_line_count != 0,
    )
    combined_cold = diag_cold + packed_cold_lines
    combined_frac = np.divide(
        combined_cold,
        1 + packed_line_count,
        out=np.zeros(n_cells, dtype=np.float64),
    )
    if not np.array_equal(combined_frac, locality["coldCoeffFrac32"]):
        raise AssertionError("component cold fractions disagree with total metric")

    shares_boundary = np.zeros(n_cells, dtype=np.int8)
    shared_coeff_lines = np.zeros(n_cells, dtype=np.int32)
    for exec_pos in range(1, n_cells):
        prev_end = int(packed_end[exec_pos - 1])
        begin = int(packed_begin[exec_pos])
        previous_lines = {diag_base + (exec_pos - 1)//8}
        current_lines = {diag_base + exec_pos//8}
        previous_begin = int(packed_begin[exec_pos - 1])
        if prev_end > previous_begin:
            previous_lines.update(
                packed_base + line
                for line in range(previous_begin//8, (prev_end - 1)//8 + 1)
            )
        if packed_end[exec_pos] > begin:
            current_lines.update(
                packed_base + line
                for line in range(begin//8, (int(packed_end[exec_pos]) - 1)//8 + 1)
            )
        shared_coeff_lines[exec_pos] = len(previous_lines & current_lines)
        if prev_end > int(packed_begin[exec_pos - 1]) and packed_end[exec_pos] > begin:
            prev_last_line = (prev_end - 1)//8
            current_first_line = begin//8
            shares_boundary[exec_pos] = int(prev_last_line == current_first_line)

    fields = {
        "execPos": np.arange(n_cells, dtype=np.int32),
        "rowId": permutation.new_to_old.astype(np.int32, copy=False),
        "packedBegin": packed_begin,
        "packedEnd": packed_end,
        "rowLength": row_length,
        "packedBeginMod8": begin_mod,
        "packedEndMod8": end_mod,
        "packedLineCount": packed_line_count,
        "idealLines": ideal_lines,
        "extraLines": extra_lines,
        "sharesBoundaryLine": shares_boundary,
        "sharedCoeffLinesPrevRow": shared_coeff_lines,
        "diagColdFrac32": diag_frac,
        "packedColdFrac32": packed_frac,
        "diagColdLines32": diag_cold,
        "packedColdLines32": packed_cold_lines,
        "totalCoeffLines": locality["totalCoeffLines"],
        "coldCoeffLines32": locality["coldCoeffLines32"],
        "coldCoeffFrac32": locality["coldCoeffFrac32"],
        "hotCoeffFrac32": locality["hotCoeffFrac32"],
    }
    summary: dict[str, object] = {
        key: _summary(fields[key])
        for key in (
            "rowLength", "packedBeginMod8", "packedEndMod8",
            "packedLineCount", "idealLines", "extraLines",
            "diagColdFrac32", "packedColdFrac32", "coldCoeffFrac32",
            "diagColdLines32", "packedColdLines32",
            "coldCoeffLines32", "totalCoeffLines",
        )
    }
    summary.update({
        "cells": n_cells,
        "internalFaces": n_faces,
        "fractionRowsWithExtraLines": float(np.count_nonzero(extra_lines > 0)/n_cells),
        "sharedBoundaryFraction": float(shares_boundary[1:].mean()) if n_cells > 1 else 0.0,
        "sharedBoundaryColdFrac": {
            str(flag): _summary(fields["coldCoeffFrac32"][shares_boundary == flag])
            for flag in (0, 1)
        },
        "sharedBoundaryPackedColdFrac": {
            str(flag): _summary(fields["packedColdFrac32"][shares_boundary == flag])
            for flag in (0, 1)
        },
        "beginMod8": _group_table(begin_mod, fields["coldCoeffFrac32"], 8),
        "endMod8": _group_table(end_mod, fields["coldCoeffFrac32"], 8),
        "sharingProbabilityByBeginMod8": [
            {
                "beginMod8": mod,
                "count": int(np.count_nonzero(begin_mod == mod)),
                "probability": float(shares_boundary[begin_mod == mod].mean())
                if np.any(begin_mod == mod) else 0.0,
            }
            for mod in range(8)
        ],
        "coldFracByExtraLines": {
            str(extra): {
                "count": int(np.count_nonzero(extra_lines == extra)),
                "mean": float(fields["coldCoeffFrac32"][extra_lines == extra].mean())
                if np.any(extra_lines == extra) else 0.0,
                "p50": _percentile(fields["coldCoeffFrac32"][extra_lines == extra], 0.50),
            }
            for extra in np.unique(extra_lines)
        },
        "beginMod8ColdFracR2": _categorical_r2(begin_mod, fields["coldCoeffFrac32"]),
        "rowLengthPearson": _corr(row_length.astype(np.float64), fields["coldCoeffFrac32"]),
        "packedLineCountPearson": _corr(packed_line_count.astype(np.float64), fields["coldCoeffFrac32"]),
        "extraLinesPearson": _corr(extra_lines.astype(np.float64), fields["coldCoeffFrac32"]),
        "sharesBoundaryLineR2": _categorical_r2(shares_boundary, fields["coldCoeffFrac32"]),
        "rowLengthCategoricalR2": _categorical_r2(row_length, fields["coldCoeffFrac32"]),
        "extraLinesCategoricalR2": _categorical_r2(extra_lines, fields["coldCoeffFrac32"]),
        "sharedCoeffLinesPrevRow": _summary(shared_coeff_lines),
        "sharedCoeffLinesPrevRowNonzeroFraction": float(
            np.count_nonzero(shared_coeff_lines[1:])/max(1, n_cells - 1)
        ),
        "lengthBeginMod8PredictorR2": _pair_group_predictor_r2(
            row_length, begin_mod, fields["coldCoeffFrac32"]
        ),
        "coefficientArrays": ["diag_", "packed coeffs_"],
        "metric": "coldCoeffFrac32",
        "history": 32,
        "cacheLineBytes": 64,
        "coefficientsPerLine": 8,
    })
    return fields, summary


def analyze_ldu(mesh: PolyMeshTopology) -> dict[str, object]:
    n_cells = mesh.n_cells
    n_faces = mesh.n_internal_faces
    owners = np.frombuffer(mesh.owner, dtype=np.int32, count=n_faces)
    diag, lower, upper = synthetic_ldu_coefficients(mesh)
    starts, faces_by_owner = _owner_face_addressing(owners, n_cells)
    bases = _cache_line_bases([diag.size, lower.size, upper.size])
    total_lines = np.empty(n_cells, dtype=np.int32)
    cold_by_array = {
        name: np.empty(n_cells, dtype=np.int32)
        for name in ("diag", "lower", "upper")
    }
    arrays = {
        "diag": (bases[0], diag.size),
        "lower": (bases[1], lower.size),
        "upper": (bases[2], upper.size),
    }
    histories = {name: {} for name in arrays}
    recent = {name: deque() for name in arrays}
    line_touches_by_array = {name: 0 for name in arrays}
    shared_prev = np.zeros(n_cells, dtype=np.int32)
    for cell in range(n_cells):
        face_ids = faces_by_owner[starts[cell]:starts[cell + 1]]
        per_array = {
            "diag": [bases[0] + cell//8],
            "lower": sorted(set(bases[1] + int(face)//8 for face in face_ids)),
            "upper": sorted(set(bases[2] + int(face)//8 for face in face_ids)),
        }
        for name, line_ids in per_array.items():
            line_touches_by_array[name] += len(line_ids)
        combined = set(per_array["diag"] + per_array["lower"] + per_array["upper"])
        total_lines[cell] = len(combined)
        if cell:
            shared_prev[cell] = len(previous_row_lines.intersection(combined))
        previous_row_lines = combined
        for name, (base, length) in arrays.items():
            current = per_array[name]
            history = histories[name]
            cold_by_array[name][cell] = sum(1 for line in current if history.get(line, 0) == 0)
            window = recent[name]
            window.append(current)
            for line in current:
                history[line] = history.get(line, 0) + 1
            if len(window) > 32:
                expired_lines = window.popleft()
                for line in expired_lines:
                    history[line] -= 1
                    if history[line] == 0:
                        del history[line]
    # Array namespaces are disjoint, so these per-array cold-line counts sum
    # exactly to the total cold-line count for each row.
    total_cold = sum(cold_by_array.values(), start=np.zeros(n_cells, dtype=np.int32))
    cold_frac = np.divide(total_cold, total_lines, out=np.zeros(n_cells), where=total_lines != 0)
    return {
        "cells": n_cells,
        "internalFaces": n_faces,
        "coefficientArrays": ["diag", "lower", "upper"],
        "metric": "coldCoeffFrac32",
        "history": 32,
        "totalCoeffLines": _summary(total_lines),
        "coldCoeffLines32": _summary(total_cold),
        "coldCoeffFrac32": _summary(cold_frac),
        "arrayLineTouchFractions": {
            name: float(count/sum(line_touches_by_array.values()))
            for name, count in line_touches_by_array.items()
        },
        "arrayUniqueLineTouches": line_touches_by_array,
        "coldByArray": {name: _summary(values) for name, values in cold_by_array.items()},
        "sharedCoeffLinesPrevRow": _summary(shared_prev),
        "sharedCoeffLinesPrevRowNonzeroFraction": float(np.count_nonzero(shared_prev[1:])/max(1, n_cells - 1)),
        "arrayLineBases": dict(zip(arrays, bases)),
    }


def _write_csv(path: Path, header: list[str], rows: object) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_mesh_analysis(
    name: str,
    mesh: PolyMeshTopology,
    permutation: IHPermutation,
    output_dir: Path,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    fields, ih_summary = analyze_ih1(mesh, permutation)
    ldu_summary = analyze_ldu(mesh)
    prefix = f"{name}_{permutation.variant}"

    row_header = [
        "execPos", "rowId", "packedBegin", "packedEnd", "rowLength",
        "packedBeginMod8", "packedEndMod8", "packedLineCount", "idealLines",
        "extraLines", "sharesBoundaryLine", "sharedCoeffLinesPrevRow", "linesTouched",
        "coldCoeffLines32", "coldCoeffFrac32", "hotCoeffFrac32",
        "diagColdFrac32", "packedColdFrac32",
    ]
    _write_csv(
        output_dir/f"{prefix}_rows.csv",
        row_header,
        zip(*(fields[key] for key in (
            "execPos", "rowId", "packedBegin", "packedEnd", "rowLength",
            "packedBeginMod8", "packedEndMod8", "packedLineCount", "idealLines",
            "extraLines", "sharesBoundaryLine", "sharedCoeffLinesPrevRow", "totalCoeffLines",
            "coldCoeffLines32", "coldCoeffFrac32", "hotCoeffFrac32",
            "diagColdFrac32", "packedColdFrac32",
        ))),
    )

    begin_stats = _group_table(fields["packedBeginMod8"], fields["coldCoeffFrac32"], 8)
    begin_header = ["beginMod8", "count", "rowLengthMean", "rowLengthP50", "rowLengthP90", "coldFracMean", "coldFracP50", "coldFracP90", "coldLinesMean"]
    _write_csv(output_dir/f"{prefix}_begin_mod8.csv", begin_header, (
        (
            mod, int(np.count_nonzero(fields["packedBeginMod8"] == mod)),
            _summary(fields["rowLength"][fields["packedBeginMod8"] == mod])["mean"],
            _summary(fields["rowLength"][fields["packedBeginMod8"] == mod])["p50"],
            _summary(fields["rowLength"][fields["packedBeginMod8"] == mod])["p90"],
            begin_stats[mod]["mean"], begin_stats[mod]["p50"], begin_stats[mod]["p90"],
            float(fields["coldCoeffLines32"][fields["packedBeginMod8"] == mod].mean()),
        ) for mod in range(8)
    ))
    end_stats = _group_table(fields["packedEndMod8"], fields["coldCoeffFrac32"], 8)
    _write_csv(output_dir/f"{prefix}_end_mod8.csv",
               ["endMod8", "count", "coldFracMean", "coldFracP50", "coldFracP90"],
               ((x["group"], x["count"], x["mean"], x["p50"], x["p90"]) for x in end_stats))

    row_lengths = np.unique(fields["rowLength"])
    length_rows = []
    joint_rows = []
    for length in row_lengths:
        selected = fields["rowLength"] == length
        vals = fields["coldCoeffFrac32"][selected]
        mods = fields["packedBeginMod8"][selected]
        summary = _summary(vals)
        length_rows.append((
            int(length), int(np.count_nonzero(selected)), summary["mean"],
            summary["p50"], summary["p90"], *[
                int(np.count_nonzero(mods == mod)) for mod in range(8)
            ],
        ))
        for mod in range(8):
            group = vals[mods == mod]
            joint_rows.append((
                int(length), mod, int(group.size),
                float(group.mean()) if group.size else 0.0,
                _percentile(group, 0.50), _percentile(group, 0.90),
            ))
    _write_csv(
        output_dir/f"{prefix}_row_length.csv",
        ["rowLength", "count", "coldFracMean", "coldFracP50", "coldFracP90"]
        + [f"beginMod8_{mod}" for mod in range(8)],
        length_rows,
    )
    _write_csv(
        output_dir/f"{prefix}_length_begin_mod8.csv",
        ["rowLength", "beginMod8", "count", "coldFracMean", "coldFracP50", "coldFracP90"],
        joint_rows,
    )

    extras = np.unique(fields["extraLines"])
    fragmentation = []
    for extra in extras:
        vals = fields["coldCoeffFrac32"][fields["extraLines"] == extra]
        fragmentation.append((
            int(extra), int(vals.size), float(vals.mean()) if vals.size else 0.0,
            _percentile(vals, 0.50),
        ))
    _write_csv(output_dir/f"{prefix}_line_fragmentation.csv",
               ["extraLines", "count", "coldFracMean", "coldFracP50"], fragmentation)

    summary = {
        "mesh": name,
        "variant": permutation.variant,
        "IH1": ih_summary,
        "LDU": ldu_summary,
        "correlations": {
            "packedBeginMod8CategoricalR2": ih_summary["beginMod8ColdFracR2"],
            "rowLengthPearson": ih_summary["rowLengthPearson"],
            "packedLineCountPearson": ih_summary["packedLineCountPearson"],
            "extraLinesPearson": ih_summary["extraLinesPearson"],
            "rowLengthCategoricalR2": ih_summary["rowLengthCategoricalR2"],
        "extraLinesCategoricalR2": ih_summary["extraLinesCategoricalR2"],
        "rowLengthCategoricalR2": ih_summary["rowLengthCategoricalR2"],
            "sharesBoundaryLineCategoricalR2": ih_summary["sharesBoundaryLineR2"],
            "lengthBeginMod8PredictorR2": ih_summary["lengthBeginMod8PredictorR2"],
        },
    }
    with (output_dir/f"{prefix}_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print("COEFF_LAYOUT_SUMMARY " + json.dumps(summary, sort_keys=True))
    return summary


def parse_named(values: list[str], option: str) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"{option} requires NAME=PATH")
        name, path = value.split("=", 1)
        if name in parsed:
            raise SystemExit(f"duplicate {option} name: {name}")
        parsed[name] = Path(path)
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", action="append", default=[], metavar="NAME=POLYMESH")
    parser.add_argument("--permutation", action="append", default=[], metavar="NAME=IHPERM")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    meshes = parse_named(args.mesh, "--mesh")
    permutations = parse_named(args.permutation, "--permutation")
    if not meshes or meshes.keys() != permutations.keys():
        raise SystemExit("--mesh and --permutation names must match")
    for name in meshes:
        mesh = read_poly_mesh(meshes[name])
        permutation = read_ih_permutation(permutations[name])
        if permutation.variant != "IH1W1024":
            print(f"WARNING mesh={name}: expected IH1W1024, got {permutation.variant}")
        write_mesh_analysis(name, mesh, permutation, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
