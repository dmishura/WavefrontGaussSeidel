#!/usr/bin/env python3
"""Recompute packed-IH1 coefficient line locality for controlled base phases.

Input rows are the execution-ordered per-row records emitted by
analyze_coefficient_layout.py. Each row's packed coefficient interval is
contiguous, while rows themselves are visited in the IH1 permutation order.
The previous 32 executed rows are tracked exactly with a rolling line refcount.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, deque
import json
from pathlib import Path
import re
import statistics

import numpy as np


def percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    return sorted_values[int(fraction * (len(sorted_values) - 1))]


def analyze_phase(
    rows_path: Path, coeff_phase: int, diag_phase: int, collect_groups: bool = False
) -> dict[str, object]:
    history: Counter[int] = Counter()
    recent: deque[list[int]] = deque()
    fractions: list[float] = []
    phase_groups: list[list[float]] = [[] for _ in range(8)]
    packed_cold_counts: list[int] = []
    extra_rows = 0
    sharing_rows = 0
    row_count = 0
    previous_end: int | None = None

    with rows_path.open(newline="") as source:
        reader = csv.DictReader(source)
        for record in reader:
            pos = int(record["execPos"])
            begin = int(record["packedBegin"])
            end = int(record["packedEnd"])
            length = end - begin

            # Separate array namespaces: negative ids are diag lines; packed
            # lines are nonnegative. Only physical phase varies in this sweep.
            diag_line = -1 - (diag_phase + pos) // 8
            if length:
                first_line = (coeff_phase + begin) // 8
                last_line = (coeff_phase + end - 1) // 8
                packed_lines = list(range(first_line, last_line + 1))
            else:
                packed_lines = []
            row_lines = [diag_line, *packed_lines]
            cold_count = sum(history.get(line, 0) == 0 for line in row_lines)
            packed_cold = sum(history.get(line, 0) == 0 for line in packed_lines)
            cold_fraction = cold_count / len(row_lines) if row_lines else 0.0
            fractions.append(cold_fraction)
            if collect_groups:
                phase_groups[(coeff_phase + begin) % 8].append(cold_fraction)
            packed_cold_counts.append(packed_cold)

            packed_line_count = len(packed_lines)
            ideal_lines = (length + 7) // 8
            extra_rows += int(packed_line_count - ideal_lines > 0)
            if previous_end is not None and length:
                previous_last_line = (coeff_phase + previous_end - 1) // 8
                sharing_rows += int(previous_last_line == first_line)
            previous_end = end

            recent.append(row_lines)
            for line in row_lines:
                history[line] += 1
            if len(recent) > 32:
                expired = recent.popleft()
                for line in expired:
                    history[line] -= 1
                    if history[line] == 0:
                        del history[line]
            row_count += 1

    fractions.sort()
    packed_cold_mean = statistics.fmean(packed_cold_counts) if packed_cold_counts else 0.0
    result: dict[str, object] = {
        "rows": row_count,
        "cold_mean": statistics.fmean(fractions) if fractions else 0.0,
        "cold_p50": percentile(fractions, 0.50),
        "cold_p90": percentile(fractions, 0.90),
        "cold_p99": percentile(fractions, 0.99),
        "packed_cold_lines_mean": packed_cold_mean,
        "extra_lines_fraction": extra_rows / row_count if row_count else 0.0,
        "boundary_sharing_fraction": sharing_rows / max(1, row_count - 1),
    }
    if collect_groups:
        result["physical_begin_phase_groups"] = [
            {
                "physicalBeginPhase": group,
                "count": len(values),
                "cold_mean": statistics.fmean(values) if values else 0.0,
                "cold_p50": percentile(sorted(values), 0.50),
                "cold_p90": percentile(sorted(values), 0.90),
            }
            for group, values in enumerate(phase_groups)
        ]
    return result


def read_runtime(summary_path: Path) -> dict[str, dict[str, float]]:
    result = {}
    with summary_path.open(newline="") as source:
        for row in csv.DictReader(source):
            result[row["solver"]] = {
                "median_ms": float(row["real_median_seconds"]) * 1000,
                "cv_percent": float(row["real_cv_percent"]),
                "repetitions": int(row["completed_repetitions"]),
            }
    return result


def read_base_phase(log_root: Path, mesh: str) -> tuple[int, int, int]:
    pattern = re.compile(
        rf"COEFF_PHASE_BASE mesh={re.escape(mesh)} sizeofScalar=(\d+) "
        r".*?coeffs\.mod64=(\d+) coeffs\.phaseElems=(\d+) "
        r"diag\.data=.*?diag\.mod64=(\d+) diag\.phaseElems=(\d+)"
    )
    candidates = [log_root] if log_root.is_file() else sorted(log_root.rglob("*.log"))
    for log_path in candidates:
        for line in log_path.read_text(errors="replace").splitlines():
            match = pattern.search(line)
            if match:
                scalar_size, coeff_mod, coeff_phase, diag_mod, diag_phase = map(int, match.groups())
                if scalar_size != 8 or coeff_mod != coeff_phase * scalar_size or diag_mod != diag_phase * scalar_size:
                    raise ValueError(f"unexpected scalar/base phase in {line}")
                return scalar_size, coeff_phase, diag_phase
    raise ValueError(f"no production base address record for {mesh} under {log_root}")


def analyze_mesh(label: str, result_dir: Path, row_path: Path, base_log: Path, output_dir: Path) -> list[dict[str, object]]:
    runtime = read_runtime(result_dir / "summary.csv")
    scalar_size, production_coeff_phase, diag_phase = read_base_phase(base_log, label)
    if scalar_size != 8:
        raise ValueError("this analysis assumes double coefficients")

    results: list[dict[str, object]] = []
    for offset in range(8):
        if f"Offset{offset}" not in runtime:
            raise ValueError(f"missing Offset{offset} benchmark in {result_dir}")
        locality = analyze_phase(
            row_path, offset, diag_phase, collect_groups=(offset == production_coeff_phase)
        )
        results.append({
            "mesh": label,
            "variant": f"Offset{offset}",
            "offsetElems": offset,
            "addressMod64": offset * scalar_size,
            **runtime[f"Offset{offset}"],
            **locality,
        })

    # Production is a separate actual-vector benchmark. Its modeled locality
    # equals the controlled phase matching its measured coeffs_ address phase.
    production = dict(results[production_coeff_phase])
    production.update({
        "variant": "Production",
        "offsetElems": production_coeff_phase,
        "addressMod64": production_coeff_phase * scalar_size,
        **runtime["Production"],
    })
    results.append(production)

    x = [float(row["median_ms"]) for row in results[:8]]
    correlations = {}
    for metric in ("cold_mean", "packed_cold_lines_mean", "extra_lines_fraction", "boundary_sharing_fraction"):
        y = [float(row[metric]) for row in results[:8]]
        correlations[metric] = (
            float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) and np.ptp(y) else 0.0
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = output_dir / f"{label}_phase_locality.csv"
    columns = ["mesh", "variant", "offsetElems", "addressMod64", "median_ms", "cv_percent", "repetitions", "cold_mean", "cold_p50", "cold_p90", "cold_p99", "packed_cold_lines_mean", "extra_lines_fraction", "boundary_sharing_fraction", "rows"]
    with out_csv.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in results)

    phase_groups = results[production_coeff_phase].get("physical_begin_phase_groups")
    if phase_groups:
        group_csv = output_dir / f"{label}_physical_begin_phase_groups.csv"
        with group_csv.open("w", newline="") as target:
            writer = csv.DictWriter(
                target,
                fieldnames=("physicalBeginPhase", "count", "cold_mean", "cold_p50", "cold_p90"),
            )
            writer.writeheader()
            writer.writerows(phase_groups)

    print(
        f"[{label}] scalarBytes=8 coeffsPhase={production_coeff_phase} "
        f"diagPhase={diag_phase} correlations={correlations}"
    )
    print("runtime order: " + " ".join(f"{r['variant']}={r['median_ms']:.6f}" for r in sorted(results[:8], key=lambda r: float(r["median_ms"]))))
    print("cold order:    " + " ".join(f"{r['variant']}={r['cold_mean']:.6f}" for r in sorted(results[:8], key=lambda r: float(r["cold_mean"]))))
    print(f"wrote {out_csv}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark-results/ih1-coeff-phase/analysis"))
    parser.add_argument("--results-root", type=Path, default=Path("benchmark-results/ih1-coeff-phase"))
    parser.add_argument("--locality-root", type=Path, default=Path("analysis-results/coefficient-locality/coeff-layout"))
    parser.add_argument("--log-root", type=Path, default=Path("benchmark-results/ih1-coeff-phase"))
    args = parser.parse_args()
    specs = [
        ("MotorBike", "MotorBike", "MotorBike_IH1W1024_rows.csv", "MotorBike-runner.log"),
        ("AHBody_original", "AHBody_original", "AHBody_original_IH1W1024_rows.csv", "AHBody_original-runner.log"),
    ]
    all_results = []
    for label, folder, rows_file, log_file in specs:
        all_results.extend(analyze_mesh(
            label,
            args.results_root / folder,
            args.locality_root / rows_file,
        args.results_root / folder,
            args.output_dir,
        ))
    (args.output_dir / "analysis.json").write_text(json.dumps(all_results, indent=2) + "\n")


if __name__ == "__main__":
    main()
