#!/usr/bin/env python3
"""Offline check of W5's first-64 W4_B upper-edge decision signal."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path


CASES = {
    "MotorBike": Path(
        "benchmark-results/ih1w5-oneshot/MotorBike_L0/diagnostics/"
        "motorBike_W5_chunks.csv"
    ),
    "MTBHPC_small_renumbered": Path(
        "benchmark-results/ih1w5-oneshot/MTBHPC_renumbered_L0/diagnostics/"
        "MTBHPC_renumbered_W5_chunks.csv"
    ),
    "WD_DamBreak_original": Path(
        "benchmark-results/ih1w5-oneshot/WD_DamBreak_original_L0/diagnostics/"
        "WD_DamBreak_original_W5_chunks.csv"
    ),
}


def load_chunks(path: Path) -> list[dict[str, int]]:
    with path.open(newline="") as stream:
        rows = [
            {
                "chunkIndex": int(row["chunkIndex"]),
                "readySizeBefore": int(row["readySize"]),
                "chosenCut": int(row["chosenCut"]),
                "processedCellsBefore": int(row["processedCellsBefore"]),
            }
            for row in csv.DictReader(stream)
        ]
    for row in rows:
        if row["chosenCut"] > row["readySizeBefore"]:
            raise ValueError(
                f"chunk cut exceeds ready size in {path}: {row}"
            )
    return rows


def analyze(mesh: str, chunks: list[dict[str, int]]) -> dict[str, object]:
    eligible = [row for row in chunks if row["readySizeBefore"] > 2048]
    for row in eligible:
        row["q"] = (row["chosenCut"] - 512) / (2048 - 512)
        row["upper"] = int(row["q"] >= 0.90)
        row["mesh"] = mesh

    first64 = eligible[:64]
    complete = len(first64) == 64
    upper_count = sum(row["upper"] for row in first64)
    decision = (
        "INSUFFICIENT_SAMPLES"
        if not complete
        else "EXPAND_8192"
        if upper_count >= 48
        else "KEEP_2048"
    )
    result: dict[str, object] = {
        "mesh": mesh,
        "chunks": chunks,
        "eligible": eligible,
        "first64": first64,
        "complete": complete,
        "upper_count": upper_count,
        "decision": decision,
        "max_ready": max(row["readySizeBefore"] for row in chunks),
        "strict_count": len(eligible),
        "chunk_bound_ok": all(
            row["chosenCut"] <= row["readySizeBefore"] for row in chunks
        ),
    }
    if complete:
        first = first64[0]
        last = first64[-1]
        ready = [row["readySizeBefore"] for row in first64]
        result.update(
            first_eligible_chunk=first["chunkIndex"],
            processed_first=first["processedCellsBefore"],
            ready_first=first["readySizeBefore"],
            decision_chunk=last["chunkIndex"],
            processed_decision=last["processedCellsBefore"] + last["chosenCut"],
            ready_min=min(ready),
            ready_median=statistics.median(ready),
            ready_max=max(ready),
            upper_fraction=upper_count / 64,
            threshold_40="EXPAND_8192" if upper_count >= 40 else "KEEP_2048",
            threshold_48="EXPAND_8192" if upper_count >= 48 else "KEEP_2048",
            threshold_56="EXPAND_8192" if upper_count >= 56 else "KEEP_2048",
            cumulative={n: sum(row["upper"] for row in first64[:n]) for n in (16, 32, 48, 64)},
        )
    windows = []
    for begin in (0, 64, 128, 192):
        window = eligible[begin : begin + 64]
        windows.append(
            sum(row["upper"] for row in window) / 64
            if len(window) == 64
            else None
        )
    result["window_fractions"] = windows
    result["overall_upper_fraction"] = (
        sum(row["upper"] for row in eligible) / len(eligible)
        if eligible
        else None
    )
    return result


def fmt(value: object) -> str:
    if value is None:
        return "INSUFFICIENT"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("benchmark-results/w5-early-decision"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    results = []
    for mesh, path in CASES.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        results.append(analyze(mesh, load_chunks(path)))

    trace_path = args.output / "first_256_eligible_chunks.csv"
    columns = (
        "mesh", "chunkIndex", "readySizeBefore", "chosenCut", "q", "upper",
        "processedCellsBefore",
    )
    with trace_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for result in results:
            writer.writerows(
                {column: row[column] for column in columns}
                for row in result["eligible"][:256]
            )

    summary_path = args.output / "summary.csv"
    fields = (
        "mesh", "firstEligibleChunk", "processedCellsFirstEligible",
        "readySizeFirstEligible", "decisionChunk", "processedCellsAtDecision",
        "fractionProcessed", "readyMin", "readyMedian", "readyMax",
        "upperCount64", "upperFraction64", "decision", "threshold40",
        "threshold48", "threshold56", "upper1_64", "upper65_128",
        "upper129_192", "upper193_256", "overallUpperFraction",
        "overallStrictChunks", "maxReadySizeBefore", "maxW4_EXT8KReadySize",
        "chunkBoundCheck",
    )
    with summary_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in results:
            first64 = r["first64"]
            complete = r["complete"]
            windows = r["window_fractions"]
            writer.writerow(
                {
                    "mesh": r["mesh"],
                    "firstEligibleChunk": r.get("first_eligible_chunk", "NA"),
                    "processedCellsFirstEligible": r.get("processed_first", "NA"),
                    "readySizeFirstEligible": r.get("ready_first", "NA"),
                    "decisionChunk": r.get("decision_chunk", "NA"),
                    "processedCellsAtDecision": r.get("processed_decision", "NA"),
                    "fractionProcessed": (
                        r["processed_decision"]
                        / (
                            r["chunks"][-1]["processedCellsBefore"]
                            + r["chunks"][-1]["chosenCut"]
                        )
                        if complete
                        else "NA"
                    ),
                    "readyMin": r.get("ready_min", "NA"),
                    "readyMedian": r.get("ready_median", "NA"),
                    "readyMax": r.get("ready_max", "NA"),
                    "upperCount64": r["upper_count"] if complete else "NA",
                    "upperFraction64": r.get("upper_fraction", "NA"),
                    "decision": r["decision"],
                    "threshold40": r.get("threshold_40", "INSUFFICIENT_SAMPLES"),
                    "threshold48": r.get("threshold_48", "INSUFFICIENT_SAMPLES"),
                    "threshold56": r.get("threshold_56", "INSUFFICIENT_SAMPLES"),
                    "upper1_64": windows[0],
                    "upper65_128": windows[1],
                    "upper129_192": windows[2],
                    "upper193_256": windows[3],
                    "overallUpperFraction": r["overall_upper_fraction"],
                    "overallStrictChunks": r["strict_count"],
                    "maxReadySizeBefore": r["max_ready"],
                    "maxW4_EXT8KReadySize": "NA (no saved trace)",
                    "chunkBoundCheck": "PASS" if r["chunk_bound_ok"] else "FAIL",
                }
            )

    report_path = args.output / "report.md"
    with report_path.open("w") as report:
        report.write("# W5 early-decision offline validation\n\n")
        report.write("Eligible is defined only by `readySizeBefore > 2048`; q is `(chosenCut - 512) / 1536`; upper means `q >= 0.90`. Traces are the saved W5 permutations, which were verified identical to W4_B in all three cases. No timed runs were performed.\n\n")
        report.write("## First 64 eligible chunks\n\n| Mesh | First eligible chunk | Decision chunk | Processed % | Ready min/median/max | Upper / 64 | Decision |\n|---|---:|---:|---:|---:|---:|---|\n")
        for r in results:
            if r["complete"]:
                report.write(
                    f"| {r['mesh']} | {r['first_eligible_chunk']} "
                    f"| {r['decision_chunk']} | "
                    f"{100*r['processed_decision']/(r['chunks'][-1]['processedCellsBefore'] + r['chunks'][-1]['chosenCut']):.2f}% "
                    f"| {r['ready_min']} / {r['ready_median']} / {r['ready_max']} "
                    f"| {r['upper_count']} / 64 ({100*r['upper_fraction']:.2f}%) "
                    f"| {r['decision']} |\n"
                )
            else:
                report.write(f"| {r['mesh']} | INSUFFICIENT | INSUFFICIENT | NA | NA | {len(r['eligible'])} / 64 | INSUFFICIENT_SAMPLES |\n")
        report.write("\n## Window stability\n\n| Mesh | 1–64 | 65–128 | 129–192 | 193–256 | Overall strict |\n|---|---:|---:|---:|---:|---:|\n")
        for r in results:
            report.write(
                f"| {r['mesh']} | "
                + " | ".join(fmt(value) for value in r["window_fractions"])
                + f" | {fmt(r['overall_upper_fraction'])} ({r['strict_count']} chunks) |\n"
            )
        report.write("\n## Threshold sensitivity and cumulative counts\n\n| Mesh | 40/64 | 48/64 | 56/64 | Upper counts at 16 / 32 / 48 / 64 |\n|---|---|---|---|---|\n")
        for r in results:
            report.write(
                f"| {r['mesh']} | {r.get('threshold_40', 'INSUFFICIENT_SAMPLES')} "
                f"| {r.get('threshold_48', 'INSUFFICIENT_SAMPLES')} "
                f"| {r.get('threshold_56', 'INSUFFICIENT_SAMPLES')} | "
                + (" / ".join(str(r["cumulative"][n]) for n in (16, 32, 48, 64)) if r["complete"] else "INSUFFICIENT")
                + " |\n"
            )
        report.write("\n## Frontier sizes and checks\n\n| Mesh | Max W4_B ready size | FULL_RANGE_STRICT chunks | W4_EXT8K max ready | Cut ≤ ready check |\n|---|---:|---:|---|---|\n")
        for r in results:
            report.write(f"| {r['mesh']} | {r['max_ready']} | {r['strict_count']} | Not available in saved traces | {'PASS' if r['chunk_bound_ok'] else 'FAIL'} |\n")
        report.write("\n`W4_EXT8K` max ready size was not saved in the existing benchmark artifacts, so it is marked unavailable rather than inferred. The 64-sample decision point is the 64th eligible chunk; processed cells at that point include that chunk.\n\n")
        report.write("## Answer\n\n")
        wd = next(r for r in results if r["mesh"] == "WD_DamBreak_original")
        if wd["complete"] and wd["upper_count"] >= 48:
            report.write("The first 64 eligible WD chunks meet 48/64 despite the old W5 ready-size warmup having prevented observation. ")
        else:
            report.write("WD does not meet 48/64 in the first 64 eligible chunks (or has fewer than 64), so removing the frontier-ratio warmup is not supported by this check. ")
        report.write("See the measured window and threshold tables above for whether MotorBike/MTBHPC remain below the threshold and whether later windows retain the classification. This is offline evidence only; W5 was not changed and no benchmark was run.\n")

    print(f"summary={summary_path}")
    print(f"first256={trace_path}")
    print(f"report={report_path}")
    for r in results:
        print(
            r["mesh"],
            "strict_chunks=", r["strict_count"],
            "max_ready=", r["max_ready"],
            "first64_upper=", f"{r['upper_count']}/64" if r["complete"] else f"{len(r['eligible'])}/64 insufficient",
            "windows=", ",".join(fmt(x) for x in r["window_fractions"]),
            "overall=", fmt(r["overall_upper_fraction"]),
            "decision=", r["decision"],
            "chunk_bound=", r["chunk_bound_ok"],
        )


if __name__ == "__main__":
    main()
