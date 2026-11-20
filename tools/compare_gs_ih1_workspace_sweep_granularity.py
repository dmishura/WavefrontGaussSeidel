#!/usr/bin/env python3
"""Compare 128x1, 64x2 and 32x4 GS/IH1 workspace revalidation series."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_summary(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return {(row["mesh"], row["variant"]): row for row in csv.DictReader(stream)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--mode-64x2", type=Path, required=True)
    parser.add_argument("--mode-32x4", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    series = {
        "128x1": read_summary(args.baseline / "summary.csv"),
        "64x2": read_summary(args.mode_64x2 / "summary.csv"),
        "32x4": read_summary(args.mode_32x4 / "summary.csv"),
    }
    keys = sorted(set.union(*(set(rows) for rows in series.values())))
    rows = []
    for mesh, variant in keys:
        record: dict[str, str] = {"mesh": mesh, "variant": variant}
        base = series["128x1"].get((mesh, variant))
        base_ms = float(base["median_ms_sweep"]) if base else None
        for mode in ("128x1", "64x2", "32x4"):
            sample = series[mode].get((mesh, variant))
            if sample is None:
                record[f"median_ms_{mode}"] = ""
                record[f"cv_percent_{mode}"] = ""
                record[f"delta_percent_vs_128x1_{mode}"] = ""
                continue
            median = float(sample["median_ms_sweep"])
            record[f"median_ms_{mode}"] = f"{median:.12g}"
            record[f"cv_percent_{mode}"] = sample["cv_percent"]
            record[f"delta_percent_vs_128x1_{mode}"] = (
                "0" if mode == "128x1" else
                f"{100.0 * (median/base_ms - 1.0):.9g}" if base_ms else ""
            )
        record["samples_each_mode"] = ",".join(
            series[mode].get((mesh, variant), {}).get("samples", "")
            for mode in ("128x1", "64x2", "32x4")
        )
        rows.append(record)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "sweep_granularity_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# GS vs IH1: sweep-call granularity comparison",
        "",
        "All modes perform 128 total sweeps per sample, with continuous psi evolution and the same per-sample reset/warmup policy. Delta is `(mode median / 128x1 median - 1) × 100%`; positive means slower. `GS_matrix_workspace` is the primary GS baseline. `GS_local_allocation_diagnostic` is retained only as an allocation/fault control.",
        "",
        "Coverage: " + "; ".join(
            f"{mode}={len({mesh for mesh, _ in rows})} meshes"
            for mode, rows in series.items()
        ) + ". Missing entries are shown as —. The 32×4 series was stopped at the user's request after stability was confirmed: WD_DamBreak original was partial and WD_DamBreak renumbered had not started.",
        "",
        "## Per mesh and solver arm",
        "",
        "| Mesh | Variant | 128×1 ms (CV%) | 64×2 ms (CV%, Δ%) | 32×4 ms (CV%, Δ%) |",
        "|---|---|---:|---:|---:|",
    ]
    for mesh, variant in keys:
        values = [series[mode].get((mesh, variant)) for mode in ("128x1", "64x2", "32x4")]
        def cell(row: dict[str, str], mode: str) -> str:
            if row is None:
                return "—"
            ms = float(row["median_ms_sweep"])
            cv = float(row["cv_percent"])
            if mode == "128x1":
                return f"{ms:.4f} ({cv:.3f})"
            delta = 100.0*(ms/float(values[0]["median_ms_sweep"])-1.0)
            return f"{ms:.4f} ({cv:.3f}, {delta:+.2f}%)"
        lines.append(
            f"| {mesh} | {variant} | {cell(values[0], '128x1')} | "
            f"{cell(values[1], '64x2')} | {cell(values[2], '32x4')} |"
        )

    lines += [
        "",
        "## Corrected GS sensitivity",
        "",
        "| Mesh | GS 128×1 ms | GS 64×2 ms (Δ%) | GS 32×4 ms (Δ%) |",
        "|---|---:|---:|---:|",
    ]
    for mesh in sorted({key[0] for key in keys}):
        key = (mesh, "GS_matrix_workspace")
        values = [series[mode].get(key) for mode in ("128x1", "64x2", "32x4")]
        if values[0] is None or values[1] is None:
            continue
        base = float(values[0]["median_ms_sweep"])
        mode_32 = (
            f"{float(values[2]['median_ms_sweep']):.4f} "
            f"({100.0*(float(values[2]['median_ms_sweep'])/base-1):+.2f}%)"
            if values[2] is not None else "—"
        )
        lines.append(
            f"| {mesh} | {base:.4f} | {float(values[1]['median_ms_sweep']):.4f} "
            f"({100.0*(float(values[1]['median_ms_sweep'])/base-1):+.2f}%) | "
            f"{mode_32} |"
        )
    lines += [
        "",
        "CV describes within-series variation, not uncertainty between independently collected series. Differences comparable to the CVs should be treated as no meaningful change. These measurements isolate API call grouping while preserving the total sweep count; they do not compare a single 128-sweep call or a different psi evolution.",
        "",
    ]
    (args.output_dir / "sweep_granularity_comparison.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
