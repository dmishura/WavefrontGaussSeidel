#!/usr/bin/env python3
"""Summarize endpoint-corrected W4 gap-search feedback traces."""

import argparse
import csv
import math
import statistics
from pathlib import Path


MESHES = ("MotorBike", "MTBHPC_small_renumbered", "WD_DamBreak_original")
PROFILES = ("W4_A", "W4_B", "W4_C", "W4_EXT4K", "W4_EXT8K")


def number(row, key):
    value = row[key]
    return float(value) if value and value != "NA" else None


def pct(n, d):
    return 100.0 * n / d if d else math.nan


def q(values, fraction):
    values = sorted(values)
    if not values:
        return math.nan
    pos = fraction * (len(values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def fmt(value, digits=3):
    return "NA" if not math.isfinite(value) else f"{value:.{digits}f}"


def read_trace(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("readySizeBefore", "minWidth", "targetWidth", "maxWidth",
                    "effectiveSearchLo", "effectiveSearchHi", "chosenChunkSize",
                    "selectedGap", "fullRangeStrict", "readySizeEqualsMax",
                    "selectedGapTieCount", "candidateGapCount", "selectedGapQuartile",
                    "chosenCut", "maxWidth", "minWidth",
                    "bestGapInside", "bestGapAfterWindow", "positionBestGapAfterWindow",
                    "medianGap", "p90Gap", "maxGapQ1", "maxGapQ2", "maxGapQ3", "maxGapQ4"):
            row[key] = int(row[key])
        for key in ("q_nominal", "q_effective", "tieFraction", "gapContrastMedian",
                    "gapContrastP90", "ratioAfterInside"):
            row[key] = number(row, key)
    return rows


def summarize(rows):
    nominal = [r for r in rows if r["category"] == "FULL_RANGE_NOMINAL"]
    strict = [r for r in nominal if r["fullRangeStrict"] == 1]
    atmaxready = [r for r in nominal if r["readySizeEqualsMax"] == 1]
    qnom = [r["q_nominal"] for r in nominal if r["q_nominal"] is not None]
    qeff = [r["q_effective"] for r in nominal if r["q_effective"] is not None]
    info = [r for r in nominal if r["selectedGap"] > r["medianGap"]
            and r["selectedGap"] > 1 and (r["tieFraction"] or 0) < .25]
    flat = [r for r in nominal if r not in info]

    def frac(rows_, pred):
        return pct(sum(bool(pred(r)) for r in rows_), len(rows_))

    lower = [v for v in qnom if v < .25]
    upper = [v for v in qnom if v >= .75]
    halves = [v >= .5 for v in qnom]
    same_half = pct(sum(a == b for a, b in zip(halves, halves[1:])), max(0, len(halves)-1))
    runs = []
    if halves:
        current = 1
        for a, b in zip(halves, halves[1:]):
            if a == b:
                current += 1
            else:
                runs.append((a, current))
                current = 1
        runs.append((halves[-1], current))
    upper_runs = [length for is_upper, length in runs if is_upper]
    lower_runs = [length for is_upper, length in runs if not is_upper]

    # Recompute rolling means over FULL_RANGE_NOMINAL chunks only.
    rolling8, rolling32 = [], []
    for i in range(len(qnom)):
        rolling8.append(statistics.mean(qnom[max(0, i-7):i+1]))
        rolling32.append(statistics.mean(qnom[max(0, i-31):i+1]))

    # Quartile of the selected max-gap location, and gap pressure by quartile.
    qhits = [sum(r["selectedGapQuartile"] == k for r in nominal) for k in range(4)]
    qhitpct = [pct(x, len(nominal)) for x in qhits]
    qmax = []
    for k in range(1, 5):
        vals = [r[f"maxGapQ{k}"] for r in nominal]
        qmax.append(statistics.mean(vals) if vals else math.nan)

    after = [r for r in strict if r["bestGapAfterWindow"] >= 0]
    after_gt = frac(after, lambda r: r["bestGapAfterWindow"] > r["bestGapInside"])
    ratio = [r["ratioAfterInside"] for r in after if r["ratioAfterInside"] is not None]
    atmax_strict = frac(strict, lambda r: r["chosenCut"] == r["maxWidth"])

    return {
        "chunks": len(rows), "nominal_n": len(nominal), "strict_n": len(strict),
        "ready_eq_max_n": len(atmaxready),
        "nominal_pct": pct(len(nominal), len(rows)),
        "strict_pct": pct(len(strict), len(rows)),
        "ready_eq_max_pct": pct(len(atmaxready), len(rows)),
        "qnom_p25": q(qnom, .25), "qnom_p50": q(qnom, .5), "qnom_p75": q(qnom, .75),
        "qnom_p90": q(qnom, .9),
        "qeff_p25": q(qeff, .25), "qeff_p50": q(qeff, .5), "qeff_p75": q(qeff, .75),
        "qeff_p90": q(qeff, .9),
        "nominal_upper25_pct": frac(nominal, lambda r: r["q_nominal"] is not None and r["q_nominal"] >= .75),
        "nominal_q_ge_90_pct": frac(nominal, lambda r: r["q_nominal"] is not None and r["q_nominal"] >= .9),
        "effective_upper10_nominal_pct": frac(nominal, lambda r: r["q_effective"] is not None and r["q_effective"] >= .9),
        "exact_max_strict_pct": atmax_strict,
        "qeff_strict_p50": q([r["q_effective"] for r in strict if r["q_effective"] is not None], .5),
        "qeff_strict_p75": q([r["q_effective"] for r in strict if r["q_effective"] is not None], .75),
        "qeff_strict_p90": q([r["q_effective"] for r in strict if r["q_effective"] is not None], .9),
        "qeff_upper10_strict_pct": frac(strict, lambda r: r["q_effective"] is not None and r["q_effective"] >= .9),
        "qeff_exact1_strict_pct": frac(strict, lambda r: r["q_effective"] == 1.0),
        "info_n": len(info), "info_qnom_median": q([r["q_nominal"] for r in info if r["q_nominal"] is not None], .5),
        "info_upper25_pct": frac(info, lambda r: r["q_nominal"] is not None and r["q_nominal"] >= .75),
        "flat_n": len(flat), "flat_qnom_median": q([r["q_nominal"] for r in flat if r["q_nominal"] is not None], .5),
        "same_half_pct": same_half,
        "lower_run_mean": statistics.mean(lower_runs) if lower_runs else math.nan,
        "upper_run_mean": statistics.mean(upper_runs) if upper_runs else math.nan,
        "rolling8_mean": statistics.mean(rolling8) if rolling8 else math.nan,
        "rolling32_mean": statistics.mean(rolling32) if rolling32 else math.nan,
        "qhit_q1_pct": qhitpct[0], "qhit_q2_pct": qhitpct[1],
        "qhit_q3_pct": qhitpct[2], "qhit_q4_pct": qhitpct[3],
        "mean_maxgap_q1": qmax[0], "mean_maxgap_q2": qmax[1],
        "mean_maxgap_q3": qmax[2], "mean_maxgap_q4": qmax[3],
        "lookahead_n": len(after), "lookahead_after_gt_inside_pct": after_gt,
        "lookahead_ratio_median": q(ratio, .5),
        "chunk_mean": statistics.mean(r["chosenChunkSize"] for r in rows),
        "chunk_p50": q([r["chosenChunkSize"] for r in rows], .5),
        "chunk_p90": q([r["chosenChunkSize"] for r in rows], .9),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("analysis-results/w4-feedback-signal"))
    args = parser.parse_args()
    out_rows = []
    for mesh in MESHES:
        for profile in PROFILES:
            trace = args.root / mesh / f"{mesh}_{profile}_chunks.csv"
            stats = summarize(read_trace(trace))
            out_rows.append({"mesh": mesh, "profile": profile, **stats})

    columns = list(out_rows[0])
    with (args.root / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(out_rows)

    lines = [
        "# W4 gap-search feedback signal (endpoint-corrected)", "",
        "W4 semantics are read from `src/WavefrontGaussSeidel.C`: sorted `ready`; candidate `cut=c` is the gap `ready[c]-ready[c-1]`; candidate interval is `[minWidth, min(maxWidth, readySize-1)]`; choose the largest gap, retaining the earliest tie; emit the ascending prefix and release successors only after the whole chunk. `targetWidth` is diagnostic/non-operative.", "",
        "`FULL_RANGE_NOMINAL` means readySize >= maxWidth. `FULL_RANGE_STRICT` means readySize > maxWidth. If readySize == maxWidth, `cut=maxWidth` is unavailable; effective upper candidate is maxWidth-1. `q_nominal` is relative to configured bounds; `q_effective` is relative to available candidates.", "",
        "| Mesh | Profile | FULL nominal | FULL strict | ready=max | q_nom P25/P50/P75 | q_eff P25/P50/P75 (nominal) | nominal upper25 | effective upper10 (nominal) | q_eff P50/P75/P90 (strict) | effective upper10 (strict) | q_eff=1 (strict) | exact max (strict) | info q50 / upper25 | same-half | mean upper run | rolling q mean 8/32 | after-window > inside |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in out_rows:
        qn = "/".join(fmt(r[f"qnom_p{x}"]) for x in (25, 50, 75))
        qe = "/".join(fmt(r[f"qeff_p{x}"]) for x in (25, 50, 75))
        qes = "/".join(fmt(r[f"qeff_strict_p{x}"]) for x in (50, 75, 90))
        inf = f"{fmt(r['info_qnom_median'])} / {fmt(r['info_upper25_pct'])}% (n={r['info_n']})"
        rolling = f"{fmt(r['rolling8_mean'])}/{fmt(r['rolling32_mean'])}"
        lines.append(f"| {r['mesh']} | {r['profile']} | {fmt(r['nominal_pct'],1)}% | {fmt(r['strict_pct'],1)}% | {fmt(r['ready_eq_max_pct'],2)}% | {qn} | {qe} | {fmt(r['nominal_upper25_pct'],1)}% | {fmt(r['effective_upper10_nominal_pct'],1)}% | {qes} | {fmt(r['qeff_upper10_strict_pct'],1)}% | {fmt(r['qeff_exact1_strict_pct'],2)}% | {fmt(r['exact_max_strict_pct'],2)}% | {inf} | {fmt(r['same_half_pct'],1)}% | {fmt(r['upper_run_mean'],2)} | {rolling} | {fmt(r['lookahead_after_gt_inside_pct'],1)}% |")
    lines += ["", "## Edge pressure and persistence", "",
              "Selected-gap quartile percentages and per-quartile mean strongest gap are in `summary.csv`. Persistence is computed over nominal-full chunks only; same-half means adjacent q values stay in the same nominal half. Look-ahead compares the maximum gap immediately after the configured maxWidth position (up to 256 candidate positions) against the maximum inside the legal W4 window; look-ahead is diagnostic only and never affects selection.", "",
              "## Context (previous measurements; no new timings)", "",
              "Known fixed-width context: MotorBike optimum was around W768; MTBHPC_small_renumbered around W1792; WD_DamBreak original continued improving through W8192 in the tested range. The WD W4 causal control showed W4_SEQUENCE_EXACT reproducing W4 runtime while same-size decorrelated sequences were about 8.5% slower; earlier boundary-only metrics did not explain that effect.", ""]
    (args.root / "report.md").write_text("\n".join(lines))
    print(f"wrote {args.root / 'summary.csv'}")
    print(f"wrote {args.root / 'report.md'}")


if __name__ == "__main__":
    main()
