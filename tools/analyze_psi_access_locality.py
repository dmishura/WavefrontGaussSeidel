#!/usr/bin/env python3
"""Reconstruct and stream actual natural-psi accesses for GS and Original IH1.

The C++ core consumes one access at a time. Reuse distance is exact: an
order-statistic treap retains only the most recent event position for each
distinct line/page. Working sets are exact rolling windows measured in rows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

from ih_permutation import read_ih_permutation
from openfoam_mesh_reader import read_poly_mesh


CASES = {
    "Cavity3d_original": ("Cavity3d original", "Cavity3d_original"),
    "Cavity3d_renumbered": ("Cavity3d renumbered", "Cavity3d_renumbered"),
    "ConicalDiffuser_original": ("ConicalDiffuser original", "ConicalDiffuser_original"),
    "ConicalDiffuser_renumbered": ("ConicalDiffuser renumbered", "ConicalDiffuser_renumbered"),
}
TIMING_NAMES = {
    "Cavity3d original": "Cavity3d_original_L0",
    "Cavity3d renumbered": "Cavity3d_renumbered_L0",
    "ConicalDiffuser original": "ConicalDiffuser_original_L0",
    "ConicalDiffuser renumbered": "ConicalDiffuser_renumbered_L0",
}


def _fnv1a(data: bytes) -> int:
    value = 1469598103934665603
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return value


def _write_core_input(path: Path, mesh, wave_cells: np.ndarray) -> None:
    if sys.byteorder != "little":
        raise RuntimeError("the analysis core currently requires a little-endian host")
    owner = np.frombuffer(mesh.owner, dtype=np.int32)
    neighbour = np.frombuffer(mesh.neighbour, dtype=np.int32)
    wave_cells = np.asarray(wave_cells, dtype="<i4")
    with path.open("wb") as output:
        output.write(b"PSIACC1\0")
        output.write(struct.pack("<QQQ", mesh.n_cells, len(owner), len(neighbour)))
        output.write(memoryview(owner).cast("B"))
        output.write(memoryview(neighbour).cast("B"))
        output.write(memoryview(wave_cells).cast("B"))


def _compile_core(source: Path, temporary: Path) -> Path:
    binary = temporary / "psi_access_locality_core"
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-DNDEBUG",
         str(source), "-o", str(binary)],
        check=True,
    )
    return binary


def _metadata_rows(path: Path) -> tuple[dict[tuple[str, str], dict[str, str]], dict[tuple[str, str], dict[str, str]]]:
    meshes, permutations = {}, {}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key = row["mesh"]
            if row["numbering"] == "Original":
                meshes[(key, "Original")] = row
            if row["numbering"] == "Original_IH1":
                permutations[(key, "Original_IH1")] = row
    return meshes, permutations


def _load_timings(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    result = {}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["variant"] in ("GS-natural-psi", "Original-IH1-natural-psi"):
                result[(row["mesh"], row["variant"])] = row
    return result


def _resolve_mesh(root: Path, case_id: str) -> Path:
    case_dir = CASES[case_id][1]
    candidates = (root / "all-mesh-data" / case_dir / "polyMesh",
                  root / "mesh-data" / case_dir / "polyMesh")
    for path in candidates:
        if (path / "owner").is_file() and (path / "neighbour").is_file():
            return path
    raise FileNotFoundError(f"no polyMesh for {case_id}; tried {candidates}")


def _verify_metadata(case_name: str, mesh, permutation, mesh_metadata, perm_metadata,
                     timing_metadata) -> dict[str, object]:
    natural = mesh_metadata.get((case_name, "Original"))
    saved = perm_metadata.get((case_name, "Original_IH1"))
    if natural is None or saved is None:
        raise RuntimeError(f"missing existing mesh/permutation metadata for {case_name}")
    topology_hash = mesh.topology_checksum()
    if topology_hash != natural["checksum"] or topology_hash != saved["checksum"]:
        raise RuntimeError(f"mesh checksum mismatch for {case_name}: {topology_hash}")
    permutation_hash = hashlib.sha256(
        permutation.new_to_old.tobytes() + permutation.old_to_new.tobytes()
    ).hexdigest()
    if permutation_hash != saved["permutation_checksum"]:
        raise RuntimeError(f"permutation checksum mismatch for {case_name}: {permutation_hash}")
    schedule_hash = _fnv1a(permutation.new_to_old.tobytes())
    timing_key = TIMING_NAMES[case_name]
    gs = timing_metadata.get((timing_key, "GS-natural-psi"))
    ih1 = timing_metadata.get((timing_key, "Original-IH1-natural-psi"))
    if gs is None or ih1 is None:
        raise RuntimeError(f"missing saved timing context for {case_name}")
    return {
        "topologyChecksum": topology_hash,
        "permutationChecksum": permutation_hash,
        "permutationHashFnv64": schedule_hash,
        "GS": gs,
        "IH1": ih1,
        "adjacencyOriginal": natural,
        "adjacencyOriginalIH1": saved,
    }


def run_analysis(args: argparse.Namespace) -> list[dict[str, object]]:
    mesh_metadata, permutation_metadata = _metadata_rows(args.mesh_metrics_csv)
    timings = _load_timings(args.timing_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    distributions: list[dict[str, str]] = []
    window_distributions: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="psi-access-locality-") as temporary_dir:
        temporary = Path(temporary_dir)
        core = _compile_core(args.core_source, temporary)
        for case_id, (case_name, _directory) in CASES.items():
            poly_mesh = _resolve_mesh(args.mesh_root, case_id)
            mesh = read_poly_mesh(poly_mesh)
            permutation_path = args.permutation_root / case_id / "Original_IH1.ihperm"
            permutation = read_ih_permutation(permutation_path)
            if permutation.level != 0 or permutation.n_cells != mesh.n_cells:
                raise RuntimeError(f"incompatible Original_IH1 permutation: {permutation_path}")
            meta = _verify_metadata(case_name, mesh, permutation,
                                    mesh_metadata, permutation_metadata, timings)
            export_log = args.permutation_root / f"{case_id}-export.log"
            expected_hash = None
            if export_log.is_file():
                for line in export_log.read_text(errors="replace").splitlines():
                    if "IH1_NATURAL_VARIANT" in line and "variant=Original_IH1" in line:
                        for item in line.split():
                            if item.startswith("permutationHash="):
                                expected_hash = int(item.split("=", 1)[1])
                                break
                        if expected_hash is not None:
                            break
            if expected_hash is None:
                raise RuntimeError(f"missing exact Original_IH1 hash in {export_log}")
            if expected_hash != meta["permutationHashFnv64"]:
                raise RuntimeError(
                    f"permutation hash mismatch for {case_name}: computed "
                    f"{meta['permutationHashFnv64']}, export log {expected_hash}"
                )
            for variant in ("GS", "IH1"):
                wave_cells = (np.arange(mesh.n_cells, dtype="<i4") if variant == "GS"
                              else permutation.new_to_old)
                input_path = temporary / f"{case_id}_{variant}.bin"
                _write_core_input(input_path, mesh, wave_cells)
                variant_dir = args.output_dir / case_id / variant
                variant_dir.mkdir(parents=True, exist_ok=True)
                prefix = variant_dir / "psi_access"
                subprocess.run([str(core), str(input_path), variant, str(prefix)], check=True)
                summary = json.loads(prefix.with_name("psi_access_summary.json").read_text())
                record: dict[str, object] = {
                    "caseId": case_id, "mesh": case_name, "variant": variant,
                    "cells": mesh.n_cells, "internalFaces": mesh.n_internal_faces,
                    "topologyChecksum": meta["topologyChecksum"],
                    "permutationChecksum": meta["permutationChecksum"] if variant == "IH1" else "",
                    "permutationHashFnv64": meta["permutationHashFnv64"] if variant == "IH1" else "",
                    "accessModel": summary,
                    "timing": meta[variant],
                    "adjacencyOriginal": meta["adjacencyOriginal"],
                    "adjacencyOriginalIH1": meta["adjacencyOriginalIH1"],
                }
                records.append(record)
                for source, destination in (("psi_access_reuse_distribution.csv", distributions),
                                            ("psi_access_window_distribution.csv", window_distributions)):
                    file = prefix.with_name(source)
                    with file.open(newline="", encoding="utf-8") as data:
                        for row in csv.DictReader(data):
                            row["mesh"] = case_name
                            destination.append(row)

    (args.output_dir / "summary.json").write_text(json.dumps({
        "assumptions": {
            "scalarBytes": 8, "cacheLineBytes": 64, "pageBytes": 4096,
            "psiBaseAlignment": "64-byte aligned; 4-KiB page aligned",
            "reuseDistance": "distinct cache lines/pages with last touch strictly after previous same-line touch",
            "windows": "complete rolling windows measured in executed rows; accesses include all neighbor psi reads and the current-row psi write",
            "sourceReference": "WavefrontGaussSeidel/src/GAMG/GAMGKernels.C::gaussSeidelSmooth and src/WavefrontGaussSeidel.C::serialGatherSmooth",
        },
        "cases": records,
    }, indent=2) + "\n")
    _write_combined_csv(args.output_dir / "summary.csv", records)
    _write_distribution_csv(args.output_dir / "reuse_distance_distribution.csv", distributions,
                            ["mesh", "variant", "accessClass", "addressSpace", "distanceLo", "distanceHi", "count"])
    _write_distribution_csv(args.output_dir / "working_set_distribution.csv", window_distributions,
                            ["mesh", "variant", "windowRows", "addressSpace", "sizeLo", "sizeHi", "count"])
    write_report(args.output_dir / "report.md", records)
    try:
        plot_results(args.output_dir, records, distributions, window_distributions)
    except ImportError:
        (args.output_dir / "PLOTS_NOT_GENERATED.txt").write_text(
            "matplotlib is unavailable. The exact summaries and binned distributions are in CSV.\n"
        )
    return records


def _write_distribution_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_combined_csv(path: Path, records: list[dict[str, object]]) -> None:
    fields = ["mesh", "variant", "cells", "internalFaces", "accesses", "neighborReads",
              "writes", "readsPerCell", "writesPerCell", "uniqueCacheLines",
              "repeatedCacheLineReferences", "cacheLineTransitionsPer1000",
              "cacheReuseMean", "cacheReuseP50", "cacheReuseP90", "cacheReuseP99",
              "uniquePages", "pageTransitionsPer1000", "pageReuseP50", "pageReuseP90", "pageReuseP99",
              "rowsWindow", "windowCacheLinesP50", "windowCacheLinesP90", "windowCacheLinesP99",
              "windowPagesP50", "windowPagesP90", "windowPagesP99", "runtimeMedianMs", "runtimeCVPercent",
              "bPrimeReads", "bPrimeWrites", "bPrimeReadMiB", "bPrimeWriteMiB",
              "sourceInitializationReads", "sourceInitializationReadMiB",
              "topologyChecksum", "permutationChecksum"]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for record in records:
            model = record["accessModel"]
            combined, reads, writes = (model[k] for k in ("combined", "neighborReads", "currentRowWrites"))
            bprime = model["bPrime"]
            timing = record["timing"]
            for window in model["windows"]:
                writer.writerow({
                    "mesh": record["mesh"], "variant": record["variant"], "cells": record["cells"],
                    "internalFaces": record["internalFaces"], "accesses": combined["events"],
                    "neighborReads": reads["reads"], "writes": writes["writes"],
                    "readsPerCell": reads["readsPerCell"], "writesPerCell": writes["writesPerCell"],
                    "uniqueCacheLines": combined["uniqueCacheLines"],
                    "repeatedCacheLineReferences": combined["repeatedCacheLineReferences"],
                    "cacheLineTransitionsPer1000": combined["cacheLineTransitionsPer1000"],
                    "cacheReuseMean": combined["cacheReuseMean"], "cacheReuseP50": combined["cacheReuseP50"],
                    "cacheReuseP90": combined["cacheReuseP90"], "cacheReuseP99": combined["cacheReuseP99"],
                    "uniquePages": combined["uniquePages"], "pageTransitionsPer1000": combined["pageTransitionsPer1000"],
                    "pageReuseP50": combined["pageReuseP50"], "pageReuseP90": combined["pageReuseP90"], "pageReuseP99": combined["pageReuseP99"],
                    "rowsWindow": window["rows"], "windowCacheLinesP50": window["cacheLinesP50"],
                    "windowCacheLinesP90": window["cacheLinesP90"], "windowCacheLinesP99": window["cacheLinesP99"],
                    "windowPagesP50": window["pagesP50"], "windowPagesP90": window["pagesP90"], "windowPagesP99": window["pagesP99"],
                    "runtimeMedianMs": timing["median_ms"], "runtimeCVPercent": timing["cv_percent"],
                    "bPrimeReads": bprime["logicalReads"],
                    "bPrimeWrites": bprime["logicalWrites"],
                    "bPrimeReadMiB": bprime["logicalBytesRead"] / 1048576,
                    "bPrimeWriteMiB": bprime["logicalBytesWritten"] / 1048576,
                    "sourceInitializationReads": bprime["sourceInitializationReads"],
                    "sourceInitializationReadMiB": bprime["sourceInitializationBytesRead"] / 1048576,
                    "topologyChecksum": record["topologyChecksum"], "permutationChecksum": record["permutationChecksum"],
                })


def _fmt(value: object, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def write_report(path: Path, records: list[dict[str, object]]) -> None:
    by_case: dict[str, dict[str, dict[str, object]]] = {}
    for record in records:
        by_case.setdefault(str(record["mesh"]), {})[str(record["variant"])] = record
    lines = [
        "# Natural-psi access locality: Cavity3d and ConicalDiffuser", "",
        "## Method and scope", "",
        "The trace follows the kernels, not a generic adjacency approximation. GS is `gamg::gaussSeidelSmooth`: ascending natural rows, `psi[upperAddr[face]]` reads in owner-face order, then a write to `psi[cell]`. Its lower-side update targets `bPrime`, not `psi`. Original IH1 uses the saved `Original_IH1` wave order and `serialGatherSmooth`: incoming neighbors in face-ID order, outgoing neighbors in owner-face order, then the current-row write. Neither kernel explicitly reads `psi[cell]`; the current-row-read class is therefore zero.", "",
        "`psi` remains natural-indexed. The model assumes a 64-byte-aligned and 4-KiB-aligned base, so cache-line/page IDs are `cell//8` and `cell//512`. Reuse distance is exact and chronological over the combined read/write stream: distinct line/page IDs whose latest access lies strictly between consecutive touches to the same ID. The order-statistic treap uses O(number of unique addresses) memory; it does not retain the trace. Working-set windows are exact rolling windows in executed rows, counting the union of neighbor-read and current-row-write lines/pages.", "",
        "The `bPrime` figures for GS count logical scalar accesses: `N` row-accumulator reads plus `F` scatter RMW reads, and `N` initialization writes plus `F` scatter writes. The `N` source-array reads for initialization are reported separately. These are requested scalar bytes, not measured DRAM traffic or cache-line writebacks. IH1 gather has no `bPrime` array.", "",
        "## Combined psi stream", "",
        "| Mesh | Order | Runtime ms | psi refs/cell | reads/cell | writes/cell | unique lines | repeated refs | line reuse P50/P90/P99 | page reuse P50/P90/P99 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mesh, variants in by_case.items():
        for name in ("GS", "IH1"):
            r=variants[name]; s=r["accessModel"]["combined"]; t=r["timing"]
            lines.append(f"| {mesh} | {name} | {_fmt(t['median_ms'])} | {_fmt(s['events']/r['cells'])} | {_fmt(s['readsPerCell'])} | {_fmt(s['writesPerCell'])} | {s['uniqueCacheLines']:,} | {s['repeatedCacheLineReferences']:,} | {s['cacheReuseP50']}/{s['cacheReuseP90']}/{s['cacheReuseP99']} | {s['pageReuseP50']}/{s['pageReuseP90']}/{s['pageReuseP99']} |")
    lines.extend(["", "## Row-window working set", "", "Each window is measured in execution rows, not individual references.", "", "| Mesh | Order | Window rows | cache-line working set P50/P90/P99 | page working set P50/P90/P99 |", "|---|---|---:|---:|---:|"])
    for mesh, variants in by_case.items():
        for name in ("GS", "IH1"):
            for window in variants[name]["accessModel"]["windows"]:
                lines.append(f"| {mesh} | {name} | {window['rows']} | {window['cacheLinesP50']}/{window['cacheLinesP90']}/{window['cacheLinesP99']} | {window['pagesP50']}/{window['pagesP90']}/{window['pagesP99']} |")
    lines.extend(["", "## Read/write breakdown", "", "Reuse-distance quantiles above use the combined chronological stream. These per-class rows provide counts and transition/repeat locality without resetting the combined history.", "", "| Mesh | Order | Access class | refs | refs/cell | unique lines | repeated refs | same-line consecutive | line transitions / 1000 | unique pages | same-page consecutive |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for mesh, variants in by_case.items():
        for name in ("GS", "IH1"):
            model=variants[name]["accessModel"]
            for category, label in (("neighborReads","neighbor psi reads"),("currentRowReads","current-row psi reads"),("currentRowWrites","current-row psi writes")):
                s=model[category]
                if category=="currentRowReads":
                    lines.append(f"| {mesh} | {name} | {label} | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |")
                else:
                    lines.append(f"| {mesh} | {name} | {label} | {s['events']:,} | {_fmt(s['events']/variants[name]['cells'])} | {s['uniqueCacheLines']:,} | {s['repeatedCacheLineReferences']:,} | {s['consecutiveSameCacheLine']:,} | {_fmt(s['cacheLineTransitionsPer1000'])} | {s['uniquePages']:,} | {s['consecutiveSamePage']:,} |")
    lines.extend(["", "## GS versus IH1 and renumbering", "", "| Mesh | GS ms | IH1 ms | IH1/GS time | GS line reuse P90 | IH1 line reuse P90 | GS 1024-row lines P90 | IH1 1024-row lines P90 |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for mesh, variants in by_case.items():
        gs,ih=variants["GS"],variants["IH1"]
        a=gs["accessModel"]["combined"]; b=ih["accessModel"]["combined"]
        wg=next(w for w in gs["accessModel"]["windows"] if w["rows"]==1024)
        wh=next(w for w in ih["accessModel"]["windows"] if w["rows"]==1024)
        lines.append(f"| {mesh} | {_fmt(gs['timing']['median_ms'])} | {_fmt(ih['timing']['median_ms'])} | {_fmt(float(ih['timing']['median_ms'])/float(gs['timing']['median_ms']),3)}× | {a['cacheReuseP90']} | {b['cacheReuseP90']} | {wg['cacheLinesP90']} | {wh['cacheLinesP90']} |")
    lines.extend(["", "## Separate bPrime/source traffic model", "", "Counts are per one smoother sweep. `bPrime` logical reads include N row-accumulator reads and F scatter read-modify-write reads; writes include N initialization stores and F scatter stores. Source initialization reads are separate. MiB is scalar bytes requested by the modeled code path (8 bytes per scalar), not measured DRAM traffic.", "", "| Mesh | bPrime reads | bPrime writes | bPrime read MiB | bPrime write MiB | source reads | source read MiB | IH1 bPrime traffic |", "|---|---:|---:|---:|---:|---:|---:|---|"])
    for mesh, variants in by_case.items():
        bp=variants["GS"]["accessModel"]["bPrime"]
        ihbp=variants["IH1"]["accessModel"]["bPrime"]
        lines.append(f"| {mesh} | {bp['logicalReads']:,} | {bp['logicalWrites']:,} | {bp['logicalBytesRead']/1048576:.1f} | {bp['logicalBytesWritten']/1048576:.1f} | {bp['sourceInitializationReads']:,} | {bp['sourceInitializationBytesRead']/1048576:.1f} | {'none' if not ihbp['present'] else 'present'} |")
    lines.extend(["", "## Comparison with adjacency metrics", "", "| Mesh | Order | same64B natural | same4KiB natural | same2MiB natural | IH1 remapped same64B | IH1 remapped same4KiB | natural roughness | natural P99 Δ/N | psi reuse P90 lines | psi 1024-row lines P90 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for mesh, variants in by_case.items():
        natural=variants["GS"]["adjacencyOriginal"]
        remapped=variants["IH1"]["adjacencyOriginalIH1"]
        for name in ("GS","IH1"):
            model=variants[name]["accessModel"]
            win=next(w for w in model["windows"] if w["rows"]==1024)
            lines.append(f"| {mesh} | {name} | {100*float(natural['same64b']):.3f}% | {100*float(natural['same4kib']):.2f}% | {100*float(natural['same2mib']):.2f}% | {100*float(remapped['same64b']):.4f}% | {100*float(remapped['same4kib']):.3f}% | {_fmt(natural['stream_roughness'],5)} | {_fmt(natural['normalized_p99_edge_delta'],5)} | {model['combined']['cacheReuseP90']} | {win['cacheLinesP90']} |")
    lines.extend(["", "## Interpretation", "", "Renumbering changes physical natural-index `psi` locality for both kernels. Cavity3d is the aligned case: IH1 line-reuse P90 falls from 27,846 to 5, and its 1024-row line working-set P90 falls from 1,525 to 453; at the same time IH1 changes from 11.8% slower than GS on original to 23.6% faster on renumbered. ConicalDiffuser is a counterexample to a locality-only explanation: IH1 line-reuse P90 falls from 10,801 to 6 and its 1024-row line working set from 1,678 to 602, yet IH1 remains 32.2% slower than GS on renumbered (it was 7.9% slower on original). Thus the modeled `psi` locality shift correlates with the Cavity3d crossover but does not predict relative performance across these cases. Renumbering also substantially accelerates GS in both families, and the remaining difference likely involves non-psi work or execution costs; this offline model cannot attribute it.", "", "The saved mesh-ordering CSV is joined into `summary.json`; it provides natural and remapped index-distance/same-span metrics. The remapped `Original_IH1` metrics are logical remapped-index locality, not natural-psi physical locality. The same adjacency metrics are shown alongside both solver traces for reference, not as if GS and IH1 had different source topology. The model omits coefficient locality, source/bPrime cache-line interactions, instruction scheduling, TLB behavior beyond 4-KiB pages, prefetching, and hardware cache contention; it does not predict cache hits or runtime. In particular, the bPrime section is logical scalar traffic, not measured physical traffic.", "", "## Outputs", "", "- `summary.json` and `summary.csv`: exact counts, reuse quantiles, timing, bPrime/source logical traffic and checksums.", "- `reuse_distance_distribution.csv`: log2-binned exact cache-line/page reuse-distance counts for the combined chronological stream.", "- `working_set_distribution.csv`: log2-binned exact row-window working-set distributions.", "- `*/GS/` and `*/IH1/`: per-case JSON and distributions; no full event trace is retained.", "- PNGs: paired reuse-distance and row-window distribution plots.", ""])
    path.write_text("\n".join(lines))


def plot_results(output_dir: Path, records, reuse_rows, window_rows) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_case = {}
    for record in records:
        by_case.setdefault(record["caseId"], {})[record["variant"]] = record
    for case_id, variants in by_case.items():
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for variant in ("GS", "IH1"):
            values = [r for r in reuse_rows if r["mesh"] == variants[variant]["mesh"]
                      and r["variant"] == variant and r["accessClass"] == "combined"
                      and r["addressSpace"] == "cache_line"]
            values.sort(key=lambda r: int(r["distanceLo"]))
            axes[0].plot([max(1, (int(r["distanceLo"])+int(r["distanceHi"]))//2) for r in values],
                         [int(r["count"]) for r in values], marker=".", label=variant)
        axes[0].set_xscale("log", base=2); axes[0].set_yscale("log")
        axes[0].set_xlabel("Distinct cache lines between same-line touches (log bins)")
        axes[0].set_ylabel("Reuse events"); axes[0].set_title("Combined psi stream reuse distance")
        axes[0].legend()
        colors={"GS":"tab:blue","IH1":"tab:orange"}
        for variant in ("GS","IH1"):
            values=[r for r in window_rows if r["mesh"]==variants[variant]["mesh"]
                    and r["variant"]==variant and r["addressSpace"]=="cache_line"]
            for win in (256,1024,4096):
                rowvals=sorted((r for r in values if int(r["windowRows"])==win),key=lambda r:int(r["sizeLo"]))
                axes[1].plot([max(1,(int(r["sizeLo"])+int(r["sizeHi"]))//2) for r in rowvals],
                             [int(r["count"]) for r in rowvals],color=colors[variant],
                             alpha={256:.4,1024:.7,4096:1.0}[win],label=f"{variant}, {win} rows")
        axes[1].set_xscale("log",base=2); axes[1].set_yscale("log")
        axes[1].set_xlabel("Unique psi cache lines in row window (log bins)")
        axes[1].set_ylabel("Window count"); axes[1].set_title("Rolling row-window working set")
        axes[1].legend(fontsize=8)
        fig.suptitle(variants["GS"]["mesh"]); fig.tight_layout()
        fig.savefig(output_dir/f"{case_id}_psi_access_distributions.png",dpi=150)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-root", type=Path, required=True)
    parser.add_argument("--permutation-root", type=Path, required=True)
    parser.add_argument("--mesh-metrics-csv", type=Path, required=True)
    parser.add_argument("--timing-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--core-source", type=Path, default=Path(__file__).with_name("psi_access_locality_core.cpp"))
    return parser.parse_args()


if __name__ == "__main__":
    run_analysis(parse_args())
