#!/usr/bin/env python3
"""Exact small-fixture regression tests for the streaming C++ analyzer."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


TOOLS = Path(__file__).resolve().parents[1]
CORE_SOURCE = TOOLS / "psi_access_locality_core.cpp"


def write_input(path: Path, n_cells: int, owner: list[int], neighbour: list[int], order: list[int]) -> None:
    with path.open("wb") as output:
        output.write(b"PSIACC1\0")
        output.write(struct.pack("<QQQ", n_cells, len(owner), len(neighbour)))
        for values in (owner, neighbour, order):
            if values:
                output.write(struct.pack("<" + "i" * len(values), *values))


class PsiAccessLocalityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(prefix="psi-access-test-")
        cls.directory = Path(cls.temporary.name)
        cls.core = cls.directory / "psi_access_locality_core"
        subprocess.run(
            ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-pedantic",
             str(CORE_SOURCE), "-o", str(cls.core)],
            check=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def test_exact_gs_and_ih1_trace_order(self) -> None:
        input_path = self.directory / "graph.bin"
        # 0->1, 0->2, 1->3, 2->3. IH1 order models 0,2,1,3.
        write_input(input_path, 4, [0, 0, 1, 2], [1, 2, 3, 3], [0, 2, 1, 3])
        for variant, expected in (
            ("GS", [("read", 1), ("read", 2), ("write", 0),
                    ("read", 3), ("write", 1), ("read", 3), ("write", 2), ("write", 3)]),
            ("IH1", [("read", 1), ("read", 2), ("write", 0),
                     ("read", 0), ("read", 3), ("write", 2),
                     ("read", 0), ("read", 3), ("write", 1),
                     ("read", 1), ("read", 2), ("write", 3)]),
        ):
            prefix = self.directory / f"trace_{variant}"
            trace = self.directory / f"trace_{variant}.csv"
            subprocess.run([str(self.core), str(input_path), variant, str(prefix), str(trace)], check=True)
            with trace.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual([(row["operation"], int(row["psiCell"])) for row in rows], expected)
            self.assertEqual([int(row["eventPos"]) for row in rows], list(range(len(expected))))
            self.assertEqual([int(row["cacheLine"]) for row in rows], [cell // 8 for _, cell in expected])
            self.assertEqual([int(row["page"]) for row in rows], [cell // 512 for _, cell in expected])
            summary = json.loads(prefix.with_name(prefix.name + "_summary.json").read_text())
            self.assertEqual(summary["currentRowReads"]["events"], 0)
            self.assertEqual(summary["combined"]["reads"], sum(op == "read" for op, _ in expected))
            self.assertEqual(summary["combined"]["writes"], 4)

    def test_exact_reuse_counts_windows_and_bprime_traffic(self) -> None:
        input_path = self.directory / "empty_graph.bin"
        n_cells = 4096
        write_input(input_path, n_cells, [], [], list(range(n_cells)))
        for variant in ("GS", "IH1"):
            prefix = self.directory / f"empty_{variant}"
            subprocess.run([str(self.core), str(input_path), variant, str(prefix)], check=True)
            summary = json.loads(prefix.with_name(prefix.name + "_summary.json").read_text())
            combined = summary["combined"]
            self.assertEqual(combined["events"], n_cells)
            self.assertEqual(combined["reads"], 0)
            self.assertEqual(combined["writes"], n_cells)
            self.assertEqual(combined["writesPerCell"], 1)
            self.assertEqual(combined["uniqueCacheLines"], n_cells // 8)
            self.assertEqual(combined["repeatedCacheLineReferences"], n_cells - n_cells // 8)
            self.assertEqual(combined["consecutiveSameCacheLine"], n_cells - n_cells // 8)
            self.assertEqual(combined["cacheReuseEvents"], n_cells - n_cells // 8)
            self.assertEqual(combined["cacheReuseMean"], 0)
            self.assertEqual(combined["uniquePages"], n_cells // 512)
            self.assertEqual(combined["pageReuseMean"], 0)
            # Most unaligned rolling starts span one extra cache line; only
            # the first aligned window has the exact 256/1024-row quotient.
            expected_lines = {256: 33, 1024: 129, 4096: 512}
            for window in summary["windows"]:
                self.assertEqual(window["cacheLinesP50"], expected_lines[window["rows"]])
                self.assertEqual(window["cacheLinesP99"], expected_lines[window["rows"]])
            if variant == "GS":
                self.assertEqual(summary["bPrime"]["logicalReads"], n_cells)
                self.assertEqual(summary["bPrime"]["logicalWrites"], n_cells)
                self.assertEqual(summary["bPrime"]["logicalBytesRead"], 8 * n_cells)
                self.assertEqual(summary["bPrime"]["sourceInitializationBytesRead"], 8 * n_cells)
            else:
                self.assertFalse(summary["bPrime"]["present"])

    def test_non_bijective_ih1_order_is_rejected(self) -> None:
        input_path = self.directory / "bad_order.bin"
        write_input(input_path, 3, [], [], [0, 0, 2])
        result = subprocess.run(
            [str(self.core), str(input_path), "IH1", str(self.directory / "bad")],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("not a bijection", result.stderr)


if __name__ == "__main__":
    unittest.main()
