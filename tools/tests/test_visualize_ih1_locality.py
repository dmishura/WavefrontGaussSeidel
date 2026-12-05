#!/usr/bin/env python3
"""Unit tests for IH1 locality field and projection calculations."""

from __future__ import annotations

import argparse
from array import array
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

TOOLS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS_DIR))

from ih_permutation import IHPermutation  # noqa: E402
from openfoam_mesh_reader import PolyMeshTopology  # noqa: E402
from visualize_ih1_locality import (  # noqa: E402
    aligned_boundary_profile,
    chunk_size_statistics,
    chunk_boundary_fields,
    coefficient_locality_records,
    cyclic_renumbering_phases,
    deterministic_outlier_masks,
    execution_row_jumps,
    execution_to_original,
    execution_write_jumps,
    linear_brightness,
    log_brightness,
    normalization_threshold,
    natural_write_jumps,
    natural_read_total_jumps,
    parse_cyclic_periods,
    psi_read_boundary_jumps,
    projection_coordinates,
    projected_cyclic_phases,
    renumbering_colormap,
    save_cyclic_renumbering_triptych,
    selected_components,
    psi_jump_fields,
    psi_sequence_metrics,
    synthetic_ldu_coefficients,
)


class LocalityFieldTest(unittest.TestCase):
    def test_cyclic_colors_repeat_by_new_index_period(self) -> None:
        period = 64
        n_cells = 3*period
        old_to_new = np.roll(np.arange(n_cells, dtype="<i4"), 17)
        phases, normalized = cyclic_renumbering_phases(old_to_new, period)
        colors = renumbering_colormap(normalized)
        old_by_new = np.argsort(old_to_new)
        for new_id in (0, 7, period - 1):
            old_a = int(old_by_new[new_id])
            old_b = int(old_by_new[new_id + period])
            self.assertEqual(int(phases[old_a]), int(phases[old_b]))
            np.testing.assert_array_equal(colors[old_a], colors[old_b])

    def test_cyclic_colormap_has_high_contrast_period_wrap(self) -> None:
        colors = renumbering_colormap(np.array([0.0, 1.0]))
        distance = np.linalg.norm(colors[0].astype(float) - colors[1])
        self.assertGreater(distance, 200.0)
        np.testing.assert_array_equal(colors[0], [20, 30, 120])
        np.testing.assert_array_equal(colors[1], [255, 215, 0])

    def test_cyclic_projection_uses_one_real_phase_on_collision(self) -> None:
        phases, occupied = projected_cyclic_phases(
            np.array([3, 3]), np.array([2, 2]),
            np.array([63, 64]), period=64, width=8, height=8,
        )
        self.assertTrue(bool(occupied[2, 3]))
        # The higher new ID (64) wins; phases 63 and 0 are never averaged.
        self.assertEqual(int(phases[2, 3]), 0)

    def test_cyclic_legend_spans_period_even_when_visible_cells_do_not(self) -> None:
        period = 16
        old_to_new = np.array([2, 5, 8], dtype="<i4")
        centres = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [0.0, 1.0, 1.0]]
        )
        original_ids = old_to_new.copy()
        original_centres = centres.copy()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cyclic.png"
            save_cyclic_renumbering_triptych(
                path, centres, old_to_new, period, panel_size=64, margin=4
            )
            with Image.open(path) as image:
                self.assertEqual(image.size, (192, 142))
                legend_left = image.getpixel((64, 88))
                legend_right = image.getpixel((127, 88))
        expected = renumbering_colormap(np.array([0.0, 1.0]))
        self.assertEqual(legend_left, tuple(int(x) for x in expected[0]))
        self.assertEqual(legend_right, tuple(int(x) for x in expected[1]))
        np.testing.assert_array_equal(old_to_new, original_ids)
        np.testing.assert_array_equal(centres, original_centres)

    def test_cyclic_period_cli_parser(self) -> None:
        self.assertEqual(parse_cyclic_periods("64, 256,1024"), (64, 256, 1024))
        for invalid in ("1", "64,64", "64,nope"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(argparse.ArgumentTypeError):
                    parse_cyclic_periods(invalid)

    def test_sequential_and_one_large_jump(self) -> None:
        self.assertEqual(
            execution_row_jumps(np.array([0, 1, 2, 3], dtype=np.int32)).tolist(),
            [0.0, 1.0, 1.0, 1.0],
        )
        self.assertEqual(
            execution_row_jumps(np.array([0, 1, 9, 2], dtype=np.int32)).tolist(),
            [0.0, 1.0, 8.0, 7.0],
        )

    def test_execution_to_original_and_chunk_boundaries(self) -> None:
        permutation = np.array([2, 0, 3, 1], dtype=np.int32)
        mapped = execution_to_original(
            np.array([10.0, 20.0, 30.0, 40.0]), permutation
        )
        self.assertEqual(mapped.tolist(), [20.0, 40.0, 10.0, 30.0])
        row, boundary, boundary_jump = chunk_boundary_fields(
            permutation, np.array([0, 2, 4], dtype=np.int32)
        )
        self.assertEqual(boundary.tolist(), [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(row.tolist(), [2.0, 2.0, 0.0, 3.0])
        self.assertEqual(boundary_jump.tolist(), [0.0, 0.0, 0.0, 3.0])

    def test_natural_and_permuted_psi_write_jumps(self) -> None:
        self.assertEqual(natural_write_jumps(4).tolist(), [0, 0, 0, 0])
        self.assertEqual(natural_write_jumps(1).tolist(), [0])
        # Writes visit cells 2, 0, 1: only jump 2 is non-sequential.
        self.assertEqual(
            execution_write_jumps(np.array([2, 0, 1], dtype=np.int32)).tolist(),
            [2, 0, 0],
        )

    def test_known_psi_column_sequence(self) -> None:
        mesh = PolyMeshTopology(
            poly_mesh_dir=Path("."),
            owner=array("i", [0, 0, 0]),
            neighbour=array("i", [1, 4, 2]),
            n_cells=5,
            n_faces=3,
            n_points=0,
        )
        identity = np.arange(5, dtype="<i4")
        permutation = IHPermutation(
            path=Path("identity"),
            variant="identity",
            level=0,
            level_starts=np.array([0, 5], dtype="<i4"),
            new_to_old=identity,
            old_to_new=identity.copy(),
        )
        (
            mean, p90, maximum, total, nonseq, reads, max_nonseq,
            stream, row_starts, degree,
        ) = psi_jump_fields(mesh, permutation)
        # Cell 0 reads [1, 4, 2], whose jumps are [3, 2].
        self.assertEqual(reads, 6)
        self.assertEqual(mean[0], 2.5)
        self.assertEqual(p90[0], 2.0)
        self.assertEqual(maximum[0], 3.0)
        self.assertEqual(total[0], 5)
        self.assertEqual(nonseq[0], 2)
        self.assertEqual(max_nonseq, 2)
        np.testing.assert_array_equal(
            psi_read_boundary_jumps(
                stream, row_starts, degree, identity
            ),
            np.array([0, 2, 0, 0, 0], dtype=np.int64),
        )
        # Existing psiP90 result remains exactly the established value.
        np.testing.assert_array_equal(p90, np.array([2.0, 0, 0, 0, 0]))

    def test_natural_read_total_includes_row_boundaries_and_skips_empty_rows(self) -> None:
        mesh = PolyMeshTopology(
            poly_mesh_dir=Path("."),
            owner=array("i", [0, 0, 1]),
            neighbour=array("i", [1, 2, 2]),
            n_cells=5,
            n_faces=3,
            n_points=0,
        )
        values, stats, _, _, _, _, _ = natural_read_total_jumps(mesh)
        # Natural row streams: [1,2], [0,2], [0,1], [], [].
        # The two inter-row jumps have magnitude 2 each.
        np.testing.assert_array_equal(values, [0, 4, 2, 0, 0])
        self.assertEqual(stats["totalJumpMagnitude"], 6)
        self.assertEqual(stats["nonSequentialTransitions"], 3)
        self.assertAlmostEqual(stats["nonSequentialTransitionPercent"], 3/5*100)

    def test_outlier_masks_and_graph_components_are_deterministic(self) -> None:
        values = np.array([9, 9, 5, 2], dtype=np.int64)
        masks = deterministic_outlier_masks(values)
        self.assertEqual(np.flatnonzero(masks["top1000"][0]).tolist(), [0, 1, 2, 3])
        self.assertEqual(np.flatnonzero(masks["p99_9"][0]).tolist(), [])
        self.assertEqual(masks["p99_9"][1], 9)

        selected = np.array([True, True, False, True])
        stream = np.array([1, 0, 2, 1], dtype=np.int32)
        row_starts = np.array([0, 1, 3, 4, 4], dtype=np.int64)
        centres = np.column_stack((np.arange(4), np.zeros(4), np.zeros(4)))
        components = selected_components(
            selected, stream, row_starts, centres,
            np.array([10, 20, 30, 40], dtype=np.int64),
        )
        self.assertEqual([item["cellCount"] for item in components], [2, 1])
        self.assertEqual(sum(item["cellCount"] for item in components), 3)

    def test_psi_total_and_nonsequential_metrics(self) -> None:
        cases = (
            ([10, 11, 12, 13], (0, 0)),
            ([13, 12, 11], (0, 0)),
            ([10, 11, 100, 101, 200], (188, 2)),
            ([10, 10, 11], (0, 0)),
            ([], (0, 0)),
            ([42], (0, 0)),
        )
        for indices, expected in cases:
            with self.subTest(indices=indices):
                self.assertEqual(psi_sequence_metrics(indices), expected)

    def test_psi_jump_accumulation_uses_int64(self) -> None:
        # Two full signed-int32 spans overflow a 32-bit total, but not int64.
        indices = [-(2**31), 2**31 - 1, -(2**31)]
        expected_jump = 2**32 - 1
        self.assertEqual(
            psi_sequence_metrics(indices), (2*expected_jump, 2)
        )

    def test_interrow_read_jump_skips_empty_rows(self) -> None:
        # Rows 0 and 2 have streams [10, 20] and [22, 5], row 1 is empty.
        stream = np.array([10, 20, 22, 5], dtype=np.int32)
        row_starts = np.array([0, 2, 2, 4], dtype=np.int64)
        degree = np.array([2, 0, 2], dtype=np.int32)
        order = np.array([0, 1, 2], dtype=np.int32)
        np.testing.assert_array_equal(
            psi_read_boundary_jumps(stream, row_starts, degree, order),
            np.array([0, 0, 2], dtype=np.int64),
        )

    def test_interrow_adjacent_read_is_sequential(self) -> None:
        stream = np.array([10, 20, 21, 5], dtype=np.int32)
        row_starts = np.array([0, 2, 4], dtype=np.int64)
        degree = np.array([2, 2], dtype=np.int32)
        order = np.array([0, 1], dtype=np.int32)
        np.testing.assert_array_equal(
            psi_read_boundary_jumps(stream, row_starts, degree, order),
            np.array([0, 0], dtype=np.int64),
        )

    def test_shared_threshold_and_log_saturation(self) -> None:
        shared = np.concatenate(
            [np.arange(100, dtype=float), np.arange(100, 200, dtype=float)]
        )
        threshold = normalization_threshold(shared)
        self.assertEqual(threshold, 197.0)
        brightness = log_brightness(
            np.array([0.0, threshold, 10*threshold]), threshold
        )
        self.assertEqual(brightness[0], 0)
        self.assertEqual(brightness[1], 255)
        self.assertEqual(brightness[2], 255)

    def test_linear_brightness_uses_fixed_range(self) -> None:
        values = np.array([0, 1, 2, 4], dtype=np.int64)
        self.assertEqual(
            linear_brightness(values, 4).tolist(), [0, 64, 128, 255]
        )
        self.assertEqual(linear_brightness(values, 0).tolist(), [0, 0, 0, 0])

    def test_projection_uses_one_equal_axis_scale(self) -> None:
        centres = np.array([[0.0, 0.0, 0.0], [2.0, 1.0, 0.0]])
        x, y, scale = projection_coordinates(centres, (0, 1), 1001, 10)
        x_distance = abs(int(x[1]) - int(x[0]))
        y_distance = abs(int(y[1]) - int(y[0]))
        self.assertGreater(scale, 0)
        self.assertLessEqual(abs(x_distance - 2*y_distance), 1)

    def test_aligned_boundary_profile(self) -> None:
        permutation = np.array([0, 1, 9, 2, 3], dtype=np.int32)
        offsets, means, counts = aligned_boundary_profile(
            permutation, np.array([2], dtype=np.int32), 1
        )
        self.assertEqual(offsets.tolist(), [-1, 0, 1])
        self.assertEqual(means.tolist(), [1.0, 8.0, 7.0])
        self.assertEqual(counts.tolist(), [1, 1, 1])

    def test_chunk_size_statistics(self) -> None:
        stats = chunk_size_statistics(np.array([0, 3, 8, 10]))
        self.assertEqual(stats["count"], 3)
        self.assertEqual(stats["min"], 2)
        self.assertEqual(stats["max"], 5)
        self.assertEqual(stats["p50"], 3.0)

    def test_synthetic_ldu_coefficients_match_workload_formula(self) -> None:
        mesh = PolyMeshTopology(
            poly_mesh_dir=Path("."),
            owner=array("i", [0, 0, 1]),
            neighbour=array("i", [1, 2, 2]),
            n_cells=3,
            n_faces=3,
            n_points=0,
        )
        diag, lower, upper = synthetic_ldu_coefficients(mesh)
        expected = np.array([
            1.0 + 0.001*((17*0 + 13*1) % 101),
            1.0 + 0.001*((17*0 + 13*2) % 101),
            1.0 + 0.001*((17*1 + 13*2) % 101),
        ])
        np.testing.assert_array_equal(upper, -expected)
        np.testing.assert_array_equal(lower, upper)
        self.assertEqual(diag.size, 3)
        self.assertTrue(np.all(diag > 0))

    def test_coefficient_line_namespaces_and_row_deduplication(self) -> None:
        mesh = PolyMeshTopology(
            poly_mesh_dir=Path("."),
            owner=array("i", [0, 0, 1, 3, 4, 5, 6, 7, 8]),
            neighbour=array("i", [1, 2, 2, 4, 5, 6, 7, 8, 9]),
            n_cells=10,
            n_faces=9,
            n_points=0,
        )
        identity = np.arange(10, dtype="<i4")
        permutation = IHPermutation(
            path=Path("identity"),
            variant="identity", level=0,
            level_starts=np.array([0, 10], dtype="<i4"),
            new_to_old=identity,
            old_to_new=identity.copy(),
        )
        ldu, ldu_summary, _ = coefficient_locality_records(
            mesh, permutation, "LDU"
        )
        ih1, ih1_summary, _ = coefficient_locality_records(
            mesh, permutation, "IH1"
        )
        # Row 0 has two outgoing faces: three line IDs (diag/lower/upper)
        # represent five numerical coefficient reads, with each edge-array
        # pair deduplicated within the same 64-byte cache line.
        self.assertEqual(ldu["totalCoeffLines"][0], 3)
        self.assertEqual(ldu["rawCoeffReads"][0], 5)
        # The packed IH1 row has two coefficients and one diagonal, with the
        # packed coefficients sharing a line.
        self.assertEqual(ih1["totalCoeffLines"][0], 2)
        self.assertEqual(ih1["rawCoeffReads"][0], 3)
        self.assertEqual(ldu_summary["arrayLineBases"], {
            "diag": 0, "lower": 2, "upper": 4,
        })
        self.assertEqual(ih1_summary["arrayLineBases"], {
            "diag": 0, "packedCoeffs": 2,
        })
        self.assertEqual(ldu["coldCoeffFrac32"][0], 1.0)
        self.assertEqual(ih1["coldCoeffFrac32"][0], 1.0)

        permuted = np.array([3, 0, 1, 2, 4, 5, 6, 7, 8, 9], dtype="<i4")
        inverse = np.empty_like(permuted)
        inverse[permuted] = np.arange(10, dtype="<i4")
        reordered = IHPermutation(
            path=Path("permuted"), variant="IH1W1024", level=0,
            level_starts=np.array([0, 10], dtype="<i4"),
            new_to_old=permuted, old_to_new=inverse,
        )
        reordered_records, _, _ = coefficient_locality_records(
            mesh, reordered, "IH1"
        )
        self.assertEqual(reordered_records["rowId"][:4].tolist(), [3, 0, 1, 2])
        self.assertEqual(reordered_records["rawCoeffReads"][:4].tolist(), [2, 3, 3, 3])


if __name__ == "__main__":
    unittest.main()
