from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

from analyze_face_structural_locality import (  # noqa: E402
    boundary_tail_stats,
    build_row_entries,
    common_p99,
    distances_to_recent,
    inter_row_jump,
    interval_distance,
    log_scale,
    save_execution_raster,
    update_face_stream_checksum,
)


class FaceStructuralLocalityTests(unittest.TestCase):
    def test_directed_csr_face_mapping_and_order(self) -> None:
        owners = np.array([0, 0, 1], dtype=np.int32)
        neighbours = np.array([1, 2, 2], dtype=np.int32)
        ldu = list(build_row_entries(owners, neighbours, 3, "LDU"))
        self.assertEqual(ldu[0], (0, [0, 1, 0, 1], ["upper", "upper", "lower", "lower"]))
        self.assertEqual(ldu[1], (1, [2, 2], ["upper", "lower"]))

        ih1 = list(build_row_entries(
            owners, neighbours, 3, "IH1W1024", np.arange(3, dtype=np.int32)
        ))
        self.assertEqual(ih1[0], (0, [0, 1], ["outgoing", "outgoing"]))
        self.assertEqual(ih1[1], (1, [0, 2], ["incoming", "outgoing"]))
        self.assertEqual(ih1[2], (2, [1, 2], ["incoming", "incoming"]))
        occurrences = [face for _, faces, _ in ih1 for face in faces]
        self.assertEqual([occurrences.count(face) for face in range(3)], [2, 2, 2])

    def test_inter_row_jump_and_interval_distance(self) -> None:
        self.assertEqual(inter_row_jump([2, 8], [14, 19]), 6)
        self.assertIsNone(inter_row_jump([], [1]))
        self.assertIsNone(inter_row_jump([1], []))
        self.assertEqual(interval_distance(0, 10, 5, 15), 0)
        self.assertEqual(interval_distance(0, 2, 6, 8), 4)
        self.assertEqual(interval_distance(6, 8, 0, 2), 4)

    def test_recent_face_distance_exact_and_empty_history(self) -> None:
        self.assertEqual(distances_to_recent([0, 3, 8, 20], [2, 10]), [2, 1, 2, 10])
        empty = distances_to_recent([1, 5], [])
        self.assertTrue(all(np.isnan(value) for value in empty))

    def test_logical_stream_checksum_is_deterministic(self) -> None:
        left = hashlib.sha256()
        update_face_stream_checksum(left, [1, 4, 2])
        update_face_stream_checksum(left, [7, 0])
        right = hashlib.sha256()
        update_face_stream_checksum(right, np.array([1, 4, 2, 7, 0], dtype=np.int32))
        self.assertEqual(left.hexdigest(), right.hexdigest())

    def test_common_p99_and_log_scaling(self) -> None:
        left = np.arange(100, dtype=np.float64)
        right = np.arange(100, 200, dtype=np.float64)
        threshold = common_p99(left, right)
        self.assertEqual(threshold, 197.0)
        self.assertEqual(log_scale(np.array([0.0, threshold, 1000.0]), threshold).tolist(), [0, 255, 255])

    def test_boundary_tail_fraction_and_boundary_hit_rate_are_distinct(self) -> None:
        stats = boundary_tail_stats(
            np.array([0.0, 8.0, 0.0, 9.0, 10.0]), {1, 3}, 8.0
        )
        self.assertEqual(stats["largeRows"], 3)
        self.assertEqual(stats["largeRowsAtBoundary"], 2)
        self.assertAlmostEqual(stats["fractionLargeRowsAtBoundary"], 2/3)
        self.assertEqual(stats["fractionBoundariesWithLargeRow"], 1.0)

    def test_execution_raster_dimensions_and_common_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.png"
            save_execution_raster(
                path, np.array([0.0, 1.0, 2.0]), 2, 2.0, "fixture", "recentP90"
            )
            with Image.open(path) as image:
                self.assertEqual(image.size, (2, 50))
                self.assertEqual(image.getpixel((0, 0)), (0, 0, 0))
                self.assertEqual(image.getpixel((0, 1)), (255, 255, 255))


if __name__ == "__main__":
    unittest.main()
