from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

from analyze_bad_psi_dispersion import (  # noqa: E402
    ABSOLUTE_THRESHOLDS,
    bad_run_metrics,
    exact_top_fraction_mask,
    geometric_extent,
    sliding_density,
    log_threshold_integral,
    ratio_or_none,
)


class BadPsiDispersionTests(unittest.TestCase):
    def test_shared_absolute_threshold_grid_contains_representatives_and_empty_tail(self) -> None:
        self.assertEqual(tuple(sorted(set(ABSOLUTE_THRESHOLDS))), ABSOLUTE_THRESHOLDS)
        self.assertTrue({10_000, 50_000, 100_000, 250_000, 500_000} <= set(ABSOLUTE_THRESHOLDS))
        self.assertGreater(ABSOLUTE_THRESHOLDS[-1], 9_400_000)

    def test_top_fraction_is_exact_and_tie_breaks_by_cell_id(self) -> None:
        mask, cutoff = exact_top_fraction_mask(np.array([7, 3, 7, 1, 7]), 40)
        self.assertEqual(cutoff, 7.0)
        self.assertEqual(np.flatnonzero(mask).tolist(), [0, 2])

    def test_sliding_density_uses_all_complete_windows(self) -> None:
        stream = np.array([1, 0, 1, 1, 0], dtype=bool)
        self.assertEqual(sliding_density(stream, 3).tolist(), [2/3, 2/3, 2/3])

    def test_runs_good_gaps_and_relaxed_clusters(self) -> None:
        result = bad_run_metrics(np.array([1, 2, 12, 40, 42], dtype=np.int64))
        self.assertEqual(result["contiguousRunCount"], 4)
        self.assertEqual(result["runLength"]["p50"], 1.0)
        self.assertEqual(result["goodGap"]["p50"], 9.0)
        self.assertEqual(result["clusters"]["8"]["count"], 3)
        self.assertEqual(result["clusters"]["32"]["count"], 1)

    def test_geometric_extent_normalizes_to_mesh_bbox(self) -> None:
        centres = np.array([[0, 0, 0], [10, 10, 10], [2, 4, 6]], dtype=float)
        result = geometric_extent(centres, np.array([True, False, True]))
        self.assertEqual(result["extentXYZNormalized"], [0.2, 0.4, 0.6])
        self.assertAlmostEqual(result["bboxVolumeNormalized"], 0.048)

    def test_zero_denominator_is_explicitly_missing(self) -> None:
        self.assertIsNone(ratio_or_none(1.0, 0.0))
        self.assertEqual(ratio_or_none(1.0, 2.0), 0.5)

    def test_auc_uses_log_threshold_axis(self) -> None:
        # Constant y=2 over one natural-log unit has area 2.
        self.assertAlmostEqual(
            log_threshold_integral(np.array([1.0, np.e]), np.array([2.0, 2.0])),
            2.0,
        )


if __name__ == "__main__":
    unittest.main()
