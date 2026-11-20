from __future__ import annotations

from array import array
from pathlib import Path
import sys
import unittest

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS_DIR))

from analyze_coefficient_layout import analyze_ih1, analyze_ldu  # noqa: E402
from ih_permutation import IHPermutation  # noqa: E402
from openfoam_mesh_reader import PolyMeshTopology  # noqa: E402


class CoefficientLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mesh = PolyMeshTopology(
            poly_mesh_dir=Path("."),
            owner=array("i", [0, 0, 1]),
            neighbour=array("i", [1, 2, 2]),
            n_cells=3,
            n_faces=3,
            n_points=0,
        )
        identity = np.arange(3, dtype="<i4")
        self.permutation = IHPermutation(
            path=Path("identity"),
            variant="IH1W1024",
            level=0,
            level_starts=np.array([0, 3], dtype="<i4"),
            new_to_old=identity,
            old_to_new=identity.copy(),
        )

    def test_ih1_row_layout_and_component_decomposition(self) -> None:
        rows, summary = analyze_ih1(self.mesh, self.permutation)
        self.assertEqual(rows["packedBegin"].tolist(), [0, 2, 4])
        self.assertEqual(rows["packedEnd"].tolist(), [2, 4, 6])
        self.assertEqual(rows["rowLength"].tolist(), [2, 2, 2])
        self.assertEqual(rows["sharedCoeffLinesPrevRow"].tolist(), [0, 2, 2])
        np.testing.assert_array_equal(
            rows["coldCoeffFrac32"],
            (rows["diagColdLines32"] + rows["packedColdLines32"])
            / rows["totalCoeffLines"],
        )
        self.assertEqual(summary["coefficientArrays"], ["diag_", "packed coeffs_"])
        self.assertEqual(summary["coefficientsPerLine"], 8)
        self.assertGreaterEqual(summary["rowLengthCategoricalR2"], 0.0)
        self.assertEqual(len(summary["sharingProbabilityByBeginMod8"]), 8)

    def test_ldu_arrays_have_disjoint_namespaces_and_touch_fractions(self) -> None:
        summary = analyze_ldu(self.mesh)
        fractions = summary["arrayLineTouchFractions"]
        self.assertEqual(set(fractions), {"diag", "lower", "upper"})
        self.assertAlmostEqual(sum(fractions.values()), 1.0)
        bases = list(summary["arrayLineBases"].values())
        self.assertEqual(len(set(bases)), 3)
        self.assertIn("sharedCoeffLinesPrevRow", summary)


if __name__ == "__main__":
    unittest.main()
