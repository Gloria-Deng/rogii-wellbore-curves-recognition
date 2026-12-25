"""Unit tests for the final H20 pipeline ('wide+votes+multi+edge')."""
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import geometry
import h20_pipeline
import methods
import metric
import optimize
import policies
import recovery
import separation


def make_dense_segment(y_start, y_end, x_base=100.0, width=8.0):
    """Build a synthetic dense stroke with two vertices per depth row."""
    pts = []
    for y in range(y_start, y_end):
        pts.append([x_base - width * 0.5, float(y)])
        pts.append([x_base + width * 0.5, float(y)])
    return np.array(pts, dtype=np.float64)


def make_sampled_curve(y_start, y_end, step=4, amp=12.0, x_base=200.0):
    """Build a regularly sampled sinusoidal curve (step=2 or 4)."""
    ys = np.arange(y_start, y_end, step, dtype=np.float64)
    xs = x_base + amp * np.sin((ys - y_start) / 20.0)
    return np.column_stack([xs, ys])


class H20PipelineTests(unittest.TestCase):
    def test_policy_definition(self):
        self.assertEqual(list(policies.policies.keys()), ["H"])
        self.assertEqual(policies.policies["H"], "wide+votes+multi+edge")

    def test_base_gap_bridging_respects_window_boundary(self):
        a = make_dense_segment(1550, 1595, x_base=50.0)
        b = make_dense_segment(1605, 1660, x_base=50.0)
        self.assertEqual(len(geometry.gaps([a, b], "dense")), 2)

        c = make_dense_segment(100, 180, x_base=50.0)
        d = make_dense_segment(210, 290, x_base=54.0)
        merged = geometry.gaps([c, d], "dense")
        self.assertEqual(len(merged), 1)
        self.assertEqual(len(merged[0]), len(c) + len(d))

    def test_base_mix_preserves_window_bounds(self):
        seg = make_dense_segment(100, 180, x_base=120.0, width=14.0)
        out = methods.apply([[seg]], "tiny+same+long+mix")
        self.assertEqual(len(out), 1)
        self.assertTrue(np.all(out[0][0][:, 1] >= 0.0))
        self.assertTrue(np.all(out[0][0][:, 1] < 1600.0))

    def test_stage1_wide_joins_complementary_fragments_and_skips_stubs(self):
        c1 = [make_dense_segment(100, 300, x_base=80.0, width=4.0)]
        c2 = [make_dense_segment(360, 620, x_base=84.0, width=4.0)]
        joined, count = separation.connect([c1, c2], "wide")
        self.assertEqual(count, 1)
        self.assertEqual(len(joined), 1)

        stub = [make_dense_segment(100, 130, x_base=80.0, width=4.0)]  # span 29 < 48
        joined_stub, count_stub = separation.connect([stub, c2], "wide")
        self.assertEqual(count_stub, 0)
        self.assertEqual(len(joined_stub), 2)

    def test_stage2_votes_recovers_missing_dense_track(self):
        # Window 0 has 5 tracks; window 1 has 4 tracks; auxiliary model supplies all 5
        main = []
        for idx in range(5):
            x = 100.0 + idx * 40.0
            segs = [make_sampled_curve(0, 1596, step=4, amp=2.0, x_base=x)]
            if idx < 4:
                segs.append(make_sampled_curve(1600, 3196, step=4, amp=2.0, x_base=x))
            main.append(segs)

        aux = [[make_sampled_curve(1600, 3196, step=4, amp=2.0, x_base=100.0 + idx * 40.0)] for idx in range(5)]
        hints = h20_pipeline.prepare_aux_hints(main, aux)
        self.assertEqual(len(hints), 1)

        out, n_added = recovery.supplement(main, hints, "votes")
        self.assertEqual(n_added, 1)
        self.assertEqual(len(out), len(main) + 1)

    def test_stage3_multi_restores_sampled_extrema(self):
        curve = make_sampled_curve(100, 500, step=4, amp=12.0, x_base=240.0)
        refined = optimize.detail(curve, "multi")
        self.assertEqual(refined.shape, curve.shape)
        np.testing.assert_allclose(refined[:, 1], curve[:, 1])
        # Peak lateral amplitude should increase slightly without exceeding clip bound
        diff = refined[:, 0] - curve[:, 0]
        self.assertLessEqual(np.max(np.abs(diff)), 1.651)
        self.assertGreater(np.max(np.abs(diff)), 0.0)

    def test_stage4_edge_pulls_dense_pairs_inward(self):
        seg = make_dense_segment(100, 220, x_base=150.0, width=12.0)
        refined = separation.reshape(seg, "edge")
        self.assertEqual(refined.shape, seg.shape)
        np.testing.assert_allclose(refined[:, 1], seg[:, 1])
        self.assertLess(np.std(refined[20:-20, 0]), np.std(seg[20:-20, 0]))

    def test_end_to_end_h20_and_official_parser(self):
        c1 = [make_dense_segment(100, 300, x_base=80.0, width=10.0)]
        c2 = [make_dense_segment(350, 600, x_base=82.0, width=10.0)]
        c3 = [make_sampled_curve(100, 500, step=4, amp=12.0, x_base=240.0)]
        out, (merges, adds, changed) = h20_pipeline.run_h20([c1, c2, c3], aux_curves=None)
        self.assertEqual(merges, 1)
        self.assertEqual(adds, 0)
        self.assertGreater(changed, 0)
        self.assertEqual(len(out), 2)

        # Verify output serializes cleanly under the official Curve-PQ parser
        flat = []
        for curve in out:
            row = []
            for seg in curve:
                if row:
                    row.append(None)
                row.extend(seg.tolist())
            flat.append(row)
        parsed = metric._parse_curves(flat, ValueError, "synthetic_well")
        self.assertEqual(len(parsed), 2)


if __name__ == "__main__":
    unittest.main()
