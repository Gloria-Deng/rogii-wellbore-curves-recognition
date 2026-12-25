"""Unit tests for Dec 19-20 stroke geometry refinement, relinking, and H20 policy."""
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "dec19"))
sys.path.insert(0, str(ROOT / "src" / "dec20"))

import geometry
import methods
import policies
import optimize
import separation
import recovery


def make_dense_segment(y_start, y_end, x_base=100.0, width=8.0):
    """Build a synthetic dense stroke with paired left/right vertices per depth row."""
    pts = []
    for y in range(y_start, y_end, 1):
        pts.append([x_base - width * 0.5, float(y)])
        pts.append([x_base + width * 0.5, float(y)])
    return np.array(pts, dtype=np.float64)


def make_sampled_curve(y_start, y_end, step=4, amp=10.0, x_base=200.0):
    """Build a regularly sampled sinusoidal trajectory (step=2 or 4)."""
    ys = np.arange(y_start, y_end, step, dtype=np.float64)
    xs = x_base + amp * np.sin((ys - y_start) / 20.0)
    return np.column_stack([xs, ys])


class Dec19GeometryTests(unittest.TestCase):
    def test_dense_gap_bridging_same_window(self):
        a = make_dense_segment(100, 180, x_base=50.0)
        b = make_dense_segment(210, 290, x_base=54.0)
        merged = geometry.gaps([a, b], "dense")
        self.assertEqual(len(merged), 1)
        self.assertEqual(len(merged[0]), len(a) + len(b))

    def test_dense_gap_respects_window_boundary(self):
        a = make_dense_segment(1550, 1595, x_base=50.0)
        b = make_dense_segment(1605, 1660, x_base=50.0)
        merged = geometry.gaps([a, b], "dense")
        self.assertEqual(len(merged), 2)

    def test_wide_correction_pulls_excess_turns_inward(self):
        a = make_dense_segment(100, 160, x_base=100.0, width=16.0)
        out = geometry.adjust(a, "wide")
        self.assertEqual(out.shape, a.shape)
        # Depth coordinates must remain unchanged
        np.testing.assert_allclose(out[:, 1], a[:, 1])
        # Lateral excursion should decrease on interior repeated rows
        self.assertLess(np.std(out[2:-2, 0]), np.std(a[2:-2, 0]))

    def test_methods_mix_preserves_shape_and_depth_bounds(self):
        a = make_dense_segment(100, 180, x_base=120.0, width=14.0)
        out = methods.apply([[a]], "mix")
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0][0].shape, a.shape)
        self.assertTrue(np.all(out[0][0][:, 1] >= 0.0))
        self.assertTrue(np.all(out[0][0][:, 1] < 1600.0))


class Dec20PolicyTests(unittest.TestCase):
    def test_policies_contain_h20_and_alternatives(self):
        for key in ("E", "F", "G", "H", "I"):
            self.assertIn(key, policies.policies)
            self.assertIn(key, policies.descriptions)
        self.assertEqual(policies.policies["H"], "wide+votes+multi+edge")

    def test_connect_wide_joins_complementary_fragments(self):
        c1 = [make_dense_segment(100, 300, x_base=80.0, width=4.0)]
        c2 = [make_dense_segment(360, 620, x_base=84.0, width=4.0)]
        joined, count = separation.connect([c1, c2], "wide")
        self.assertEqual(count, 1)
        self.assertEqual(len(joined), 1)

    def test_connect_wide_ignores_short_stubs(self):
        c1 = [make_dense_segment(100, 130, x_base=80.0, width=4.0)]  # span 29 < 48
        c2 = [make_dense_segment(160, 420, x_base=81.0, width=4.0)]
        joined, count = separation.connect([c1, c2], "wide")
        self.assertEqual(count, 0)
        self.assertEqual(len(joined), 2)

    def test_h20_revise_pipeline_end_to_end(self):
        c1 = [make_dense_segment(100, 300, x_base=80.0, width=10.0)]
        c2 = [make_dense_segment(350, 600, x_base=82.0, width=10.0)]
        c3 = [make_sampled_curve(100, 500, step=4, amp=12.0, x_base=240.0)]
        out, stats = optimize.revise([c1, c2, c3], policies.policies["H"], hints=[])
        merges, adds, changed = stats
        self.assertEqual(merges, 1)
        self.assertEqual(adds, 0)
        self.assertGreater(changed, 0)
        self.assertEqual(len(out), 2)

    def test_recovery_suggest_identifies_missing_parallel_track(self):
        # 5 tracks in adjacent window (window 0), 4 tracks in window 1, 5 tracks in alt
        main = []
        for idx in range(5):
            x = 100.0 + idx * 40.0
            segs = [make_sampled_curve(0, 1596, step=4, amp=2.0, x_base=x)]
            if idx < 4:
                segs.append(make_sampled_curve(1600, 3196, step=4, amp=2.0, x_base=x))
            main.append(segs)

        alt = [[make_sampled_curve(1600, 3196, step=4, amp=2.0, x_base=100.0 + idx * 40.0)] for idx in range(5)]
        hints = recovery.suggest(main, alt)
        self.assertGreaterEqual(len(hints), 1)
        out, n_added = recovery.supplement(main, hints, "votes")
        self.assertEqual(n_added, 1)
        self.assertEqual(len(out), len(main) + 1)


if __name__ == "__main__":
    unittest.main()
