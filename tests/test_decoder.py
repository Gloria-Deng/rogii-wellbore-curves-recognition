"""Unit tests for the self-contained wellbore curve embedding decoder."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embedding_decoder import decode_curves


class DecoderTests(unittest.TestCase):
    def test_separates_two_parallel_well_tracks(self):
        h, w = 220, 64
        prob = np.zeros((h, w), dtype=np.uint8)
        emb = np.zeros((4, h, w), dtype=np.float32)

        # Left track near x=15, right track near x=45 with distinct embeddings
        prob[:, 14:17] = 220
        emb[0, :, 14:17] = 3.0
        prob[:, 44:47] = 220
        emb[1, :, 44:47] = 3.0

        curves = decode_curves(prob, emb, thr=90, near_r=200, gap_max=600, emb_t=1.2, min_track=100)
        self.assertEqual(len(curves), 2)
        xs = sorted(np.mean([pt[0] for pt in c]) for c in curves)
        self.assertAlmostEqual(xs[0], 15.0, delta=1.5)
        self.assertAlmostEqual(xs[1], 45.0, delta=1.5)


if __name__ == "__main__":
    unittest.main()
