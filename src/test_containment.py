import unittest

import numpy as np

from containment import CLEARANCE, RADIUS, InkBoundary, _split_at_intersections


def rectangle(x0, y0, x1, y1):
    return np.array([[x0,y0], [x1,y0], [x1,y1], [x0,y1], [x0,y0]], dtype=float)


class MarkerTests(unittest.TestCase):
    def test_crossing_and_reversed_overlap_across_batches(self):
        # Two edges in the next batch intersect the first edge at 3, 5 and 7.
        isolated = [(0, y) for y in range(10, 105)]
        starts = np.array([(0, 0), *isolated, (7, 0), (5, -2)], dtype=float)
        vectors = np.array([(10, 0), *([(1, 0)] * len(isolated)), (-4, 0), (0, 4)])
        a, b = _split_at_intersections(starts, vectors)
        expected = np.array([(0, 0), (3, 0), (5, 0), (7, 0), (10, 0)])
        np.testing.assert_array_equal(a[:4], expected[:-1])
        np.testing.assert_array_equal(b[:4], expected[1:])
        np.testing.assert_array_equal(a[-4:], [(7, 0), (5, 0), (5, -2), (5, 0)])
        np.testing.assert_array_equal(b[-4:], [(5, 0), (3, 0), (5, 0), (5, 2)])
        np.testing.assert_array_equal(a[4:-4], isolated)

    def test_long_edge_partly_hidden_at_a_distant_overlap(self):
        boundary = InkBoundary([rectangle(0,0,90,6),rectangle(40,-8,50,14)])
        _,radius = boundary.fit_join(np.array([0.,3.]),np.array([1.,0.]))
        self.assertLess(radius,3)
        self.assertGreater(radius,2.6)

    def test_slanted_flat_cap(self):
        angle = .62
        rotate = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        boundary = InkBoundary([rectangle(0, -6, 60, 6) @ rotate.T])
        center, radius = boundary.fit(np.array([2, 2.8]) @ rotate.T)
        length, offset = center @ rotate
        self.assertLess(abs(offset), .02)
        self.assertLess(abs(length-(RADIUS+CLEARANCE+.2)), .02)
        self.assertEqual(radius, RADIUS)

    def test_midline_and_narrow_stroke(self):
        boundary = InkBoundary([rectangle(0, 0, 60, 5)])
        p, r = boundary.fit([26, .7])
        self.assertAlmostEqual(p[1], 2.5, places=2)
        self.assertLessEqual(r+CLEARANCE, 2.5)
        self.assertGreater(r, 2)

    def test_hole_is_clear_and_closed_seam_stays_closed(self):
        boundary = InkBoundary([rectangle(0,0,60,60), rectangle(6,6,54,54)[::-1]])
        p, r = boundary.fit_strokes(np.array([[30.,4.8], [30.,4.8]]))
        self.assertTrue(np.array_equal(p[0], p[1]))
        self.assertEqual(r[0], r[1])
        self.assertAlmostEqual(p[0,1], 3., places=2)
        self.assertLess(boundary.room(np.array([[20,20]]))[0], 0)


if __name__ == '__main__':
    unittest.main()
