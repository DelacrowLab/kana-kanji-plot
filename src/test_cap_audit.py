import unittest

import numpy as np

from fontTools.svgLib.path import parse_path

from audit_plots import ROOT, bundled, component_dot_indices, inspect
from cap_audit import cap_findings, roof_cap_findings, short_dot_findings
from geometry import SamplingPen
from containment import InkBoundary


class ExposedCapTests(unittest.TestCase):
    def test_short_detached_dot_pair(self):
        wall = np.array([[10., 10.], [17., 10.], [17., 32.], [10., 32.], [10., 10.]])
        contours = [wall, wall+[18, 0]]
        rows = [[13.5, 19., 13.5, 28.9], [31.5, 13.1, 31.5, 28.9]]
        ink = InkBoundary(contours, find_faces=False)
        def findings(types):
            return list(short_dot_findings(rows, types, contours, np.full((2, 2), 3.), ink))
        self.assertFalse(findings(['㇔', '㇑']))
        finding, = findings(['㇔', '㇔'])
        self.assertEqual((finding['stroke'], finding['side']), (1, 0))
        np.testing.assert_allclose(finding['measured'], [13.5, 13.], atol=.15)
        rows[0][:2] = finding['measured']
        self.assertFalse(findings(['㇔', '㇔']))

    def test_tsu_group_includes_the_left_falling_stroke(self):
        types = ['㇔', '㇔', '㇒', '㇒']
        indices = component_dot_indices(types, [('⺍', [0, 1, 2])])
        self.assertEqual(indices, {0, 1, 2})
        wall = np.array([[10., 10.], [17., 10.], [17., 32.], [10., 32.], [10., 10.]])
        contours = [wall+np.array([i, 0.]) for i in np.array([0, 18, 36, 54])]
        rows = [[13.5+i, 14.2, 13.5+i, 28.9] for i in (0, 18, 36, 54)]
        ink = InkBoundary(contours, find_faces=False)
        found = list(short_dot_findings(rows, types, contours, np.full((4, 2), 3.), ink,
                                        component_dots=indices))
        self.assertEqual([(v['stroke'], v['side']) for v in found], [(1, 0), (2, 0), (3, 0)])

    def test_short_roof_legs_and_shared_end(self):
        # The left leg projects below a broad bar. The right end is shared.
        wall = np.array([[20, 40], [90, 40], [90, 58], [82, 58],
                         [82, 49], [28, 49], [28, 58], [20, 58], [20, 40]])
        ink = InkBoundary([wall], find_faces=False)
        rows = [[24., 44., 24., 50.], [24., 44., 86., 50.], [86., 50., 86., 54.]]
        radii = np.full((3, 2), 3.)
        def findings():
            return list(roof_cap_findings(rows, [[0, 1]], radii, ink))
        found, = findings()
        self.assertEqual((found['stroke'], found['side']), (1, 1))
        np.testing.assert_allclose(found['measured'], [24., 55.], atol=.05)
        rows[0][2:] = found['measured']
        self.assertFalse(findings())

    def test_rotated_bar_in_both_writing_directions(self):
        for angle in (0, .37, 1.57):
            axis = np.array([np.cos(angle), np.sin(angle)])
            normal = np.array([-axis[1],axis[0]])
            origin = np.array([80.,80.])
            ends = np.array([origin, origin+60*axis])
            wall = np.array([ends[0]-5*normal, ends[1]-5*normal,
                             ends[1]+5*normal, ends[0]+5*normal, ends[0]-5*normal])
            ink = InkBoundary([wall], find_faces=False)
            for reverse in (False, True):
                centers = np.array([origin+10*axis, ends[1]-3.2*axis])
                path = np.linspace(*ends, 61)
                if reverse:
                    centers, path = centers[::-1], path[::-1]
                def findings():
                    return list(cap_findings(centers.reshape(1,4), [path], [wall],
                                             np.full((1,2),3.), ink))
                flag, = findings()
                self.assertEqual(flag['side'], int(reverse))
                self.assertGreater(flag['advance'], 6)
                centers[flag['side']] = flag['measured']
                self.assertEqual(findings(), [])

    def test_rounded_face_with_a_recessed_endpoint(self):
        pen = SamplingPen()
        parse_path('M21 45 H99 Q100 45 100 46 V54 Q100 55 99 55 H21 '
                   'Q20 55 20 54 V46 Q20 45 21 45 Z', pen)
        wall = np.array(pen.paths[0])
        ink = InkBoundary([wall], find_faces=False)
        path = np.linspace([20., 50.], [100., 50.], 64)
        rows = [[24., 50., 90., 50.]]
        def audit():
            return list(cap_findings(rows, [path], [wall], np.full((1, 2), 4.), ink))
        finding, = audit()
        self.assertEqual((finding['stroke'], finding['side']), (1, 1))
        np.testing.assert_allclose(finding['measured'], [96., 50.], atol=.15)
        rows[0][2:] = finding['measured']
        self.assertFalse(audit())

    def test_rounded_yu_end_faces(self):
        for c, n, side, old in [('三', 3, 1, [185.0, 174.55]),
                                ('八', 2, 1, [186.72, 174.3]),
                                ('公', 4, 0, [140.56, 138.37])]:
            glyph = bundled(c, 'yu', ROOT/'font-plots')
            if glyph is None:
                self.skipTest('Requires local Yu Gothic outlines')
            pair = slice(2*side, 2*side+2)
            glyph['strokes'][n-1][pair] = old
            def candidates():
                return [r for r in inspect(c, 'input', glyph, 4, True, calibrated=False)
                        if (r['kind'], r.get('stroke'), r.get('side')) ==
                        ('recessed-exposed-cap', n, side)]
            with self.subTest(c=c):
                found, = candidates()
                glyph['strokes'][n-1][pair] = found['measured']
                self.assertFalse(candidates())
