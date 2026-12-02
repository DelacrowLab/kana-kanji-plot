import copy
import unittest

import numpy as np
from fontTools.svgLib.path import parse_path

from alignment import disk_fits
from catalog_data import HERE, load_catalog
from component_axes import FRAME, LIFT, align_component_axes
from containment import InkBoundary
from geometry import SamplingPen
from marker_size import MARGIN
from position_audit import audit_positions


class ComponentAxesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = load_catalog(HERE / 'combined.json')['glyphs']

    def test_lift_continues_past_vertical_stem(self):
        for c, n, bend, x, y in [
            ('氏', 1, [69.83, 182.61], 124.6, 171.8),
            ('民', 2, [68.16, 180.47], 123.0, 172.0),
        ]:
            with self.subTest(character=c):
                glyph = copy.deepcopy(self.g[c])
                glyph['strokes'][n][2:] = bend.copy()
                self.assertEqual(audit_positions({c: glyph})['findings'][c][0]['feature'], LIFT)
                trace = [[None, None] for _ in glyph['strokes']]
                align_component_axes(glyph, [(LIFT, [n, n + 1])], trace)
                self.assertEqual(glyph['strokes'], self.g[c]['strokes'])
                self.assertEqual(trace[n][1], LIFT)
                point = np.array(glyph['strokes'][n][2:])
                np.testing.assert_allclose(point, [x, y], atol=0.1)
                pen = SamplingPen()
                parse_path(glyph['outline'], pen)
                ink = InkBoundary([np.array(p) for p in pen.paths], find_faces=False)
                self.assertTrue(disk_fits(ink, point, glyph['radii'][n][1], margin=MARGIN))

    def test_rails_and_horizontal_levels(self):
        for c, fold, wall in [('郎', 1, 4), ('良', 1, 4), ('根', 4, 7), ('響', 3, 6), ('卿', 5, 4)]:
            with self.subTest(character=c):
                p = np.asarray(self.g[c]['strokes']).reshape(-1, 2, 2)
                middle, bottom = fold + 1, fold + 2
                np.testing.assert_array_equal(p[fold, 0], p[wall, 0])
                self.assertEqual(len(set(p[[fold, wall, middle, bottom], 0, 0])), 1)
                self.assertEqual(len(set(p[[fold, middle, bottom], 1, 0])), 1)
                for n in (middle, bottom):
                    self.assertEqual(p[n, 0, 1], p[n, 1, 1])
                self.assertEqual(p[fold, 1, 1], p[bottom, 1, 1])
                if c in '郎良':
                    self.assertEqual(p[0, 1, 1], p[fold, 0, 1])
                    self.assertEqual(p[0, 0, 0], p[0, 1, 0])

    def test_initial_report_and_idempotence(self):
        c = '郎'
        glyph = copy.deepcopy(self.g[c])
        roles = [(FRAME, (1, 2, 3, 4, 0))]
        glyph['strokes'][0][3] = 71.05
        warnings = audit_positions({c: glyph})['findings'][c]
        self.assertEqual([(w['stroke'], w['side'], w['feature']) for w in warnings], [(1, 'end', FRAME)])
        trace = [[None, None] for _ in glyph['strokes']]
        for _ in range(2):
            align_component_axes(glyph, roles, trace)
            self.assertEqual(glyph, self.g[c])
