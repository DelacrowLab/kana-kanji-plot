import copy
import unittest
from zipfile import ZipFile

import numpy as np
from fontTools.svgLib.path import parse_path

from alignment import disk_fits
from catalog_data import HERE, load_catalog
from containment import InkBoundary
from geometry import SamplingPen
from marker_size import MARGIN
from plot_groups import load_groups
from position_audit import SOURCES, audit_positions, read_stroke_record
from precompute import read_json
from upward_hooks import align_upward_hooks


class UpwardHookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.glyphs = load_catalog(HERE / 'combined.json')['glyphs']

    def test_bend_moves_to_the_exposed_tip(self):
        # The rectangles cover the centers of the printed cuts, measured
        # independently from the outline. The old points are from the release.
        samples = {
            '七': (2, [183.08, 160.0], (182, 185, 155, 158)),
            '切': (2, [103.54, 153.58], (106, 109, 133, 136)),
            '窃': (7, [103.43, 173.21], (105, 108, 159, 163)),
            '砌': (7, [136.44, 154.4], (138, 141, 138, 141)),
            '四': (4, [164.66, 123.67], (167, 170, 107, 111)),
            '匹': (3, [177.23, 128.33], (180, 183, 105, 109)),
            '几': (2, [185.77, 178.44], (189, 192, 150, 154)),
        }
        commit = read_json(HERE / 'grade1-source.json')['commit']
        with ZipFile(SOURCES / 'kanjivg.zip') as archive:
            commands = {c: read_stroke_record(archive, commit, c, set())[0] for c in samples}
        groups = load_groups(samples, commands)
        old = {}
        for c, (number, before, (left, right, top, bottom)) in samples.items():
            with self.subTest(c=c):
                glyph = copy.deepcopy(self.glyphs[c])
                row = number - 1
                glyph['strokes'][row][2:] = before.copy()
                glyph['radii'] = [[4.0, 4.0] for _ in glyph['strokes']]
                old[c] = copy.deepcopy(glyph)
                trace = [[None, None] for _ in glyph['strokes']]
                hooks = dict(groups[c])['upward-hook']
                align_upward_hooks(glyph, hooks, trace)
                self.assertEqual(trace[row][1], 'upward-hook')
                self.assertEqual(glyph, self.glyphs[c])
                x, y = glyph['strokes'][row][2:]
                self.assertTrue(left < x < right and top < y < bottom)
                self.assertEqual(len({r for pair in glyph['radii'] for r in pair}), 1)
                pen = SamplingPen()
                parse_path(glyph['outline'], pen)
                boundary = InkBoundary([np.array(p) for p in pen.paths], find_faces=False)
                self.assertTrue(
                    disk_fits(boundary, np.array([x, y]), glyph['radii'][row][1], margin=MARGIN)
                )
                align_upward_hooks(glyph, hooks, trace)
                self.assertEqual(glyph, self.glyphs[c])
        warnings = audit_positions(old)['findings']
        self.assertEqual(
            {
                (c, w['stroke'], w['side'])
                for c, rows in warnings.items()
                for w in rows
                if w['feature'] == 'upward-hook'
            },
            {(c, n, 'end') for c, (n, _, _) in samples.items()},
        )
        self.assertEqual(audit_positions({c: self.glyphs[c] for c in samples})['findings'], {})

    def test_upright_on_a_separate_stroke(self):
        # The third stroke of 山 rises separately from the second stroke.
        for c in '山岩岸':
            self.assertFalse(
                any(
                    r['feature'] == 'upward-hook'
                    for r in audit_positions({c: self.glyphs[c]})['findings'].get(c, [])
                )
            )
