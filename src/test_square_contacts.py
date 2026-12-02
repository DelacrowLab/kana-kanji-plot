import copy
import unittest
from zipfile import ZipFile

import numpy as np
from fontTools.ttLib import TTFont

from catalog_data import HERE, load_catalog
from containment import InkBoundary
from joyo import SOURCES, read_character
from kanji import compute_character
from precompute import Builder, read_json
from square_contacts import align_square_contacts, measured_contact


class SquareContactTests(unittest.TestCase):
    def test_corner_of_picture(self):
        catalog = load_catalog(HERE/'combined.json')['glyphs']
        glyph = copy.deepcopy(catalog['画'])
        glyph['strokes'][6][2] = 181.56
        trace = [['estimated', 'estimated'] for row in glyph['strokes']]
        cmds = read_json(HERE/'education-source.json')['characters']['画']
        align_square_contacts(glyph, cmds, trace)
        self.assertEqual(trace[6][1], 'square-on-8')
        self.assertEqual(glyph['strokes'][6][2:], [182.67, 174.60])
        self.assertEqual(glyph['strokes'][7][::2], [182.67, 182.67])
        self.assertEqual(glyph, catalog['画'])
        align_square_contacts(glyph, cmds, trace)
        self.assertEqual(glyph, catalog['画'])

    def test_corner_on_first_plot_without_reviewed_anchors(self):
        character = '凾'
        self.assertNotIn(character, read_json(SOURCES/'jis2-reviewed.json'))
        commit = read_json(HERE/'grade1-source.json')['commit']
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font, ZipFile(SOURCES/'kanjivg.zip') as archive:
            paths, boxes = read_character(archive, commit, character)
            outline = Builder(font, character, {character: paths}).outlines[character]
            _, glyph, trace = compute_character(character, outline, paths, boxes)
        published = load_catalog(HERE/'combined.json')['glyphs'][character]
        self.assertEqual(glyph['strokes'][7][2:], published['strokes'][7][2:])
        self.assertEqual(trace[7][1], 'square-on-9')
        self.assertEqual(glyph['strokes'][7][2], glyph['strokes'][8][0])
        self.assertEqual(glyph['strokes'][8][0], glyph['strokes'][8][2])

    def test_gap_crossing_and_slant(self):
        def rectangle(l, t, r, b):
            return np.array([(l,t), (r,t), (r,b), (l,b), (l,t)], dtype=float)

        def target(horizontal):
            ink = InkBoundary([rectangle(100,10,112,110), horizontal], find_faces=False)
            return measured_contact(ink, np.array([104.,83.]), 4, np.array([[106.,14.],[106.,106.]]), 0, -1)

        np.testing.assert_allclose(target(rectangle(20,78,105,88)), [106.,83.])
        self.assertIsNone(target(rectangle(20,78,99.85,88)))  # a real gap, smaller than one pixel
        self.assertIsNone(target(rectangle(20,78,135,88)))  # crosses the vertical
        tilted = np.array([[20.,40.], [105.,78.], [105.,88.], [20.,50.], [20.,40.]])
        self.assertIsNone(target(tilted))
