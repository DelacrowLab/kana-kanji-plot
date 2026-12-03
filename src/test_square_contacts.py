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
from square_contacts import align_enclosure_base, align_see_base, align_square_contacts, align_ten_top, measured_contact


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

    def test_dan_closing_bar_meets_both_uprights(self):
        source = read_json(HERE/'education-source.json')
        paths = source['characters']['団']
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            outline = Builder(font, '団', {'団': paths}).outlines['団']
            _, glyph, trace = compute_character('団', outline, paths, source['components']['団'])
        left, right = glyph['strokes'][0][2:], glyph['strokes'][1][2:]
        self.assertEqual(glyph['strokes'][-1], [left[0], 178.95, right[0], 178.95])
        self.assertEqual((left[1], right[1]), (188.2, 188.2))
        self.assertEqual(trace[-1][:2], ['enclosure-upright']*2)
        self.assertEqual(glyph['strokes'], load_catalog(HERE/'combined.json')['glyphs']['団']['strokes'])

        # A host tip off the measured vertical centerline is insufficient evidence.
        glyph['strokes'][-1] = [57.73, 178.95, 181.93, 178.95]
        glyph['strokes'][0][2] += 1
        before = copy.deepcopy(glyph)
        align_enclosure_base(glyph, [0, 1, 5], trace)
        self.assertEqual(glyph, before)

    def test_ten_upper_bar(self):
        glyph = load_catalog(HERE/'combined.json')['glyphs']['天']
        self.assertEqual(glyph['strokes'][0][1::2], [56.19, 56.19])
        self.assertEqual(glyph['strokes'][2][:2], [118.33, 56.19])
        before = copy.deepcopy(glyph)
        before['strokes'][2][1] = 54.11
        trace = [['face', 'face'] for _ in before['strokes']]
        align_ten_top(before, range(4), trace)
        self.assertEqual(before, glyph)
        self.assertEqual(trace[2][0], 'square-on-1')
        align_ten_top(before, range(4), trace)
        self.assertEqual(before, glyph)

        for protect in ('reviewed', 'tilted'):
            with self.subTest(protect=protect):
                before = copy.deepcopy(glyph)
                before['strokes'][2][1] = 54.11
                trace[2][0] = 'reviewed' if protect == 'reviewed' else 'face'
                if protect == 'tilted':
                    before['strokes'][0][3] += 2
                expected = copy.deepcopy(before)
                align_ten_top(before, range(4), trace)
                self.assertEqual(before, expected)

    def test_eye_base_and_both_legs_from_font(self):
        catalog = load_catalog(HERE/'combined.json')['glyphs']
        source = read_json(HERE/'education-source.json')
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            for c, first, y in [('見', 0, 135.67), ('親', 9, 139.12)]:
                with self.subTest(character=c):
                    paths = source['characters'][c]
                    outline = Builder(font, c, {c: paths}).outlines[c]
                    _, glyph, trace = compute_character(c, outline, paths, source['components'][c])
                    strokes = glyph['strokes'][first:first+7]
                    ys = [strokes[0][3], strokes[1][3], *strokes[4][1::2], strokes[5][1], strokes[6][1]]
                    self.assertEqual(ys, [y]*6)
                    self.assertEqual(strokes, catalog[c]['strokes'][first:first+7])
                    before = copy.deepcopy(glyph)
                    align_see_base(glyph, range(first, first+7), trace)
                    self.assertEqual(before, glyph)

    def test_eye_base_preserves_reviewed_points_and_rejects_thin_band(self):
        catalog = load_catalog(HERE/'combined.json')['glyphs']
        for c in ('見', '覽'):
            glyph = copy.deepcopy(catalog[c])
            members = range(len(glyph['strokes'])-7, len(glyph['strokes']))
            trace = [['joint', 'joint'] for _ in glyph['strokes']]
            if c == '見':
                glyph['strokes'][-2][1] += 1
                trace[-2][0] = 'reviewed'
            before = copy.deepcopy(glyph)
            align_see_base(glyph, members, trace)
            self.assertEqual(before, glyph, c)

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
