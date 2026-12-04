import copy
import unittest

import numpy as np
from fontTools.ttLib import TTFont
from fontTools.svgLib.path import parse_path

from alignment import disk_fits
from catalog_data import HERE, load_catalog
from component_review import SOURCE, apply_glyph_review
from containment import InkBoundary
from geometry import SamplingPen
from marker_size import MARGIN
from precompute import read_json
from plot_font import generate


class ComponentReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.glyphs = load_catalog(HERE / 'combined.json')['glyphs']
        cls.records = read_json(SOURCE)

    def test_published_positions_fit_the_outline(self):
        for character, record in self.records.items():
            with self.subTest(character=character):
                glyph = self.glyphs[character]
                pen = SamplingPen()
                parse_path(glyph['outline'], pen)
                ink = InkBoundary([np.asarray(p) for p in pen.paths], find_faces=False)
                for stroke, side, before, after in record['points']:
                    self.assertNotEqual(before, after)
                    self.assertEqual(glyph['strokes'][stroke-1][side*2:side*2+2], after)
                    self.assertTrue(disk_fits(ink, np.array(after), glyph['radii'][stroke-1][side], margin=MARGIN))
                self.assertEqual(len({r for pair in glyph['radii'] for r in pair}), 1)
                second = copy.deepcopy(glyph)
                apply_glyph_review(character, second, record)
                self.assertEqual(second, glyph)

    def test_changed_source_requires_review(self):
        glyph = copy.deepcopy(self.glyphs['油'])
        record = self.records['油']
        n, side = record['points'][0][:2]
        glyph['strokes'][n-1][2*side] += 1
        with self.assertRaisesRegex(ValueError, 'endpoint'):
            apply_glyph_review('油', glyph, record)

    def test_distinct_bands_and_stroke_tips(self):
        for character, number in [('油', 7), ('抽', 7), ('宙', 7), ('届', 7)]:
            strokes = self.glyphs[character]['strokes']
            self.assertGreater(strokes[number-1][1], strokes[number-4][1]+12)
            self.assertLess(strokes[number-1][1], strokes[number][1]-12)
        for character, number in [('素', 6), ('繁', 12), ('淡', 4)]:
            points = np.reshape(self.glyphs[character]['strokes'][number-1], (2, 2))
            self.assertGreater(np.linalg.norm(points[1]-points[0]), 14)

    def test_reviewed_hook_tips_match_first_generation(self):
        records = read_json(SOURCE.with_name('hook-tips.json'))
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            result = generate(font, '寸丁', 400)['glyphs']
        for c, glyph in result.items():
            for n, side, before, after in records[c]['points']:
                self.assertEqual(glyph['strokes'][n-1][2:], after)
                self.assertEqual(self.glyphs[c]['strokes'][n-1][2:], after)

    def test_reviewed_branches_match_initial_generation(self):
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            initial = generate(font, '資廸', 400)['glyphs']
        for glyphs in (self.glyphs, initial):
            self.assertEqual(glyphs['資']['strokes'][3][:2], [112.87, 60.28])
            self.assertEqual(glyphs['資']['strokes'][5][:2], [142.19, 62.4])
            self.assertEqual(glyphs['廸']['strokes'][3], [109.01, 114.64, 182.03, 114.64])

    def test_exposed_caps_match_first_generation(self):
        records = read_json(SOURCE.with_name('exposed-cap-reviewed.json'))
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            initial = generate(font, '属昼諤', 400)['glyphs']
        for c, glyph in initial.items():
            for n, side, _, after in records[c]['points']:
                for result in (self.glyphs[c], glyph):
                    self.assertEqual(result['strokes'][n-1][2*side:2*side+2], after, c)
                    self.assertEqual(result['radii'][n-1][side], records[c]['expectedRadius'], c)
        self.assertEqual(initial['諤']['strokes'][1:4], self.glyphs['諤']['strokes'][1:4])

    def test_buried_horizontal_starts(self):
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            result = generate(font, '冬移終', 400)['glyphs']
        records = read_json(SOURCE.with_name('junction-starts.json'))
        for c in ('冬', '移'):
            for n, side, before, after in records[c]['points']:
                for glyph in (result[c], self.glyphs[c]):
                    self.assertEqual(glyph['strokes'][n-1][2*side:2*side+2], after)
        self.assertEqual(result['冬']['strokes'][1][:2], [90.51, 64.99])
        self.assertEqual(result['冬']['strokes'][2][:2], [83.76, 73.12])
        self.assertEqual(result['終']['strokes'][7][:2], [128.98, 66.04])

    def test_song_hook_and_right_stem_match_first_generation(self):
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            strokes = generate(font, '歌', 400)['glyphs']['歌']['strokes']
        self.assertEqual(strokes, self.glyphs['歌']['strokes'])
        self.assertEqual(strokes[4][2:], [91.78, 113.05])
        self.assertEqual(strokes[12][:2], [156.63, 78.82])

    def test_matsuri_ends_match_catalog_and_first_generation(self):
        expected = {'祭': {5: [154.76, 98.76]}, '察': {8: [151.84, 117.44]},
                    '際': {4: [84.97, 88.83], 8: [163.93, 98.26]},
                    '擦': {11: [167.46, 116.64]}, '蔡': {8: [156.20, 119.27]}}
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            generated = generate(font, ''.join(expected), 400)['glyphs']
        for glyphs in (generated, self.glyphs):
            for c, ends in expected.items():
                for n, xy in ends.items():
                    with self.subTest(character=c, stroke=n):
                        self.assertEqual(glyphs[c]['strokes'][n-1][2:], xy)
            self.assertEqual(glyphs['際']['strokes'][6][:2], [91.0, 85.6])
            self.assertEqual(glyphs['察']['strokes'][4][:2], [77.9, 86.13])
