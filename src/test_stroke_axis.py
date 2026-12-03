import copy
import unittest

from fontTools.ttLib import TTFont

from catalog_data import HERE, load_catalog
from plot_font import generate
from precompute import read_json
from stroke_axis import center_stroke_axes


class StrokeAxisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog(HERE/'combined.json')['glyphs']
        cls.paths = read_json(HERE/'education-source.json')['characters']

    def test_exposed_tip_is_reproducible_and_review_can_lock_it(self):
        glyph = copy.deepcopy(self.catalog['布'])
        glyph['strokes'][0][2:] = [53.0, 141.75]
        old = copy.deepcopy(glyph)
        center_stroke_axes(glyph, self.paths['布'], locked=[1])
        self.assertEqual(glyph, old)

        center_stroke_axes(glyph, self.paths['布'])
        self.assertEqual(glyph['strokes'][0][2:], [51.79, 140.12])
        self.assertEqual(glyph, self.catalog['布'])
        center_stroke_axes(glyph, self.paths['布'])
        self.assertEqual(glyph, self.catalog['布'])

    def test_initial_font_generation_matches_published_tips(self):
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            glyphs = generate(font, 'ハ布玖疏', 400)['glyphs']
        for c, stroke, expected in [('ハ', 0, [59.15, 170.74]), ('布', 0, [51.79, 140.12]),
                                    ('玖', 4, [105.37, 118.5]), ('疏', 9, [98.35, 189.52])]:
            with self.subTest(character=c):
                self.assertEqual(glyphs[c]['strokes'][stroke][2:], expected)
                self.assertEqual(self.catalog[c]['strokes'][stroke][2:], expected)

    def test_reviewed_falling_ends_include_kana_and_multiple_strokes(self):
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            result = generate(font, 'い火返', 400)['glyphs']
        for c, number, point in [('い', 2, [178.75, 147.02]), ('火', 4, [186.48, 187.81]),
                                 ('返', 4, [187.83, 165.84]), ('返', 7, [190.26, 185.36])]:
            with self.subTest(character=c, stroke=number):
                self.assertEqual(result[c]['strokes'][number-1][2:], point)
                self.assertEqual(self.catalog[c]['strokes'][number-1][2:], point)

    def test_falling_end_uses_the_reviewed_jis_marker_size(self):
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            regular = generate(font, '墺礇', 400)['glyphs']
            bold = generate(font, '墺礇', 700)['glyphs']
        for c, stroke, radius, end in [('墺', 16, 3.23, [190.05, 190.50]),
                                       ('礇', 18, 3.02, [190.73, 190.66])]:
            with self.subTest(character=c):
                self.assertEqual(regular[c]['strokes'][stroke-1][2:], end)
                self.assertEqual(set(r for pair in regular[c]['radii'] for r in pair), {radius})
                self.assertNotEqual(bold[c]['strokes'][stroke-1][2:], end)

    def test_reviewed_center_requires_the_same_input_geometry(self):
        original = copy.deepcopy(self.catalog['探'])
        original['strokes'][5][:2] = [130.93, 73.27]
        for change in ('none', 'lock', 'radius', 'outline', 'position'):
            with self.subTest(change=change):
                glyph = copy.deepcopy(original)
                if change == 'radius':
                    glyph['radii'][5][0] -= .1
                elif change == 'outline':
                    glyph['outline'] += ' '
                elif change == 'position':
                    glyph['strokes'][5][0] += .01
                before = glyph['strokes'][5][:2]
                center_stroke_axes(glyph, self.paths['探'], character='探',
                                   locked=[10] if change == 'lock' else [])
                self.assertEqual(glyph['strokes'][5][:2],
                                 [130.58, 73.27] if change == 'none' else before)

    def test_independent_raster_measurement_can_veto_a_move(self):
        # The trial found a vector proposal for each of these. On the complete
        # rendered glyph, the side walls were ambiguous or the residual too high.
        for c, index, side, old in [('激', 12, 1, [140.38, 112.88]),
                                    ('酸', 9, 1, [116.0, 115.0])]:
            with self.subTest(character=c):
                glyph = copy.deepcopy(self.catalog[c])
                center_stroke_axes(glyph, self.paths[c])
                self.assertEqual(glyph['strokes'][index][2*side:2*side+2], old)
