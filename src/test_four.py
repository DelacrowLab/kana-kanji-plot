"""Regression checks for the three cells and the two stems in 四-shaped components."""
import unittest
from fontTools.ttLib import TTCollection, TTFont
from catalog_data import HERE, load_catalog
from plot_font import generate
from test_font_components import installed_test_fonts


class FourShapeTests(unittest.TestCase):
    def check_cells(self, glyphs):
        for c, offset in [('西', 0), ('酒', 3), ('要', 0), ('酢', 0)]:
            with self.subTest(character=c):
                a = glyphs[c]['strokes'][offset:]
                # Both vertical strokes enter at the free horizontal bar above the frame.
                for i in (3, 4):
                    self.assertAlmostEqual(a[i][1], a[0][1], delta=1.5)
                    self.assertLess(a[i][1], a[1][1] - 10)
        # The last two bars of 酉 occupy separate rows on both sides.
        for side in (1, 3):
            a = glyphs['酢']['strokes']
            self.assertGreater(a[6][side] - a[5][side], 15)
        # The corners must enclose both interior strokes of 罒.
        a = glyphs['徳']['strokes'][5:10]
        self.assertGreater(a[1][2], a[3][2] + 12)
        self.assertGreater(a[4][2], a[3][2] + 12)
        # Distinguish an exposed hook from a stroke joining the wall.
        a = glyphs['西']['strokes']
        self.assertLess(a[4][2], a[2][2] - 7)
        a = glyphs['泗']['strokes'][3:]
        self.assertAlmostEqual(a[3][2], a[1][2], delta=3)

    def test_catalog_and_first_generation(self):
        self.check_cells(load_catalog(HERE / 'combined.json')['glyphs'])
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            self.check_cells(generate(font, '西酒要酢徳泗', 400)['glyphs'])

    def test_noto_catalog_matches_lower_rows(self):
        catalog = load_catalog(HERE / 'combined.json')['glyphs']
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            generated = generate(font, '覇盗', 400)['glyphs']
        for c in '覇盗':
            with self.subTest(character=c):
                self.assertEqual(generated[c]['strokes'], catalog[c]['strokes'])
        a = generated['覇']['strokes']
        self.assertAlmostEqual(a[11][3], a[10][3], delta=1)
        self.assertAlmostEqual(a[12][3], a[10][3], delta=1)

    def test_installed_gothic_faces(self):
        for path, name in installed_test_fonts():
            with self.subTest(font=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '西酒要酢徳泗黷蹲栗粟壊懐黶黨儻釁醸釀', None)['glyphs']
                self.check_cells(glyphs)
                a = glyphs['黷']['strokes']
                self.assertGreater(a[18][0] - a[17][0], 10)
                for c, upper, lower in [('栗', 6, 9), ('粟', 6, 8)]:
                    with self.subTest(character=c):
                        a = glyphs[c]['strokes']
                        self.assertGreater(a[lower - 1][1], a[upper - 1][3] + 2)
                for c in '壊懐':
                    with self.subTest(stem=c):
                        a = glyphs[c]['strokes']
                        self.assertLess(a[7][2] + 5, a[10][0])
                        self.assertLess(a[10][0], a[8][2] - 5)
                        # The short stem joins the bottom edge only in Hiragino.
                        if name == 'HiraKakuProN-W3':
                            self.assertAlmostEqual(a[10][1], a[9][1], delta=0.5)
                        else:
                            self.assertGreater(a[10][1], a[9][1] + 2)
                        self.assertAlmostEqual(a[10][3], a[11][1], delta=1)
                a = glyphs['蹲']['strokes']
                self.assertGreater(a[5][3], a[5][1] + 25)
                self.assertLess(a[7][3], 81)
                for c in '黷黶黨儻':
                    with self.subTest(black_component=c):
                        offset = 0 if c == '黷' else -12
                        a = glyphs[c]['strokes'][offset:]
                        for side in (0, 2):
                            self.assertLess(a[2][side], a[5][side])
                            self.assertGreater(a[3][side], a[5][side])
                        self.assertLess(a[4][1], a[6][1])
                        self.assertLess(a[6][1], a[7][1])
                        self.assertAlmostEqual(a[5][3], (a[7][1] + a[7][3]) / 2, delta=3)
                a = glyphs['釁']['strokes']
                self.assertGreater(a[13][3] - a[13][1], 12)
                self.assertAlmostEqual(a[13][3], a[12][3], delta=2)
                for c, stroke in [('醸', 18), ('釀', 22)]:
                    a = glyphs[c]['strokes']
                    self.assertGreater(a[stroke - 1][1], a[stroke - 3][1] + 8)
