"""Check the three strokes of 女 against the different junctions in the fonts."""
import unittest

from fontTools.ttLib import TTCollection, TTFont

from catalog_data import HERE, load_catalog
from plot_font import generate
from test_font_components import installed_test_fonts

SAMPLE = '女安妻案好妹茹姦窶髏'


class OnnaTests(unittest.TestCase):
    def check_positions(self, glyphs):
        for ch, start in [('女', 0), ('安', 3), ('妻', 5), ('案', 3)]:
            with self.subTest(wide=ch):
                first, second, bar = glyphs[ch]['strokes'][start:start + 3]
                self.assertAlmostEqual(second[1], bar[1], delta=1)
                self.assertLess(second[0], bar[2] - 10)
                self.assertGreater(second[0], first[0] + 15)
        with self.subTest(branch='女'):
            # Lower edge of the horizontal bar meets the right branch at x=152..170.
            self.assertGreater(glyphs['女']['strokes'][1][0], 152)
        with self.subTest(terminal='案'):
            # The second stroke ends to the left of the fold, just above 木.
            self.assertLess(glyphs['案']['strokes'][4][2], 67)
            self.assertGreater(glyphs['案']['strokes'][4][3], 120)
        for ch, start in [('好', 0), ('妹', 0), ('茹', 3)]:
            with self.subTest(radical=ch):
                first, second, bar = glyphs[ch]['strokes'][start:start + 3]
                self.assertEqual(second[:2], bar[2:])
                self.assertLess(first[1], bar[1] - 12)
        for ch, rows in [('髏', (6, 8, 9)), ('窶', (8, 9, 11))]:
            with self.subTest(rows=ch):
                top, middle, bottom = [glyphs[ch]['strokes'][i][1] for i in rows]
                self.assertGreater(middle, top + 6)
                self.assertGreater(bottom, middle + 6)
        for start in (0, 3, 6):
            with self.subTest(repeated=start):
                first, second, bar = glyphs['姦']['strokes'][start:start + 3]
                self.assertGreater(second[0], first[0] + 9)
                self.assertAlmostEqual(second[1], bar[1], delta=2)

    def test_catalog_and_generation(self):
        self.check_positions(load_catalog(HERE / 'combined.json')['glyphs'])
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            self.check_positions(generate(font, SAMPLE, 400)['glyphs'])

    def test_installed_gothic_faces(self):
        for path, name in installed_test_fonts():
            with self.subTest(font=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                self.check_positions(generate(font, SAMPLE, None)['glyphs'])
