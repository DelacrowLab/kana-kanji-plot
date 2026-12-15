"""Check the stroke paths against the rows and junctions in the three outlines."""
import unittest

from fontTools.ttLib import TTCollection, TTFont

from catalog_data import HERE, load_catalog
from plot_font import generate
from test_font_components import installed_test_fonts

SAMPLE = '圖獣驟鋤寨鐐鈬弾蝉箪鑾尋'


class FamilyEndpointTests(unittest.TestCase):
    def check_positions(self, glyphs):
        # The short stem sits between the upper box and the horizontal of 回.
        x, y, u, v = glyphs['圖']['strokes'][5]
        self.assertTrue(111 < x < 127 and abs(u - x) < 4 and 80 < y < 94 and 98 < v < 109)
        # The last slant of ⺍ must finish above the first row of 田 / 単.
        for ch, n, xmin in [('獣', 3, 97), ('弾', 6, 155), ('蝉', 9, 158), ('箪', 9, 144)]:
            with self.subTest(ch=ch):
                slant, side = glyphs[ch]['strokes'][n - 1:n + 1]
                self.assertGreater(slant[2], xmin)
                self.assertLess(slant[3], side[1] + 2)
        for ch, n, axis, low, high in [
            ('驟', 19, 0, 164, 189), ('驟', 20, 0, 139, 157),
            ('鋤', 10, 3, 153, 175), ('寨', 11, 1, 143, 159),
            ('鐐', 11, 1, 58, 77), ('鈬', 9, 2, 174, 190),
        ]:
            with self.subTest(ch=ch, stroke=n):
                value = glyphs[ch]['strokes'][n - 1][axis]
                self.assertTrue(low < value < high, (value, low, high))
        for ch, n, xmin in [('鑾', 7, 128), ('尋', 9, 170)]:
            with self.subTest(ch=ch):
                fold, bottom = glyphs[ch]['strokes'][n - 2:n]
                self.assertLess(abs(bottom[3] - bottom[1]), 4)
                self.assertGreater(bottom[2], xmin)
                self.assertLess(abs(fold[3] - bottom[3]), 4)

    def test_noto(self):
        self.check_positions(load_catalog(HERE / 'combined.json')['glyphs'])
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            self.check_positions(generate(font, SAMPLE, 400)['glyphs'])

    def test_installed(self):
        for path, name in installed_test_fonts():
            with self.subTest(font=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                self.check_positions(generate(font, SAMPLE, None)['glyphs'])
