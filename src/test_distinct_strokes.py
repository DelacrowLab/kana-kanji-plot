"""Check the stroke paths against the rows and junctions in the three outlines."""
import unittest

from fontTools.ttLib import TTCollection, TTFont

from catalog_data import HERE, load_catalog
from plot_font import generate
from test_font_components import installed_test_fonts

SAMPLE = '槊臀善繕膳難甃闥歔瓦渊蔡懃'


class DistinctStrokeTests(unittest.TestCase):
    def check_positions(self, glyphs):
        def stroke(ch, number):
            return glyphs[ch]['strokes'][number - 1]

        for ch, n in [('槊', 9), ('臀', 16)]:
            with self.subTest(ch=ch):
                upper, lower = stroke(ch, n), stroke(ch, n + 1)
                for side in (1, 3):
                    self.assertGreater(lower[side], upper[side] + 10)
                self.assertLess(abs(lower[1] - lower[3]), 4)
        for ch, n in [('善', 7), ('繕', 13), ('膳', 11)]:
            with self.subTest(ch=ch):
                left, right = stroke(ch, n), stroke(ch, n + 1)
                stem = stroke(ch, n - 1)[2]
                self.assertLess(left[2], stem - 9)
                self.assertGreater(right[2], stem + 9)
        with self.subTest(ch='難'):
            self.assertGreater(stroke('難', 10)[0], stroke('難', 8)[0] + 16)
        with self.subTest(ch='甃'):
            self.assertGreater(stroke('甃', 13)[1], stroke('甃', 10)[1] + 9)
        with self.subTest(ch='闥'):
            self.assertGreater(stroke('闥', 11)[2], stroke('闥', 10)[2] + 15)
        with self.subTest(ch='歔'):
            left, right = stroke('歔', 7), stroke('歔', 10)
            self.assertLess(abs(left[3] - right[1]), 4)
            self.assertLess(left[2], right[0] - 6)
            self.assertLess(right[1], stroke('歔', 12)[3] - 7)

        with self.subTest(ch='瓦'):
            side, cross = stroke('瓦', 2), stroke('瓦', 3)
            self.assertGreater(side[3], 165)
            self.assertGreater(cross[2], side[2] + 35)
        with self.subTest(ch='渊'):
            self.assertLess(abs(stroke('渊', 10)[0] - stroke('渊', 8)[0]), 6)
        with self.subTest(ch='蔡'):
            self.assertGreater(stroke('蔡', 9)[0] - stroke('蔡', 4)[0], 28)
        with self.subTest(ch='懃'):
            for n in (7, 9):
                self.assertGreater(stroke('懃', n + (2 if n == 7 else 1))[1],
                                   stroke('懃', n)[1] + 8)

    def test_noto(self):
        self.check_positions(load_catalog(HERE / 'combined.json')['glyphs'])
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            self.check_positions(generate(font, SAMPLE, 400)['glyphs'])

    def test_installed(self):
        for path, name in installed_test_fonts():
            with self.subTest(font=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                self.check_positions(generate(font, SAMPLE, None)['glyphs'])
