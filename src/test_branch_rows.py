"""Check the stroke paths against the rows and junctions in the three outlines."""
import unittest

from fontTools.ttLib import TTCollection, TTFont

from catalog_data import HERE, load_catalog
from plot_font import generate
from test_font_components import installed_test_fonts

SAMPLE = '礫轢毎毒軟鼈麦麹長'


class BranchRowTests(unittest.TestCase):
    def check_positions(self, glyphs):
        def stroke(ch, number):
            return glyphs[ch]['strokes'][number - 1]

        for ch, n in [('礫', 17), ('轢', 19)]:
            with self.subTest(ch=ch):
                bar, stem, left, right = (stroke(ch, i) for i in range(n, n + 4))
                for branch in (left, right):
                    self.assertLess(abs(branch[1] - bar[1]), 5)
                    self.assertLess(abs(branch[0] - stem[0]), 8)
        for ch, n in [('毎', 3), ('毒', 5)]:
            with self.subTest(ch=ch):
                edge, top, stem = (stroke(ch, i) for i in range(n, n + 3))
                self.assertLess(edge[0] + 20, stem[0])
                self.assertLess(abs(edge[0] - top[0]), 5)
                self.assertGreater(edge[2], stem[2] + 50)
        with self.subTest(ch='軟'):
            left, bar, stem = (stroke('軟', i) for i in range(8, 11))
            self.assertLess(bar[1] + 12, left[3])
            # The central stroke is detached in some fonts.
            self.assertGreaterEqual(stem[1], bar[1] - 4)
            self.assertLess(bar[1], 86)
        with self.subTest(ch='鼈'):
            top, left, right = (stroke('鼈', i) for i in range(14, 17))
            self.assertGreater(top[3], top[1] + 8)
            self.assertLess(abs(left[1] - right[1]), 4)
            self.assertLess(abs(right[1] - top[3]), 4)
        for ch in '麦麹':
            with self.subTest(ch=ch):
                self.assertGreater(stroke(ch, 6)[1], stroke(ch, 4)[1] + 10)
        with self.subTest(ch='長'):
            self.assertGreater(stroke('長', 8)[0], stroke('長', 6)[0] + 15)

    def test_noto(self):
        self.check_positions(load_catalog(HERE / 'combined.json')['glyphs'])
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            self.check_positions(generate(font, SAMPLE, 400)['glyphs'])

    def test_installed(self):
        for path, name in installed_test_fonts():
            with self.subTest(font=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                self.check_positions(generate(font, SAMPLE, None)['glyphs'])
