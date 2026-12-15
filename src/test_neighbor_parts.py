"""Check the stroke paths against the rows and junctions in the three outlines."""
import unittest

from fontTools.ttLib import TTCollection, TTFont

from catalog_data import HERE, load_catalog
from plot_font import generate
from test_font_components import installed_test_fonts

SAMPLE = '営囀鷲鳧鶴鷽禅誓提痺顰観歓勧権潅驫騫驀射謝轟輿薩'


class NeighborPartTests(unittest.TestCase):
    def check_positions(self, glyphs):
        def stroke(ch, number):
            return glyphs[ch]['strokes'][number - 1]

        # The short slant enters the upper edge of 鳥, away from the left wall.
        for ch, n in [('鷲', 13), ('鳧', 1), ('鶴', 11), ('鷽', 14)]:
            with self.subTest(ch=ch):
                x, y, u, v = stroke(ch, n)
                left, top = stroke(ch, n + 1)[:2]
                self.assertLess(y, v - 2)
                self.assertLess(abs(v - top), 4)
                self.assertGreater(u, left + 10)
                self.assertLess(abs(u - x), 15)
        # The lower edge of the enclosure is a separate row from the middle.
        for ch, n in [('囀', 14), ('痺', 9), ('顰', 20)]:
            with self.subTest(ch=ch):
                mid, bottom = stroke(ch, n), stroke(ch, n + 1)
                self.assertLess(mid[1] + 8, bottom[1])
                self.assertLess(mid[3] + 8, bottom[3])
                self.assertLess(abs(mid[2] - bottom[2]), 6)
        with self.subTest(ch='営'):
            left, turn, box = (stroke('営', n) for n in (4, 5, 6))
            self.assertLess(left[0] + 12, box[0])
            self.assertLess(turn[1] + 10, box[1])
            self.assertGreater(turn[3], turn[1] + 12)
        with self.subTest(ch='禅'):
            self.assertGreater(stroke('禅', 3)[1], stroke('禅', 1)[3] + 20)
        with self.subTest(ch='誓'):
            x, y, u, v = stroke('誓', 8)
            self.assertGreater(u - x, 55)
            self.assertTrue(105 < y < 121 and abs(v - y) < 3)
        with self.subTest(ch='提'):
            self.assertLess(stroke('提', 8)[0] + 24, stroke('提', 9)[0])
        for ch, n in [('観', 1), ('歓', 1), ('勧', 1), ('権', 5), ('潅', 4)]:
            with self.subTest(ch=ch):
                short, bar, lower, long = (stroke(ch, i) for i in range(n, n + 4))
                self.assertLess(abs(bar[1] - bar[3]), 4)
                self.assertLess(abs(long[1] - bar[3]), 4)
                self.assertLess(short[3], lower[3] - 5)
                self.assertLess(abs(lower[1] - lower[3]), 4)
        # The first vertical is the left edge of 馬, not the middle stem.
        for ch, n in [('驫', 1), ('騫', 11), ('驀', 11)]:
            with self.subTest(ch=ch):
                left, top, middle, bar = (stroke(ch, j) for j in range(n, n + 4))
                self.assertLess(abs(left[0] - left[2]), 4)
                self.assertLess(abs(top[0] - left[0]), 4)
                self.assertLess(abs(bar[0] - left[0]), 4)
                self.assertLess(left[0] + 20, middle[0])
                self.assertGreater(top[2], middle[0] + 20)
        for ch, n in [('轟', 2), ('輿', 6), ('射', 2), ('謝', 9)]:
            with self.subTest(ch=ch):
                wall, _, mid = (stroke(ch, j) for j in range(n, n + 3))
                self.assertLess(abs(wall[0] - wall[2]), 4)
                self.assertLess(wall[1] + 7, mid[1])
                self.assertGreater(wall[3], mid[1] + 7)
        with self.subTest(ch='薩'):
            x, y, u, v = stroke('薩', 7)
            self.assertTrue(70 < y < 85 and 82 < v < 94 and abs(x - u) < 5)
        with self.subTest(ch='鶴'):
            x, y, u, v = stroke('鶴', 6)
            self.assertLess(abs(y - v), 6)

    def test_noto(self):
        self.check_positions(load_catalog(HERE / 'combined.json')['glyphs'])
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            self.check_positions(generate(font, SAMPLE, 400)['glyphs'])

    def test_installed(self):
        for path, name in installed_test_fonts():
            with self.subTest(font=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                self.check_positions(generate(font, SAMPLE, None)['glyphs'])
