"""Check the stroke paths against the rows and junctions in the three outlines."""
import unittest

from fontTools.ttLib import TTCollection, TTFont

from catalog_data import HERE, load_catalog
from plot_font import generate
from test_font_components import installed_test_fonts

SAMPLE = '錠理謇竇頤寳膣鬱缸輙魘邊圖録糠鏖劉'


class ComponentEndpointTests(unittest.TestCase):
    def check_positions(self, glyphs):
        # Each interval covers the intended stroke but excludes the adjacent one.
        for ch, n, axis, low, high in [
            ('錠', 2, 1, 40, 67), ('錠', 5, 3, 158, 190),
            ('理', 2, 3, 138, 175), ('謇', 11, 1, 114, 126),
            ('謇', 12, 1, 127, 141), ('竇', 8, 0, 50, 86),
            ('寳', 9, 0, 115, 143), ('寳', 9, 2, 165, 190),
            ('膣', 11, 2, 168, 192), ('鬱', 21, 3, 125, 140),
            ('鬱', 22, 2, 90, 105), ('缸', 9, 0, 100, 133),
            ('邊', 1, 3, 49, 70),
        ]:
            with self.subTest(character=ch, stroke=n, axis=axis):
                value = glyphs[ch]['strokes'][n - 1][axis]
                self.assertTrue(low < value < high, (value, low, high))
        for ch, n in [('頤', 5), ('輙', 6)]:
            with self.subTest(character=ch, stroke=n):
                x, y, u, v = glyphs[ch]['strokes'][n - 1]
                self.assertGreater(u - x, 10)
                self.assertLess(abs(v - y), 4)
        # The two short diagonals in 金 do not end on its central stem.
        for ch, stem in [('鏖', 16), ('劉', 10)]:
            with self.subTest(character=ch, stem=stem):
                vertical, left, right = glyphs[ch]['strokes'][stem - 1:stem + 2]
                self.assertLess(left[2], vertical[2] - 6)
                self.assertGreater(right[2], vertical[2] + 6)
        # Both ends belong to the small left dot of 氺.
        x, y, u, v = glyphs['糠']['strokes'][13]
        self.assertGreater(u - x, 6)
        self.assertGreater(v - y, 6)
        # The slant on the left side of 彔 cannot start in 金.
        x, y, u, v = glyphs['録']['strokes'][13]
        self.assertGreater(x, 101)
        self.assertGreater(u, 125)
        self.assertLess(v, y)
        x, y, u, v = glyphs['魘']['strokes'][13]
        self.assertGreater(u - x, 4)
        self.assertGreater(v - y, 4)

    def test_noto(self):
        self.check_positions(load_catalog(HERE / 'combined.json')['glyphs'])
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            self.check_positions(generate(font, SAMPLE, 400)['glyphs'])

    def test_noto_first_fit_matches_aligned_catalog(self):
        catalog = load_catalog(HERE / 'combined.json')['glyphs']
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            generated = generate(font, '錠圖', 400)['glyphs']
        for ch in '錠圖':
            with self.subTest(character=ch):
                self.assertEqual(generated[ch]['strokes'], catalog[ch]['strokes'])

    def test_installed(self):
        for path, name in installed_test_fonts():
            with self.subTest(font=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                self.check_positions(generate(font, SAMPLE, None)['glyphs'])
