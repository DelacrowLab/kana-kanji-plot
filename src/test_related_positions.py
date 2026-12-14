"""Regression checks for stroke assignments outside 女, in the three bundled views."""
import unittest

from fontTools.ttLib import TTCollection, TTFont

from catalog_data import HERE, load_catalog
from plot_font import generate
from test_font_components import installed_test_fonts

SAMPLE = '宴嬌妖妓拏簍櫻痿媛嬶巍嬢顳罌寐拳擘笑黍疉'


class RelatedPositionTests(unittest.TestCase):
    def positions(self, glyphs):
        for ch, n, axis, limit in [
            ('宴', 3, 3, 78), ('嬶', 15, 1, 155), ('巍', 20, 1, 140),
            ('拏', 6, 0, 140), ('櫻', 11, 1, 110), ('痿', 8, 3, 116),
            ('嬢', 15, 0, 169), ('顳', 15, 1, 130),
            ('笑', 7, 0, 150), ('黍', 6, 1, 100), ('疉', 20, 1, 145),
            ('寐', 5, 1, 75), ('擘', 15, 1, 143),
        ]:
            with self.subTest(character=ch, stroke=n):
                self.assertGreater(glyphs[ch]['strokes'][n - 1][axis], limit)
        for ch, n, axis, limit in [
            ('妖', 6, 1, 84), ('嬌', 6, 1, 79), ('嬌', 6, 2, 110),
            ('妓', 6, 0, 130), ('媛', 10, 1, 106),
            ('罌', 16, 0, 95), ('拳', 7, 2, 106),
        ]:
            with self.subTest(character=ch, stroke=n, coordinate=axis):
                self.assertLess(glyphs[ch]['strokes'][n - 1][axis], limit)
        # The right bamboo dot slopes down to the right in these outlines.
        x, y, u, v = glyphs['簍']['strokes'][5]
        self.assertLess(y, 66)
        self.assertGreater(u, x)
        self.assertGreater(v, y)
        self.assertLess(v, 80)

    def test_noto(self):
        self.positions(load_catalog(HERE / 'combined.json')['glyphs'])
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            self.positions(generate(font, SAMPLE, 400)['glyphs'])

    def test_installed(self):
        for path, name in installed_test_fonts():
            with self.subTest(font=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                self.positions(generate(font, SAMPLE, None)['glyphs'])
