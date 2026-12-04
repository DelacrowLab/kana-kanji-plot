import unittest

from fontTools.ttLib import TTFont

from catalog_data import HERE, load_catalog
from plot_font import generate


class DotCapTests(unittest.TestCase):
    def test_generated_and_published_dots_reach_their_own_faces(self):
        cases = [('駆', 8, 0, [66.58, 147.97]), ('駆', 10, 0, [91.64, 142.68]), ('父', 1, 1, [52.68, 96.01]),
                 ('年', 1, 1, [53.88, 101.96]), ('鷦', 9, 0, [60.32, 159.32])]
        catalog = load_catalog(HERE/'combined.json')['glyphs']
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            generated = generate(font, '駆父年鷦', 400)['glyphs']
        for c, n, side, target in cases:
            with self.subTest(character=c, stroke=n):
                for glyph in (catalog[c], generated[c]):
                    self.assertEqual(glyph['strokes'][n-1][2*side:2*side+2], target)
        # The shared corner at the top of 馬 must remain a single point.
        for glyph in (catalog['駆'], generated['駆']):
            self.assertEqual({r for pair in glyph['radii'] for r in pair}, {3.06})
            self.assertEqual(glyph['strokes'][0][:2], glyph['strokes'][1][:2])

    def test_curved_terminal_and_tapered_start_use_local_width(self):
        cases = [('戸', 4, 1, [53.27, 184.05], 4), ('擽', 11, 0, [117.39, 106.74], 3.42)]
        catalog = load_catalog(HERE/'combined.json')['glyphs']
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            generated = generate(font, '戸擽', 400)['glyphs']
        for c, n, side, target, radius in cases:
            for glyph in (catalog[c], generated[c]):
                with self.subTest(character=c):
                    self.assertEqual(glyph['strokes'][n-1][2*side:2*side+2], target)
                    self.assertEqual({r for pair in glyph['radii'] for r in pair}, {radius})
