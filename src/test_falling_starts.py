import copy
import unittest

import numpy as np

from catalog_data import load_catalog
from kanji import FALLING_STARTS, HERE, fit_falling_start


class FallingStartTests(unittest.TestCase):
    def test_reviewed_starts_are_reproducible(self):
        glyphs = load_catalog(HERE / 'combined.json')['glyphs']
        for c, records in FALLING_STARTS.items():
            with self.subTest(character=c):
                expected = glyphs[c]
                glyph = copy.deepcopy(expected)
                for number, *_ in records:
                    glyph['strokes'][number-1][:2] = [0, 0]
                trace = [['', ''] for _ in glyph['strokes']]
                fit_falling_start(c, glyph, trace)
                self.assertEqual(glyph, expected)
                for number, *_ in records:
                    self.assertEqual(trace[number-1][0], 'reviewed-falling-start')

    def test_branch_is_distinct_from_upper_tip(self):
        glyphs = load_catalog(HERE / 'combined.json')['glyphs']
        for c, number, low, high in [('人', 2, 76, 85), ('焚', 12, 139, 146)]:
            glyph = glyphs[c]
            start = np.array(glyph['strokes'][number-1][:2])
            previous = np.array(glyph['strokes'][number-2][:2])
            self.assertTrue(low < start[1] < high, c)
            self.assertGreater(np.linalg.norm(start-previous), sum(glyph['radii'][number-1]), c)
        for c in '八入':
            self.assertLess(glyphs[c]['strokes'][1][0], 90)

    def test_right_falls_begin_at_the_native_join(self):
        glyphs = load_catalog(HERE / 'combined.json')['glyphs']
        for c, n, bar in [('家', 10, 4), ('縁', 15, 9)]:
            g = glyphs[c]['strokes']
            self.assertLess(abs(g[n-1][1] - g[bar-1][1]), 3, c)
            self.assertTrue(g[bar-1][0] < g[n-1][0] < g[bar-1][2], c)
        x, y = glyphs['火']['strokes'][3][:2]
        self.assertTrue(117 <= x <= 121 and 114 <= y <= 120)
        for c, n, low, high in [('録',16,110,124), ('緑',14,108,122)]:
            self.assertTrue(low <= glyphs[c]['strokes'][n-1][1] <= high)
