import unittest

import numpy as np
from fontTools.ttLib import TTFont

from catalog_data import load_catalog
from component_junctions import hook_contact
from containment import InkBoundary
from plot_font import generate
from precompute import HERE


class ComponentJunctionTests(unittest.TestCase):
    def test_first_generation_and_packaged_examples(self):
        text = '壱ヒビピ箇神'
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            glyphs = generate(font, text, 400)['glyphs']
        published = load_catalog(HERE / 'combined.json')['glyphs']
        for c in '壱ヒビピ':
            bar, hook = glyphs[c]['strokes'][5:7] if c == '壱' else glyphs[c]['strokes'][:2]
            contact = bar[2:] if c == '壱' else bar[:2]
            self.assertEqual(contact[0], hook[0], c)
            self.assertEqual(contact, published[c]['strokes'][5][2:] if c == '壱' else published[c]['strokes'][0][:2])
        left, right = glyphs['箇']['strokes'][6:8]
        bar = glyphs['箇']['strokes'][13]
        self.assertEqual(bar[::2], [left[2], right[2]])
        self.assertEqual(bar[1], bar[3])
        self.assertEqual(bar, published['箇']['strokes'][13])

        dot, fall, stem, short = glyphs['神']['strokes'][:4]
        self.assertEqual(dot[3], fall[1])
        self.assertEqual(stem[0], stem[2])
        self.assertTrue(115 < stem[1] < 118)
        np.testing.assert_allclose(fall[2:], [50.84, 143.84], atol=.03)
        self.assertGreater(np.linalg.norm(np.array(short[:2])-stem[:2]), 8)
        self.assertEqual(glyphs['神']['strokes'][:4], published['神']['strokes'][:4])

    def test_hook_requires_an_ink_connection(self):
        def rectangle(x0, y0, x1, y1):
            return np.array([(x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0)], dtype=float)
        stem = rectangle(45, 20, 55, 90)
        rows = np.array([[[95,50],[58,50]], [[50,24],[96,85]]], dtype=float)
        solid = InkBoundary([stem, rectangle(52,46,100,54)], find_faces=False)
        np.testing.assert_array_equal(hook_contact(solid, rows, [0,1])[0,1], [50,50])
        separate = InkBoundary([stem, rectangle(55.1,46,100,54)], find_faces=False)
        self.assertFalse(hook_contact(separate, rows, [0,1]))
