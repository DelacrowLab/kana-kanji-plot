"""Geometry fixtures plus integration checks with locally installed Japanese fonts."""
import os
from pathlib import Path
import unicodedata
import unittest

import numpy as np
from fontTools.ttLib import TTCollection, TTFont

from font_components import diagonal_on_bar, folded_arm, roof_end
from containment import InkBoundary
from plot_font import generate
from precompute import HERE
from winding_mask import winding_mask


class ComponentGeometryTests(unittest.TestCase):
    def test_reversal_belongs_to_curved_arm_at_different_widths(self):
        stem = np.array([[62, 50], [62, 155]])
        for thickness in (4, 8, 12):
            with self.subTest(thickness=thickness):
                mask = np.zeros((240, 240), dtype=bool)
                mask[50:156, 62-thickness//2:62+thickness//2] = True
                for y in range(50, 149):
                    x = 87+abs(y-95)//2
                    mask[y, x-thickness//2:x+thickness//2] = True
                bend = folded_arm(mask, np.array([83, 94]), stem)
                np.testing.assert_allclose(bend, [87, 95.5], atol=1)
                mask[95, 80:110] = False
                self.assertIsNone(folded_arm(mask, np.array([83, 94]), stem))

    def test_diagonal_must_join_the_bar_in_ink(self):
        head = np.array([[52,40],[60,40],[78,70],[70,70],[52,40]], dtype=float)
        stroke = [58,44,90,95]
        for top in (68, 75):
            bar = np.array([[40,top],[130,top],[130,top+8],[40,top+8],[40,top]], dtype=float)
            pieces = [head, bar]
            mask = winding_mask(pieces, 240, 1)
            ink = InkBoundary(pieces, find_faces=False)
            target = diagonal_on_bar(mask, stroke, [43,top+4,127,top+4], 2.5, 1, ink)
            if top == 68:
                np.testing.assert_allclose(target, [75.2,72], atol=1)
            else:
                self.assertIsNone(target)

    def test_roof_requires_exposed_lower_end(self):
        left = [64,60,64,84]
        right = [64,60,140,60]
        def rail(bottom):
            return np.array([[60,56],[144,56],[144,bottom],[136,bottom],
                             [136,64],[68,64],[68,88],[60,88],[60,56]],dtype=float)
        for bottom in (88, 144):
            wall = rail(bottom)
            result = roof_end(winding_mask([wall],240,1), left, right, 3,
                              InkBoundary([wall],find_faces=False))
            if bottom == 88:
                np.testing.assert_allclose(result,[140,84.4])
            else:
                self.assertIsNone(result)


def installed_test_fonts():
    # Exercise the named face even when a collection also contains UI variants.
    windows = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts/YuGothR.ttc'
    office = Path('/Applications/Microsoft Word.app/Contents/Resources/DFonts/YuGothR.ttc')
    for path in (windows, office):
        if path.is_file():
            yield path, 'YuGothic-Regular'
            break
    for path in Path('/System/Library/Fonts').glob('*W3.ttc'):
        if '角ゴシック' in unicodedata.normalize('NFC', path.name):
            yield path, 'HiraKakuProN-W3'
            break


class InstalledFontTests(unittest.TestCase):
    def test_wide_slanted_cap_in_variable_font(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            strokes = generate(font, '養', 700)['glyphs']['養']['strokes']
        # A cap can start off-center in a bold stroke. Its first dot must
        # still reach the top bar rather than collapsing onto its starting cap.
        first, second, bar = strokes[:3]
        self.assertGreater(first[2]-first[0], 6)
        self.assertGreater(second[0]-second[2], 6)
        for y in (first[3], second[3]):
            self.assertAlmostEqual(y, np.mean(bar[1::2]), delta=1)

    def test_shared_fold_roof_and_short_diagonals(self):
        fonts = list(installed_test_fonts())
        if not fonts:
            self.skipTest('Yu Gothic Regular and Hiragino Kaku Gothic ProN W3 are unavailable')
        for path, name in fonts:
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(face for face in collection.fonts if face['name'].getDebugName(6) == name)
                glyphs = generate(font, '郎阻字養', None)['glyphs']
                for c, first in [('郎', 6), ('阻', 0)]:
                    a, b, stem = glyphs[c]['strokes'][first:first+3]
                    self.assertEqual(a[2:], b[:2])
                    self.assertGreater(a[2], max(stem[0],stem[2])+8)
                    self.assertLess(a[3]+12, b[3])
                left, right = glyphs['字']['strokes'][1:3]
                self.assertGreater(right[3]-right[1], .55*(left[3]-left[1]))
                a, b, bar = glyphs['養']['strokes'][:3]
                self.assertGreater(a[2]-a[0], 4)
                self.assertGreater(b[0]-b[2], 4)
                self.assertGreater(b[2]-a[2], 12)
                for y in (a[3], b[3]):
                    self.assertAlmostEqual(y, np.mean(bar[1::2]), delta=1)
