"""Exercise the custom-font path using redistributable variable-font instances."""
import unittest
from xml.etree import ElementTree as ET

import numpy as np
from fontTools.svgLib.path import parse_path
from fontTools.ttLib import TTFont

from containment import InkBoundary
from geometry import SamplingPen
from plot_font import center_stem_entrance, font_weight, generate, to_svg
from winding_mask import winding_mask
from precompute import HERE


class CustomFontTests(unittest.TestCase):
    def test_person_branch_and_heart_strokes_at_two_weights(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            for weight in (100, 400):
                with self.subTest(weight=weight):
                    data = generate(font, '人心人', font_weight(font, weight))
                    person = np.array(data['glyphs']['人']['strokes'])
                    # The right fall starts at the visible branch in both instances.
                    self.assertTrue(114 < person[1, 0] < 126 and 69 < person[1, 1] < 87)
                    self.assertLess(person[0, 2], person[1, 0])
                    self.assertLess(person[1, 0], person[1, 2])
                    heart = data['glyphs']['心']
                    pen = SamplingPen()
                    parse_path(heart['outline'], pen)
                    parts = [InkBoundary([np.array(path)], find_faces=False) for path in pen.paths]
                    owners = []
                    for row in heart['strokes']:
                        pair = np.reshape(row, (2, 2))
                        match = [i for i, ink in enumerate(parts) if (ink.room(pair) > 0).all()]
                        self.assertEqual(len(match), 1)
                        owners.extend(match)
                    self.assertEqual(len(set(owners)), 4)
                    left, hook, upper, right = heart['strokes']
                    self.assertLess(left[0], hook[0])
                    self.assertLess(upper[1], hook[1])
                    self.assertGreater(right[0], hook[0])
                    self.assertGreater(right[3], right[1])
                    self.assertGreater(parts[owners[1]].hi[:, 1].max() - hook[3], 12)
                    data['font'] = {'weight': weight}
                    svg = ET.fromstring(to_svg(data))
                    self.assertEqual(len(svg.findall('.//{*}circle')), 16)

    def test_flared_entrance_follows_the_narrow_stem(self):
        outline = np.array([(90,50),(110,50),(110,54),(102,58),(102,110),
                            (90,110),(90,50)], dtype=float)
        ink = InkBoundary([outline], find_faces=False)
        mask = winding_mask([outline], 240, 1)
        glyph = {'strokes': [[106,53,96,105]], 'radii': [[2,2]]}
        center_stem_entrance(glyph, 0, mask, ink)
        self.assertEqual(glyph['strokes'][0], [96,53,96,105])

    def test_missing_input_and_weight_range(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            with self.assertRaisesRegex(ValueError, '筆順原本'):
                generate(font, ' ', 400)
            with self.assertRaisesRegex(ValueError, '字形'):
                generate(font, '\U0010ffff', 400)
            with self.assertRaisesRegex(ValueError, '範囲'):
                font_weight(font, -1)
