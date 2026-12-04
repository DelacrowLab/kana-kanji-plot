import copy
import unittest

from fontTools.ttLib import TTFont

from catalog_data import HERE, load_catalog
from plot_font import generate
from plot_groups import load_groups
from precompute import read_json
from stroke_axis import center_stroke_axes


class FallingDepthTests(unittest.TestCase):
    def test_initial_generation_matches_tip_depths_and_held_positions(self):
        expected = {'公': {2: [186.87, 109.4], 4: [181.62, 187.21]},
                    '松': {6: [190.53, 107.66]}, '聡': {8: [189.31, 83.56]},
                    '冷': {1: [75.08, 79.53], 4: [190.16, 100.11]},
                    '鬱': {14: [191.33, 87.95]}, '絵': {8: [186.6, 89.48]}}
        catalog = load_catalog(HERE/'combined.json')['glyphs']
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            generated = generate(font, ''.join(expected), 400)['glyphs']
        for c, strokes in expected.items():
            for n, end in strokes.items():
                with self.subTest(character=c, stroke=n):
                    self.assertEqual(generated[c]['strokes'][n-1][2:], end)
                    self.assertEqual(catalog[c]['strokes'][n-1][2:], end)

    def test_recessed_falling_endpoint_respects_locks_and_shared_points(self):
        catalog = load_catalog(HERE/'combined.json')['glyphs']
        commands = read_json(HERE/'education-source.json')['characters']
        groups = load_groups('公', commands)['公']
        before = [181.47, 103.59]
        for case in ('apply', 'locked', 'shared'):
            with self.subTest(case=case):
                glyph = copy.deepcopy(catalog['公'])
                glyph['strokes'][1][2:] = before
                if case == 'shared':
                    glyph['strokes'][0][2:] = before
                center_stroke_axes(glyph, commands['公'], locked=[3] if case == 'locked' else [], groups=groups)
                expected = [186.87, 109.4] if case == 'apply' else before
                self.assertEqual(glyph['strokes'][1][2:], expected)
                if case == 'apply':
                    center_stroke_axes(glyph, commands['公'], groups=groups)
                    self.assertEqual(glyph['strokes'][1][2:], expected)
