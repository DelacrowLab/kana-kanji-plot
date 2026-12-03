import copy
import unittest
from zipfile import ZipFile

import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.svgLib.path import parse_path
from fontTools.ttLib import TTFont

from catalog_data import HERE, load_catalog
from falling_geometry import FALL_COMPONENTS, fit_automatic_falls, fit_wood_left_tip
from joyo import COMPONENTS, SOURCES, read_character
from kanji import compute_character
from precompute import Builder, read_json


class AutomaticFallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.glyphs = load_catalog(HERE / 'combined.json')['glyphs']
        commit = read_json(HERE / 'grade1-source.json')['commit']
        with ZipFile(SOURCES / 'kanjivg.zip') as archive:
            cls.reference = {c: read_character(archive, commit, c, FALL_COMPONENTS)
                             for c in '火人家縁緑炎入八反優便'}

    def test_three_topologies_without_any_character_hint(self):
        # Translate the printed outline and initial points. The expected join
        # must translate with the outline even though KanjiVG is unchanged.
        cases = [('火',4,[113,121],'fork'), ('人',2,[105.04,120.39],'branch'),
                 ('家',10,[141.8,123.69],'cap'), ('縁',15,[161.62,127.79],'cap'),
                 ('緑',14,[159.19,141.63],'cap'), ('反',4,[85.01,98.68],'cap'),
                 ('便',9,[100.5,136],'cap'), ('優',17,[104.5,162.75],'cap')]
        offset = np.array([4., 3.])
        for c, n, old, mode in cases:
            with self.subTest(character=c):
                expected = self.glyphs[c]
                glyph = copy.deepcopy(expected)
                pen = SVGPathPen(None)
                parse_path(glyph['outline'], TransformPen(pen, (1,0,0,1,*offset)))
                glyph['outline'] = pen.getCommands()
                glyph['strokes'] = (np.array(glyph['strokes']) + np.tile(offset, 2)).tolist()
                glyph['strokes'][n-1][:2] = (old + offset).tolist()
                trace = [['estimated', 'estimated'] for _ in glyph['strokes']]
                paths, groups = self.reference[c]
                fit_automatic_falls(glyph, paths, groups, trace)
                self.assertEqual(trace[n-1][0], 'automatic-falling-' + mode)
                target = expected['strokes'][n-1][:2] + offset
                np.testing.assert_allclose(glyph['strokes'][n-1][:2], target, atol=.8)
                once = copy.deepcopy(glyph)
                fit_automatic_falls(glyph, paths, groups, trace)
                self.assertEqual(glyph, once)

    def test_component_instances_and_protected_entrances(self):
        glyph = copy.deepcopy(self.glyphs['炎'])
        for n in (4, 8):
            # Simulate selection of the previous left fall instead of its branch.
            glyph['strokes'][n-1][:2] = glyph['strokes'][n-2][:2]
        trace = [['estimated', 'estimated'] for _ in glyph['strokes']]
        paths, groups = self.reference['炎']
        fit_automatic_falls(glyph, paths, groups, trace)
        for n in (4, 8):
            self.assertEqual(trace[n-1][0], 'automatic-falling-branch')
            np.testing.assert_allclose(glyph['strokes'][n-1][:2],
                                       self.glyphs['炎']['strokes'][n-1][:2], atol=.8)
        for c in '入八家':
            glyph = copy.deepcopy(self.glyphs[c])
            trace = [['estimated', 'estimated'] for _ in glyph['strokes']]
            if c == '家':
                glyph['strokes'][-1][:2] = [141.8, 123.69]
                trace[-1][0] = 'reviewed'
            before = copy.deepcopy(glyph)
            paths, groups = self.reference[c]
            fit_automatic_falls(glyph, paths, groups, trace)
            self.assertEqual(glyph, before, c)

    def test_left_sweep_of_oya_from_font(self):
        source = read_json(HERE/'education-source.json')
        paths = source['characters']['親']
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            outline = Builder(font, '親', {'親': paths}).outlines['親']
            _, glyph, trace = compute_character('親', outline, paths, source['components']['親'])
        self.assertEqual(trace[7][1], 'wood-left-cap')
        self.assertEqual(glyph['strokes'][7], [80.77, 133.84, 49.35, 176.77])
        self.assertEqual(glyph['strokes'], self.glyphs['親']['strokes'])

        # Even with a fresh tip label, the corrected end is already at the cap.
        members = [5, 6, 7, 8]
        trace[7][1] = 'tip'
        before = copy.deepcopy(glyph)
        fit_wood_left_tip(glyph, members, trace)
        self.assertEqual(glyph, before)
        glyph['strokes'][7][2:] = [59.17, 167.15]
        trace[7][1] = 'reviewed'
        before = copy.deepcopy(glyph)
        fit_wood_left_tip(glyph, members, trace)
        self.assertEqual(glyph, before)

    def test_initial_generation_on_unreviewed_reference_shapes(self):
        # Exercise the normal font-to-glyph entry, including group discovery.
        cases = [('椽',13,'cap',[153.28,104.4]), ('歃',13,'fork',[156.5,129.75]),
                 ('燹',18,'branch',[122.42,139.58])]
        commit = read_json(HERE / 'grade1-source.json')['commit']
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font, ZipFile(SOURCES / 'kanjivg.zip') as archive:
            for c, number, mode, expected in cases:
                with self.subTest(character=c):
                    paths, boxes = read_character(archive, commit, c, COMPONENTS)
                    outline = Builder(font, c, {c:paths}).outlines[c]
                    _, glyph, trace = compute_character(c, outline, paths, boxes)
                    self.assertEqual(trace[number-1][0], 'automatic-falling-' + mode)
                    np.testing.assert_allclose(glyph['strokes'][number-1][:2], expected, atol=.8)
