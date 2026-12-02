import copy
import unittest
from zipfile import ZipFile

from fontTools.ttLib import TTFont

from catalog_data import HERE, load_catalog
from joyo import SOURCES, read_character
from kanji import compute_character
from precompute import Builder, read_json
from plot_groups import read_groups
from roof_alignment import align_roofs


class RoofAlignmentTests(unittest.TestCase):
    def test_cap_contact_and_hanging_ends(self):
        g = copy.deepcopy(load_catalog(HERE/'combined.json')['glyphs']['突'])
        with ZipFile(SOURCES/'kanjivg.zip') as archive:
            commit = read_json(HERE/'grade1-source.json')['commit']
            ds, _ = read_character(archive, commit, '突')
            groups = read_groups(archive, commit, '突', ds)
        tips = [(0, 1), (1, 0), (2, 0), (3, 0), (4, 0)]
        for (i, side), old in zip(tips, (67.52, 65.5, 65.5, 69.97, 70.10)):
            g['strokes'][i][2*side+1] = old
        trace = [['', ''] for row in ds]
        measures = align_roofs(g, ds, groups, trace)
        self.assertEqual(len(measures), 1)
        self.assertEqual([g['strokes'][i][2*side+1] for i, side in tips], [66.11]*5)
        self.assertEqual([g['strokes'][i][3] for i in (1, 2)], [86.35, 84.21])
        once = copy.deepcopy(g)
        align_roofs(g, ds, groups, trace)
        self.assertEqual(g, once)

    def test_detached_top_and_thin_bar(self):
        glyphs = load_catalog(HERE/'combined.json')['glyphs']
        self.assertLess(glyphs['主']['strokes'][0][3]+7, glyphs['主']['strokes'][1][1])
        g = glyphs['優']
        self.assertEqual({r for pair in g['radii'] for r in pair}, {3.92})
        self.assertEqual([g['strokes'][i][k] for i, k in [(4,3),(5,3),(8,1),(9,1),(12,1)]], [114.41]*5)

    def test_first_plot_without_reviewed_anchors(self):
        catalog = load_catalog(HERE/'combined.json')['glyphs']
        commit = read_json(HERE/'grade1-source.json')['commit']
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font, ZipFile(SOURCES/'kanjivg.zip') as archive:
            for c, tips in [('窶', [(0,3),(1,1),(2,1),(3,1),(4,1)]), ('冪', [(0,1),(1,1)])]:
                with self.subTest(c=c):
                    self.assertNotIn(c, read_json(SOURCES/'jis2-reviewed.json'))
                    ds, boxes = read_character(archive, commit, c)
                    outline = Builder(font, c, {c:ds}).outlines[c]
                    _, g, audit = compute_character(c, outline, ds, boxes)
                    self.assertEqual(len({g['strokes'][i][k] for i,k in tips}), 1)
                    self.assertEqual([g['strokes'][i][k] for i,k in tips],
                                     [catalog[c]['strokes'][i][k] for i,k in tips])
                    self.assertTrue(any('roof-center' in row for row in audit))
