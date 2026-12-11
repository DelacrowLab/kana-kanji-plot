import unittest
from zipfile import ZipFile

from catalog_data import load_catalog
from component_review import SOURCE, apply_glyph_review
from joyo import SOURCES, read_character, reviewed_strokes, source_records
from stroke_checks import check_character
from marker_counts import inspect_markers
from precompute import HERE, read_json


class JoyoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_catalog(HERE / 'combined.json')
        cls.paths, cls.components, cls.readings = source_records()

    def test_new_strokes_and_original_layers(self):
        base = read_json(HERE / 'combined.json')
        self.assertEqual(len(base['glyphs']), 1207)
        previous = set(base['glyphs']) | set(self.paths)
        self.assertEqual(len(previous), 2317)
        self.assertEqual(set(self.paths), set(self.data['groups']['joyo']))
        repairs = read_json(HERE / 'joyo-glyphs.json')['baseRepairs']
        component_reviews = read_json(SOURCE)
        endpoint_tables = [read_json(SOURCE.with_name(name))
                           for name in ('hook-tips.json', 'branch-reviewed.json', 'exposed-cap-reviewed.json', 'child-joins.json', 'koromo-reviewed.json',
                                        'hoko-reviewed.json', 'component-joins-reviewed.json', 'related-component-joins.json')]
        for c, glyph in base['glyphs'].items():
            for stroke, side, before, after in repairs.get(c, []):
                pair = slice(0, 2) if side == 'start' else slice(2, 4)
                self.assertEqual(glyph['strokes'][stroke-1][pair], before)
                glyph['strokes'][stroke-1][pair] = after
            if c in component_reviews:
                apply_glyph_review(c, glyph, component_reviews[c])
            for table in endpoint_tables:
                if c in table:
                    apply_glyph_review(c, glyph, table[c])
            self.assertEqual(self.data['glyphs'][c], glyph, c)
        traces = read_json(HERE / 'joyo-audit.json')
        metrics = read_json(HERE / 'type-metrics.json')['glyphs']
        self.assertEqual(set(metrics), set(self.data['glyphs']))
        for c, paths in self.paths.items():
            glyph = self.data['glyphs'][c]
            self.assertEqual(len(paths), len(glyph['strokes']), c)
            self.assertEqual(len(paths), len(traces[c]), c)
            self.assertEqual(len(paths), len(glyph['radii']), c)
            self.assertEqual(len({r for pair in glyph['radii'] for r in pair}), 1, c)
            self.assertTrue(self.readings[c], c)
        self.assertEqual(sum(len(self.data['glyphs'][c]['strokes'])*2 for c in previous), 45780)

    def test_stroke_correspondence_on_unseen_characters(self):
        for c, paths in self.paths.items():
            roofs = [idx for part, idx in self.components[c] if part == '冖']
            strokes = self.data['glyphs'][c]['strokes']
            self.assertEqual(check_character(paths, strokes, roofs), [], c)

    def test_educational_strokes_with_published_repairs(self):
        source = read_json(HERE / 'education-source.json')
        with ZipFile(SOURCES / 'kanjivg.zip') as archive:
            for c, paths in source['characters'].items():
                _, components = read_character(archive, source['commit'], c, {'冖'})
                roofs = [idx for _, idx in components]
                self.assertEqual(check_character(paths, self.data['glyphs'][c]['strokes'], roofs), [], c)

    def test_checks_detect_known_errors(self):
        for c, earlier, later, kind in [('簿',13,14,'horizontal-order'),('鶴',8,6,'horizontal-end'),
                                        ('鬱',15,16,'roof-turn'),('響',4,7,'duplicate-pair'),
                                        ('袖',6,9,'distant-shared-end')]:
            glyph = self.data['glyphs'][c]
            strokes = [stroke.copy() for stroke in glyph['strokes']]
            row = strokes[later-1]
            if kind == 'roof-turn':
                row[3] = row[1]
            elif kind in ('horizontal-end', 'distant-shared-end'):
                row[:2] = strokes[earlier-1][:2]
            else:
                row[:] = strokes[earlier-1]
            roofs = [idx for part, idx in self.components[c] if part == '冖']
            issues = check_character(self.paths[c], strokes, roofs)
            self.assertTrue(any(reason == kind and later in ns for reason, ns in issues), c)

    def test_marker_parity_and_reference_count(self):
        reference = {**read_json(HERE/'stroke-source.json')['characters'],
                     **read_json(HERE/'education-source.json')['characters'], **self.paths}
        for c in reference:
            self.assertEqual(inspect_markers(c, self.data['glyphs'][c])['points'], 2*len(reference[c]), c)
        handakuten = inspect_markers('パ', self.data['glyphs']['パ'])
        self.assertEqual((handakuten['points'], handakuten['positions']), (6, 5))
        for rows, parity in [([[1,2,3,4],[5,6]], '奇数'), ([[1,2],[3,4]], '偶数')]:
            with self.assertRaisesRegex(ValueError, parity):
                inspect_markers('例', {'strokes':rows})

    def test_utsu_cross_and_dots_have_distinct_endpoints(self):
        glyph = self.data['glyphs']['鬱']
        traces = read_json(HERE / 'joyo-audit.json')['鬱']
        for i in range(16, 22):
            x, y, ex, ey = glyph['strokes'][i]
            self.assertGreater(ey, y)
            self.assertEqual(ex < x, i == 16)
            r = glyph['radii'][i][0]
            self.assertGreater((ex-x)**2 + (ey-y)**2, (2*r)**2)
            self.assertEqual(traces[i][:2], ['stroke-cap'] * 2)
        self.assertEqual(len({r for row in glyph['radii'] for r in row}), 1)

    def test_reviewed_strokes(self):
        glyphs = self.data['glyphs']
        for c, first, second in [('輝',12,13),('輩',12,13),('賓',11,12),('簿',13,14),('裸',9,10)]:
            earlier, later = (glyphs[c]['strokes'][n-1] for n in (first, second))
            self.assertLess(max(earlier[1::2])+8, min(later[1::2]), c)
        self.assertGreater(glyphs['鬱']['strokes'][15][3], 120)
        self.assertGreater(glyphs['響']['strokes'][6][3], 95)
        x, y, ex, ey = glyphs['鶴']['strokes'][5]
        self.assertLess(abs(y-ey), 3)
        self.assertGreater(ex-x, 45)
        self.assertTrue(reviewed_strokes().keys() <= self.paths.keys())
