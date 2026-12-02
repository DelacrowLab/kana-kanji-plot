import unittest
from zipfile import ZipFile

from catalog_data import load_catalog
from jis import SOURCES, source_records, validate_glyph
from jis_catalog import level_one, level_two
from joyo import read_character
from marker_counts import inspect_markers
from precompute import HERE, read_json
from stroke_checks import check_deer


class JisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog(HERE / 'combined.json')
        cls.paths, cls.parts = source_records()

    def test_catalog_and_order(self):
        repertoire = level_one()
        other_encoding = ''.join(
            (b'\x1b$B' + bytes((row, cell)) + b'\x1b(B').decode('iso2022_jp')
            for row in range(0x30, 0x50)
            for cell in range(0x21, 0x54 if row == 0x4f else 0x7f)
        )
        common = set(self.catalog['collections']['common']['characters'])
        self.assertEqual(self.catalog['collections']['jis1']['characters'], other_encoding)
        self.assertEqual(repertoire, other_encoding)
        self.assertEqual((repertoire[0], repertoire[-1]), ('亜', '腕'))
        self.assertEqual(len(set(repertoire)), 2965)
        self.assertEqual(len(set(repertoire) & common), 2102)
        self.assertEqual(set(repertoire) - common, self.paths.keys())
        all_characters = ''.join(self.catalog['groups'].values())
        self.assertEqual(len(all_characters), 6540)
        self.assertEqual(len(set(all_characters)), 6540)

    def test_level_two_catalog_and_strokes(self):
        ordered = ''.join(
            (b'\x1b$B' + bytes((ku+32, ten+32)) + b'\x1b(B').decode('iso2022_jp')
            for ku in range(48, 85) for ten in range(1, 7 if ku == 84 else 95))
        self.assertEqual(level_two(), ordered)
        self.assertEqual(self.catalog['collections']['jis2']['characters'], ordered)
        self.assertEqual(len(set(ordered)), 3390)
        self.assertEqual(len(set(ordered) & set(self.catalog['collections']['common']['characters'])), 30)
        paths, parts = source_records(2)
        self.assertEqual(self.catalog['groups']['jis2-extra'], ''.join(paths))
        self.assertEqual((len(paths), sum(map(len, paths.values()))), (3360, 45742))
        traces = read_json(HERE / 'jis2-audit.json')
        self.assertEqual(traces.keys(), paths.keys())
        reviews = read_json(SOURCES / 'jis2-reviewed.json')
        components = read_json(SOURCES / 'component-reviewed.json')
        for c, commands in paths.items():
            with self.subTest(character=c):
                glyph = self.catalog['glyphs'][c]
                self.assertEqual(len(traces[c]), len(commands))
                self.assertEqual(len(glyph['radii']), len(commands))
                self.assertEqual(len({r for pair in glyph['radii'] for r in pair}), 1)
                accepted = reviews.get(c, {}).get('accepted', []) + components.get(c, {}).get('accepted', [])
                validate_glyph(c, glyph, commands, parts[c], level=2, accepted=accepted)

    def test_level_two_reviewed_positions(self):
        reviews = read_json(SOURCES / 'jis2-reviewed.json')
        layer = read_json(HERE / 'jis2-glyphs.json')['glyphs']
        for character, review in reviews.items():
            glyph = layer[character]
            for stroke, pair in review.get('centers', {}).items():
                row = glyph['strokes'][int(stroke) - 1]
                for side, center in enumerate(pair):
                    if center is not None:
                        self.assertEqual(row[2*side:2*side+2], center, (character, stroke, side))
            if 'radius' in review:
                self.assertEqual({r for pair in glyph['radii'] for r in pair}, {review['radius']})

    def test_new_strokes(self):
        self.assertEqual(sum(map(len, self.paths.values())), 10423)
        traces = read_json(HERE / 'jis-audit.json')
        self.assertEqual(self.paths.keys(), traces.keys())
        for c, paths in self.paths.items():
            glyph = self.catalog['glyphs'][c]
            self.assertEqual(inspect_markers(c, glyph)['points'], 2 * len(paths), c)
            self.assertEqual(len(traces[c]), len(paths), c)
            self.assertEqual(len(glyph['radii']), len(paths), c)
            self.assertEqual(len({r for pair in glyph['radii'] for r in pair}), 1, c)
            validate_glyph(c, glyph, paths, self.parts[c])

    def test_deer_component(self):
        commit = read_json(HERE / 'grade1-source.json')['commit']
        with ZipFile(SOURCES / 'kanjivg.zip') as archive:
            for c in self.catalog['glyphs']:
                if c not in self.catalog['collections']['jis1']['characters'] and c not in self.catalog['collections']['common']['characters']:
                    continue
                _, parts = read_character(archive, commit, c, {'鹿'})
                strokes = self.catalog['glyphs'][c]['strokes']
                self.assertEqual(check_deer(strokes, parts), [], c)
                if c == '麟':
                    broken = [row.copy() for row in strokes]
                    broken[8][2:] = broken[7][2:]
                    self.assertEqual(check_deer(broken, parts), [9])

    def test_distinct_variants(self):
        common = self.catalog['collections']['common']['characters']
        for jis, counterpart in zip('叱剥填頬', '𠮟剝塡頰'):
            self.assertIn(jis, self.paths)
            self.assertNotIn(jis, common)
            self.assertIn(counterpart, common)
            self.assertNotIn(counterpart, level_one())
            self.assertNotEqual(self.catalog['glyphs'][jis]['outline'],
                                self.catalog['glyphs'][counterpart]['outline'])
