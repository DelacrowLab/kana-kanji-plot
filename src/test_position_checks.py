import copy
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from catalog_data import HERE, load_catalog
from component_review import SOURCE
from position_audit import audit_positions, write_position_report

# Previously reviewed characters whose original coordinates passed the legacy
# checks. These labels are test data only; the detector has no access to them.
LEGACY_PASSES = '兩冑勲噬娉寅嵩常懣揮暈檠欄殯渾滿演濱瞞窩筬箏篆篷簑簔簷羂聘肭胄腎膏膺臀藁藍蚋衲裲覇覊覧覽訥誓諤謦譬讐豎賢蹣鑒陝霸靹騁髏鬘魎鶻'


def marked_ends(findings):
    return {(row['stroke'], row['side']) for row in findings}


class PositionCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog(HERE / 'combined.json')['glyphs']

    def test_previously_missed_ends(self):
        records = json.loads(SOURCE.read_text('utf8'))
        originals = {}
        expected = {}
        for c in LEGACY_PASSES:
            glyph = copy.deepcopy(self.catalog[c])
            expected[c] = set()
            for stroke, side, before, after in records[c]['points']:
                coord = slice(side * 2, side * 2 + 2)
                self.assertEqual(glyph['strokes'][stroke - 1][coord], after)
                glyph['strokes'][stroke - 1][coord] = before
                expected[c].add((stroke, ('start', 'end')[side]))
            originals[c] = glyph
        self.assertEqual(len(originals), 62)
        self.assertEqual(sum(map(len, expected.values())), 130)
        report = audit_positions(originals)
        self.assertEqual({c: marked_ends(v) for c, v in report['findings'].items()}, expected)
        corrected = {c: self.catalog[c] for c in originals}
        self.assertEqual(audit_positions(corrected)['findings'], {})

    def test_exchanging_starts_keeps_the_same_dots(self):
        # These 16 examples were outside the earlier component corrections.
        pairs = {
            '明': (3, 4),
            '時': (3, 4),
            '晴': (3, 4),
            '唱': (6, 7),
            '晶': (3, 4),
            '眼': (4, 5),
            '相': (8, 9),
            '眠': (4, 5),
            '昭': (3, 4),
            '映': (3, 4),
            '杳': (7, 8),
            '柏': (8, 9),
            '晩': (3, 4),
            '桓': (8, 9),
            '曹': (10, 11),
            '暁': (3, 4),
        }
        self.assertTrue(pairs.keys().isdisjoint(json.loads(SOURCE.read_text('utf8'))))
        originals = {c: self.catalog[c] for c in pairs}
        self.assertEqual(audit_positions(originals)['findings'], {})
        swapped = copy.deepcopy(originals)

        def dot_counts(glyph):
            return Counter(
                tuple(stroke[index : index + 2]) for stroke in glyph['strokes'] for index in (0, 2)
            )

        for c, (first, second) in pairs.items():
            a, b = (swapped[c]['strokes'][n - 1] for n in (first, second))
            a[:2], b[:2] = b[:2], a[:2]
            self.assertEqual(dot_counts(originals[c]), dot_counts(swapped[c]))
        report = audit_positions(swapped)
        for c, pair in pairs.items():
            self.assertEqual(marked_ends(report['findings'][c]), {(n, 'start') for n in pair})

    def test_touching_neighbors_do_not_extend_strokes(self):
        clean = {c: self.catalog[c] for c in '箭箕燮蠻詢鸞'}
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'warnings.json'
            write_position_report(clean, path, jobs=2)
            self.assertEqual(
                json.loads(path.read_text('utf8')),
                {
                    'charactersChecked': 6,
                    'charactersMeasured': 6,
                    'charactersFlagged': 0,
                    'findings': {},
                },
            )
