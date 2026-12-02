import copy
import unittest
from zipfile import ZipFile

from catalog_data import HERE, load_catalog
from joyo import SOURCES, read_character
from precompute import read_json
from terminal_contacts import align_terminals


class TerminalContactTests(unittest.TestCase):
    def test_plot_stage_reproduces_contacts_and_protects_aligned_rows(self):
        catalog = load_catalog(HERE / 'combined.json')
        with ZipFile(SOURCES / 'kanjivg.zip') as archive:
            commit = read_json(HERE / 'grade1-source.json')['commit']
            for character in '王症正買木井列研':
                commands, _ = read_character(archive, commit, character, set())
                expected = catalog['glyphs'][character]
                trace = [['', ''] for _ in commands]
                glyph = copy.deepcopy(expected)
                if character in '王症正':
                    # Start with pre-trial positions of the reviewed T-junctions.
                    indices = {'王': (2, 3), '症': (1, 14), '正': (4,)}[character]
                    for k in indices:
                        old = glyph['originalPoints'].pop(str(k))
                        side = 2 * (k % 2)
                        glyph['strokes'][k//2][side:side+2] = old
                if character == '症':
                    protected = copy.deepcopy(glyph)
                    protected_trace = copy.deepcopy(trace)
                    protected_trace[0][1] = 'reviewed'
                    align_terminals(protected, commands, protected_trace)
                    self.assertEqual(protected['strokes'][0][2:], [128.79, 69.77])
                align_terminals(glyph, commands, trace)
                self.assertEqual(glyph, expected, character)
                align_terminals(glyph, commands, trace)
                self.assertEqual(glyph, expected, character)
        self.assertEqual(catalog['glyphs']['王']['strokes'][1], [119.69, 59.09, 119.69, 180.96])
        self.assertEqual(catalog['glyphs']['症']['strokes'][0][2:], [128.79, 68.31])
        for c, start in [('研', [73.58, 54.37]), ('列', [88.47, 57.05])]:
            self.assertEqual(catalog['glyphs'][c]['strokes'][1][:2], start)
        self.assertEqual(catalog['glyphs']['木']['strokes'][2][:2], [116.11, 92.64])
        self.assertEqual(catalog['glyphs']['木']['strokes'][3][:2], [123.84, 92.91])
        for n, side, point in [(3, 2, [99.5,79.5]), (4, 2, [138,79.5]),
                               (8, 0, [71,118.5]), (9, 0, [71,139])]:
            self.assertEqual(catalog['glyphs']['買']['strokes'][n-1][side:side+2], point)
