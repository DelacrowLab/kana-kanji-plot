"""Regression cases from the review of the 240-unit kana plots."""
import json
from pathlib import Path
import unittest

from kana_alignment import align_reviewed_kana


# Stroke number, coordinate offset (0=start, 2=end), initial fit, approved center.
REVIEW = {
    'の': (1, 0, [120.25, 74.25], [123.99, 63.54]),
    'る': (1, 2, [140.00, 166.00], [142.09, 174.28]),
    'め': (1, 2, [116.15, 152.23], [118.27, 157.58]),
    'タ': (3, 2, [158.55, 149.84], [165.74, 155.65]),
    'ダ': (3, 2, [148.78, 154.46], [155.97, 160.27]),
    'ホ': (3, 2, [63.93, 151.14], [57.39, 157.66]),
    'ボ': (3, 2, [60.67, 155.13], [54.13, 161.64]),
    'ポ': (3, 2, [62.66, 157.62], [55.96, 164.37]),
    'ウ': (3, 0, [64.00, 90.00], [64.00, 84.57]),
    'ゥ': (3, 0, [73.00, 95.00], [73.00, 90.02]),
    'ヴ': (3, 0, [56.90, 94.79], [56.90, 89.37]),
    'ワ': (2, 0, [65.00, 69.00], [65.00, 65.86]),
    'ヮ': (2, 0, [73.00, 78.00], [73.00, 75.43]),
    'ヷ': (2, 0, [57.91, 83.90], [57.91, 80.76]),
    'ロ': (2, 0, [67.00, 76.00], [67.00, 69.46]),
    'ユ': (1, 2, [145.94, 160.61], [145.94, 163.84]),
    'ュ': (1, 2, [141.42, 152.81], [141.42, 154.54]),
    'ヰ': (2, 2, [92.76, 143.12], [92.76, 145.53]),
    'ヸ': (2, 2, [88.82, 148.37], [88.82, 150.77]),
    'モ': (3, 0, [109.05, 68.89], [109.05, 66.58]),
    'ト': (2, 0, [89.18, 104.14], [85.21, 104.14]),
    'ド': (2, 0, [84.60, 104.88], [80.62, 104.88]),
    'チ': (3, 0, [122.76, 71.30], [122.76, 68.14]),
    'ヂ': (3, 0, [117.95, 71.30], [117.95, 68.14]),
    'ゐ': (1, 2, [159.69, 178.52], [159.33, 174.94]),
    'ョ': (1, 2, [162.13, 166.17], [160.09, 166.17]),
}


class KanaAlignmentTests(unittest.TestCase):
    def test_generate_approved_centers_from_original_fit(self):
        glyphs = json.loads(Path(__file__).with_name('glyphs.json').read_text('utf8'))['glyphs']
        for character, (number, offset, original, expected) in REVIEW.items():
            with self.subTest(character=character):
                glyph = glyphs[character]
                row = glyph['strokes'][number - 1]
                self.assertEqual(row[offset:offset+2], expected)
                row[offset:offset+2] = original
                audit = [{} for _ in glyph['strokes']]
                align_reviewed_kana(character, glyph, audit)
                self.assertEqual(row[offset:offset+2], expected)
                key = 'start_alignment' if offset == 0 else 'end_alignment'
                self.assertEqual(audit[number-1][key]['before'], original)
                self.assertEqual(audit[number-1][key]['after'], expected)
