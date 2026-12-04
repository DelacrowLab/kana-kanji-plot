import copy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
import unittest
from unittest.mock import patch

import numpy as np

from containment import InkBoundary
from audit_plots import inspect, left_hook_findings, main, stem_contacts, new_findings, references, worker


class PlotAuditTests(unittest.TestCase):
    def test_deleted_stroke_and_incomplete_endpoint(self):
        glyph = copy.deepcopy(references()[0]['歌'])
        glyph['strokes'].pop()
        self.assertEqual(inspect('歌', 'noto', glyph, 4)[0]['kind'], 'stroke-count')
        glyph['strokes'][0].pop()
        self.assertEqual(worker(('歌','noto',glyph,4))[0]['kind'], 'invalid-input-or-reference')

    def test_moved_calibrated_hook_and_escaped_circle(self):
        glyph = copy.deepcopy(references()[0]['葫'])
        glyph['strokes'][9][2:] = [178.12, 187.99]
        rows = inspect('葫', 'noto', glyph, 4)
        self.assertTrue(any(r['kind']=='calibrated-endpoint' and r['stroke']==10 for r in rows))
        glyph['strokes'][9][2:] = [1, 1]
        self.assertIn('circle-outside', [r['kind'] for r in inspect('葫','noto',glyph,4)])

    def test_hook_without_a_review_record(self):
        wall = np.array([[50,20],[58,20],[58,90],[32,90],[32,82],[50,82],[50,20]])
        warning = list(left_hook_findings([[54,24,54,86]], ['㇚'], np.array([[3,3]]), InkBoundary([wall],find_faces=False)))
        self.assertEqual(warning[0]['kind'], 'left-hook-at-bend')
        self.assertFalse(list(left_hook_findings([[54,24,36,86]], ['㇚'], np.array([[3,3]]), InkBoundary([wall],find_faces=False))))

    def test_collapsed_rows_without_comparing_to_published_points(self):
        glyph = copy.deepcopy(references()[0]['日'])
        for i in (0, 1):
            glyph['strokes'][i][:2] = glyph['strokes'][2][:2]
        with patch('audit_plots.approved', return_value=([], None)):
            self.assertIn('collapsed-box-rows', [r['kind'] for r in inspect('日','input',glyph,4)])

    def test_previous_report_never_hides_errors(self):
        rows = {'noto/歌':[{'kind':'direction','level':'review'}, {'kind':'circle-outside','level':'error'}]}
        self.assertEqual(new_findings(rows,rows), {'noto/歌':[rows['noto/歌'][1]]})

    def test_changed_glyph_invalidates_only_its_own_result(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            folder = Path(folder)
            source, report, cache = [folder/name for name in ('input.json','report.json','cache.json')]
            data = {'glyphs': {c: copy.deepcopy(references()[0][c]) for c in '人歌'}}
            args = ['--input',str(source),'--cache',str(cache),'--report',str(report),'--jobs','1']
            source.write_text(json.dumps(data), encoding='utf8')
            main(args)
            main(args)
            self.assertEqual(json.loads(report.read_text('utf8'))['cached'], 2)
            data['glyphs']['歌']['strokes'][4][2:] = [0, 0]
            source.write_text(json.dumps(data), encoding='utf8')
            self.assertEqual(main(args), 2)
            result = json.loads(report.read_text('utf8'))
            self.assertEqual(result['cached'], 1)
            self.assertIn('input/歌', result['findings'])

    def test_joined_stem_and_separated_stem(self):
        horizontal = np.array([[15,20],[60,20],[60,28],[15,28],[15,20]])
        rows = [[18,24,57,24], [38,33,38,74]]
        for top, joined in [(25, True), (31, False)]:
            stem = np.array([[34,top],[42,top],[42,80],[34,80],[34,top]])
            ink = InkBoundary([horizontal,stem], find_faces=False)
            findings = list(stem_contacts(rows, ['㇐','㇑'], [], ink, np.full((2,2),3)))
            self.assertEqual(bool(findings), joined)
