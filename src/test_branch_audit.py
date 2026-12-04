import copy
import unittest

import numpy as np

from audit_plots import ROOT, bundled, inspect, references
from branch_audit import branch_findings


class BranchAuditTests(unittest.TestCase):
    def test_contact_with_an_isolated_displaced_endpoint(self):
        # A bar branches from a stem. Moving its start along the stem leaves the
        # disk entirely inside ink and does not bring it near another endpoint.
        contours = [np.array([[46,20],[54,20],[54,160],[46,160],[46,20]]),
                    np.array([[50,76],[110,76],[110,84],[50,84],[50,76]])]
        strokes = np.array([[[50,24],[50,156]], [[50,80],[106,80]]])
        for flip in (False, True):
            for transpose in (False, True):
                def transform(xy):
                    xy = np.array(xy)
                    if flip:
                        xy[...,0] = 190-xy[...,0]
                    return xy[...,::-1] if transpose else xy
                walls = [transform(w) for w in contours]
                good = transform(strokes)
                commands = [f'M{x} {y} L{u} {v}' for x,y,u,v in good.reshape(-1,4)]
                def audit(rows):
                    return list(branch_findings(rows.reshape(-1,4), commands, walls, np.full((2,2),3)))
                self.assertEqual(audit(good), [])
                wrong = good.copy()
                wrong[1,0] = transform([50,94])
                self.assertEqual([(f['stroke'],f['side']) for f in audit(wrong)], [(2,0)])

    def test_displacement_along_a_printed_bar(self):
        for c, stroke in [('丁',2), ('下',2), ('天',3), ('羊',6)]:
            glyph = references()[0][c]
            for dx in (0, -14, 14):
                trial = copy.deepcopy(glyph)
                trial['strokes'][stroke-1][0] += dx
                rows = inspect(c, 'input', trial, 4, calibrated=False)
                found = any(r['kind']=='displaced-branch' and
                            (r['stroke'],r['side'])==(stroke,0) for r in rows)
                self.assertEqual(found, bool(dx), (c, dx))

    def test_caps_and_parallel_bars_without_calibration(self):
        catalog = references()[0]
        self.assertFalse(any(r['kind']=='displaced-branch' and r['stroke']==6
                             for r in inspect('資', 'input', catalog['資'], 4, calibrated=False)))
        shifted = copy.deepcopy(catalog['廸'])
        shifted['strokes'][3] = [108.79,105.0,181.73,105.0]
        flags = inspect('廸', 'input', shifted, 4, calibrated=False)
        self.assertEqual({(r['stroke'],r['side']) for r in flags if r['kind']=='displaced-bar'},
                         {(4,0),(4,1)})

    def test_tapered_exposed_tip(self):
        glyph = copy.deepcopy(references()[0]['属'])
        glyph['strokes'][11][:2] = [161.73,165.03]
        def recessed():
            return [r for r in inspect('属', 'input', glyph, 4, True, calibrated=False)
                    if r['kind']=='recessed-exposed-cap' and (r['stroke'],r['side'])==(12,0)]
        finding, = recessed()
        self.assertGreater(finding['advance'], 1.5)
        self.assertEqual(finding['radius'], glyph['radii'][11][0])
        glyph['strokes'][11][:2] = finding['measured']
        self.assertEqual(recessed(), [])

    def test_replay_of_misplaced_contacts(self):
        fixtures = {
            '資': ('noto', [(4,0,[106.68,67.36],[112.87,60.28])]),
            '旅': ('yu', [(4,0,[70,109.5],[70.22,78.46]), (9,1,[154.39,122.91],[159.07,138.23]),
                          (10,0,[153.63,119.87],[150.17,103.26])]),
        }
        for c, (face, endpoints) in fixtures.items():
            glyph = references()[0][c] if face=='noto' else bundled(c, face, ROOT/'font-plots')
            if glyph is None:  # The public checkout omits system font outlines.
                continue
            for corrected in (False, True):
                trial = copy.deepcopy(glyph)
                for n, side, old, contact in endpoints:
                    trial['strokes'][n-1][2*side:2*side+2] = contact if corrected else old
                rows = inspect(c, 'input', trial, 4, calibrated=False)
                found = {(r['stroke'], r['side']) for r in rows if r['kind']=='displaced-branch'}
                expected = {(n,side) for n, side, _, _ in endpoints}
                if corrected:
                    self.assertFalse(expected & found)
                else:
                    self.assertTrue(expected <= found)
