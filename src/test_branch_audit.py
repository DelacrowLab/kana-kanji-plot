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

    def test_replay_of_misplaced_contacts(self):
        fixtures = {
            '資': ('noto', [(4,0,[106.68,67.36],[117,60]), (6,0,[142.19,62.4],[142,72])]),
            '旅': ('yu', [(4,0,[70,109.5],[70,78.5]), (9,1,[154.39,122.91],[159,135]),
                          (10,0,[153.63,119.87],[150,105])]),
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
