import unittest
from unittest.mock import patch

import numpy as np

from build_audit_examples import reserved
from component_audit import component_findings, examples, ink_bands, local_profile, predictions
from containment import InkBoundary


class ComponentAuditTests(unittest.TestCase):
    def test_template_does_not_read_the_test_endpoint_or_use_its_own_character(self):
        points = np.array([[20,20],[80,20],[20,20],[80,80],[20,80],[80,80]],dtype=float)
        entries = (np.array(['甲','乙']), np.array([points,points]), np.zeros((2,13)))
        moved = points+[7,9]
        moved[-1] = [32,77]
        votes = list(predictions(moved,5,entries,'甲'))
        self.assertEqual([v[0] for v in votes], ['乙'])
        np.testing.assert_allclose(votes[0][1], [87,89])

    def test_local_ink_confirms_transfer_to_another_character(self):
        wall = np.array([[15,15],[85,15],[85,85],[15,85],[15,15]])
        ink = InkBoundary([wall],find_faces=False)
        points = np.array([[20,20],[80,20],[80,20],[80,80],[20,80],[80,80]],dtype=float)
        profile = local_profile(ink,points[-1:])[0]
        entries = (np.array(['甲','乙']),np.array([points,points]),np.array([profile,profile]))
        rows = points.reshape(3,4).tolist()
        with patch('component_audit.examples',return_value={'口:㇑㇕㇐':{5:entries}}):
            def findings():
                return list(component_findings('丙',rows,['㇑','㇕','㇐'],[('口',[0,1,2])],ink,np.full((3,2),3)))
            self.assertFalse(findings())
            rows[2][2:] = [65,80]
            result = findings()
            self.assertEqual(result[0]['examples'], ['乙','甲'])
            self.assertEqual(result[0]['measured'], [80,80])

    def test_overlapping_contours_form_one_ink_band(self):
        rect = np.array([[10,10],[30,10],[30,30],[10,30],[10,10]])
        ink = InkBoundary([rect,rect+[10,0]], find_faces=False)
        self.assertEqual(list(ink_bands(ink,1,20)), [(10,40)])
        self.assertEqual(list(ink_bands(ink,1,50)), [])

    def test_reserved_characters_are_absent_from_every_face(self):
        for roles in examples().values():
            for donors, _, _ in roles.values():
                self.assertTrue(all(not reserved(c) for c in donors))
