import unittest

import numpy as np

from cap_audit import cap_findings
from containment import InkBoundary


class ExposedCapTests(unittest.TestCase):
    def test_rotated_bar_in_both_writing_directions(self):
        for angle in (0, .37, 1.57):
            axis = np.array([np.cos(angle), np.sin(angle)])
            normal = np.array([-axis[1],axis[0]])
            origin = np.array([80.,80.])
            ends = np.array([origin, origin+60*axis])
            wall = np.array([ends[0]-5*normal, ends[1]-5*normal,
                             ends[1]+5*normal, ends[0]+5*normal, ends[0]-5*normal])
            ink = InkBoundary([wall], find_faces=False)
            for reverse in (False, True):
                centers = np.array([origin+10*axis, ends[1]-3.2*axis])
                path = np.linspace(*ends, 61)
                if reverse:
                    centers, path = centers[::-1], path[::-1]
                def findings():
                    return list(cap_findings(centers.reshape(1,4), [path], [wall],
                                             np.full((1,2),3.), ink))
                flag, = findings()
                self.assertEqual(flag['side'], int(reverse))
                self.assertGreater(flag['advance'], 6)
                centers[flag['side']] = flag['measured']
                self.assertEqual(findings(), [])
