import unittest
import numpy as np

from alignment import align_contacts
from containment import InkBoundary
from test_containment import rectangle


class AlignmentTests(unittest.TestCase):
    def test_two_terminal_faces_share_a_transverse_bar(self):
        shapes = [rectangle(10, 45, 90, 55), rectangle(25, 48, 35, 85), rectangle(65, 15, 75, 52)]
        points = [[14,50], [86,50], [30,48], [30,81], [70,19], [70,52]]
        result = align_contacts([[s] for s in shapes], InkBoundary(shapes), points, [4]*6)
        self.assertEqual(result,{2:[30,50],5:[70,50]})

    def test_isolated_join_preserves_its_original_endpoint(self):
        shapes = [rectangle(10,45,90,55), rectangle(25,48,35,85)]
        pts = [[14,50],[86,50],[30,48],[30,81]]
        self.assertFalse(align_contacts([[s] for s in shapes], InkBoundary(shapes), pts, [4]*4))
