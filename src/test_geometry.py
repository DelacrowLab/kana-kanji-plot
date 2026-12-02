"""Independent shape cases for the automatic endpoint matcher."""

import json
from pathlib import Path
import unittest

import numpy as np
from fontTools.svgLib.path import parse_path

from geometry import SamplingPen, fit_outline


def polygon(*points):
    return np.array((*points, points[0]), dtype=float)


class GeometryTests(unittest.TestCase):
    def test_open_strokes_follow_both_ends_of_the_printed_ink(self):
        # The references include a return hook on the upper stroke of ら.
        # Thinning clips the oblique mark on む and forks the lower face of ツ.
        # Measure against hand-inspected Noto cap centers, never fed to the matcher.
        here = Path(__file__).parent
        outlines = json.loads((here/'glyphs.json').read_text('utf8'))['glyphs']
        references = json.loads((here/'stroke-source.json').read_text('utf8'))['characters']
        cases = [('ら', 0, (89,58), (153,71)),
                 ('む', 2, (151,72), (184,103)),
                 ('ツ', 0, (60,67), (79,113))]
        for character, index, start_face, end_face in cases:
            with self.subTest(character=character):
                pen = SamplingPen()
                parse_path(outlines[character]['outline'], pen)
                contours = [np.asarray(path) for path in pen.paths]
                points, _ = fit_outline(references[character], contours)
                start, end = points[2*index:2*index+2]
                self.assertLess(np.linalg.norm(start-start_face), 10)
                self.assertLess(np.linalg.norm(end-end_face), 10)

    def test_horizontal_direction_and_translation(self):
        bar = polygon((40,108),(200,108),(200,132),(40,132))
        straight,_ = fit_outline(['M20 54H90'], [bar])
        reversed_path,_ = fit_outline(['M90 54H20'], [bar])
        self.assertLess(straight[0,0], 58)
        self.assertGreater(straight[1,0], 182)
        np.testing.assert_allclose(straight, reversed_path[::-1], atol=2)
        translated,_ = fit_outline(['M20 54H90'], [bar + (13,-9)])
        np.testing.assert_allclose(translated, straight + (13,-9), atol=2)

    def test_t_junction_is_a_stroke_endpoint(self):
        top = polygon((40,51),(200,51),(200,70),(40,70))
        stem = polygon((111,60),(130,60),(130,190),(111,190))
        marks,_ = fit_outline(['M20 20H90','M55 90V20'],[top,stem])
        self.assertLess(marks[0,0], 63)
        self.assertGreater(marks[1,0], 177)
        self.assertGreater(marks[2,1], 167)
        self.assertLess(np.linalg.norm(marks[3]-(120,61)), 12)

    def test_x_intersection_is_not_a_stroke_endpoint(self):
        diagonal = polygon((49,61),(61,49),(192,180),(180,192))
        reverse_diagonal = polygon((179,49),(191,61),(60,192),(48,180))
        marks,_ = fit_outline(['M20 20L90 90','M90 20L20 90'],[diagonal,reverse_diagonal])
        self.assertTrue((np.linalg.norm(marks-(120,120),axis=1)>70).all())
        self.assertLess(marks[0,0], marks[1,0])
        self.assertGreater(marks[2,0], marks[3,0])

    def test_closed_outline_keeps_two_semantic_endpoints(self):
        phase = np.linspace(0,2*np.pi,65)
        outer = np.column_stack((120+63*np.cos(phase),120+63*np.sin(phase)))
        inner = np.column_stack((120+43*np.cos(phase[::-1]),120+43*np.sin(phase[::-1])))
        circles = ['M55 90C5 90 5 20 55 20C105 20 105 90 55 90']
        marks,audit = fit_outline(circles,[outer,inner])
        np.testing.assert_array_equal(marks[0],marks[1])
        self.assertGreater(marks[0,1], 160)
        self.assertEqual(audit[0]['status'], 'closed seam')


if __name__ == '__main__':
    unittest.main()
