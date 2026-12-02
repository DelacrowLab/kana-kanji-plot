import json
from pathlib import Path
import unittest

import numpy as np
from fontTools.svgLib.path import parse_path

from containment import InkBoundary
from geometry import SamplingPen, fit_reference
from joins import stroke_faces
from test_containment import rectangle


class JoinTests(unittest.TestCase):
    def test_hidden_stem_cap_and_passing_bar(self):
        shapes = [rectangle(20,54,160,66), rectangle(84,59,96,148)]
        paths = [np.array([[20.,60],[160.,60]]), np.array([[101.,60],[90.,148]])]
        points = np.array([[24.,60],[156.,60],[101.,60],[90.,144]])
        joins, _ = stroke_faces(shapes, paths, points)
        self.assertEqual(set(joins), {2})
        center, radius = InkBoundary(shapes).fit_join(*joins[2])
        np.testing.assert_allclose(center, [90,59], atol=.02)
        self.assertEqual(radius, 4.)

    def test_crossing_does_not_create_an_endpoint(self):
        shapes = [rectangle(20,54,160,66), rectangle(84,30,96,148)]
        paths = [np.array([[20.,60],[160.,60]]),np.array([[90.,30],[90.,148]])]
        self.assertEqual(stroke_faces(shapes,paths,np.concatenate(paths)), ({}, {}))

    def test_protruding_stem_owns_the_exposed_tip(self):
        shapes = [rectangle(90,25,102,162), rectangle(20,141,96,153)]
        paths = [np.array([[96.,25],[96.,147]]),np.array([[20.,147],[98.,148]])]
        points = np.array([[96.,29],[91.,148],[24.,147],[96.,158]])
        joins,tips = stroke_faces(shapes,paths,points)
        np.testing.assert_allclose(joins[3][0], [96,147])
        np.testing.assert_allclose(tips[1], [96,157.55])

    def test_ho_and_mo_against_native_contour_faces(self):
        here = Path(__file__).parent
        glyphs = json.loads((here/'glyphs.json').read_text('utf8'))['glyphs']
        source = json.loads((here/'stroke-source.json').read_text('utf8'))['characters']
        for c, stroke, old, expected in [('ほ',4,[156,66],[146,68]),
                                         ('モ',3,[108,77],[109,69])]:
            with self.subTest(c=c):
                pen = SamplingPen()
                parse_path(glyphs[c]['outline'], pen)
                contours = [np.asarray(p) for p in pen.paths]
                points = np.array(glyphs[c]['strokes']).reshape(-1,2)
                index = 2*(stroke-1)
                points[index] = old
                joins, _ = stroke_faces(contours,fit_reference(source[c],contours),points)
                center, _ = InkBoundary(contours).fit_join(*joins[index])
                np.testing.assert_allclose(center, expected, atol=1.2)
                if c == 'ほ':
                    self.assertNotIn(4, joins)  # The lower horizontal starts at an exposed face.


if __name__ == '__main__':
    unittest.main()

