import copy
import multiprocessing
import pickle
import unittest
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import native_contour
from containment import InkBoundary


def recompute_room(boundary, points):
    assert boundary._index is None
    result = boundary.room(points)
    assert boundary._index is not None
    return result


@unittest.skipIf(native_contour.LIBRARY is None, 'optional contour accelerator is unavailable')
class NativeContourTests(unittest.TestCase):
    def test_index_matches_numpy_on_tiles_holes_and_overlap(self):
        outlines = [
            [(-8, 0), (240, 0), (240, 256), (-8, 256), (-8, 0)],
            [(16, 16), (16, 64), (64, 64), (64, 16), (16, 16)],
            [(200, -18), (130, 230), (220, 240), (274, -16), (200, -18)],
        ]
        boundary = InkBoundary([np.asarray(outline, dtype=float) for outline in outlines],
                               find_faces=False)
        tiles = np.arange(-32, 289, 16, dtype=float)
        grid = np.stack(np.meshgrid(tiles, tiles), axis=-1).reshape(-1, 2)
        random = np.random.default_rng(753).uniform(-40, 300, (5000, 2))
        for points in (grid, np.nextafter(grid, np.inf), np.nextafter(grid, -np.inf),
                       random, random[40:5:-2], random[:1]):
            expected = boundary._room_numpy(points)
            actual = boundary.room(points)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
        self.assertIsNotNone(boundary._index)

    def test_copy_and_spawn_build_independent_indexes(self):
        outline = np.array([(0, 0), (32, 0), (32, 32), (0, 32), (0, 0)], dtype=float)
        boundary = InkBoundary([outline], find_faces=False)
        points = np.array([(0, 0), (16, 15), (40, 32)], dtype=float)
        expected = boundary.room(points)
        with self.assertRaises(ValueError):
            boundary._index.room(np.zeros((2, 1)))
        with self.assertRaises(TypeError):
            pickle.dumps(boundary._index)
        self.assertIsNone(copy.deepcopy(boundary)._index)
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn')) as pool:
            actual = pool.submit(recompute_room, boundary, points).result(timeout=60)
        np.testing.assert_array_equal(actual, expected)
