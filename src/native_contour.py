"""Optional local accelerator for the signed contour clearance calculation."""
import ctypes
import os
import weakref

import numpy as np

from build_native import library_path


def load_library():
    if os.environ.get('KANA_PLOT_PYTHON_ONLY') == '1':
        return None
    try:
        library = ctypes.CDLL(str(library_path()))
        pointer, count = ctypes.c_void_p, ctypes.c_size_t
        library.contour_v1_create.argtypes = [count, pointer, pointer, pointer, pointer]
        library.contour_v1_create.restype = pointer
        library.contour_v1_destroy.argtypes = [pointer]
        library.contour_v1_destroy.restype = None
        library.contour_v1_room.argtypes = [pointer, count, pointer, pointer]
        library.contour_v1_room.restype = None
    except (OSError, AttributeError):
        return None
    return library


LIBRARY = load_library()


class ContourIndex:
    def __init__(self, boundary):
        arrays = [np.require(a, dtype=np.float64, requirements=['C', 'A'])
                  for a in (boundary.a, boundary.b, boundary.v, boundary.length2)]
        count = len(boundary.a)
        if (any(a.shape != (count, 2) for a in arrays[:3]) or arrays[3].shape != (count,)
                or not all(np.isfinite(a).all() for a in arrays[:2])):
            raise ValueError('Invalid contour edge buffers')
        self.handle = LIBRARY.contour_v1_create(count, *(a.ctypes.data for a in arrays))
        if not self.handle:
            raise MemoryError('Could not allocate contour index')
        weakref.finalize(self, LIBRARY.contour_v1_destroy, self.handle)

    def __reduce__(self):
        raise TypeError('A native contour index belongs to its creating process')

    def room(self, points):
        points = np.require(points, dtype=np.float64, requirements=['C', 'A'])
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError('Expected an (n, 2) array of point coordinates')
        if not np.isfinite(points).all():
            return None  # Let the caller preserve NumPy handling of non-finite queries.
        result = np.empty(len(points), dtype=np.float64)
        LIBRARY.contour_v1_room(self.handle, len(points), points.ctypes.data, result.ctypes.data)
        return result
