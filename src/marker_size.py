"""Enlarge reduced disks within the ink around the originally matched endpoint."""
import numpy as np
from fontTools.svgLib.path import parse_path

from containment import InkBoundary, RADIUS
from geometry import SamplingPen

# Limit the correction to less than one nominal diameter in the 240-unit frame.
TRAVEL = 7.0
# SamplingPen flattens each quadratic into 30 pieces and each cubic into 40.
# Retain clearance for that approximation and two-decimal center coordinates.
MARGIN = 0.06


def grid(halfwidth, step):
    axis = np.arange(-halfwidth, halfwidth + step / 2, step)
    return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)


COARSE = grid(TRAVEL, .5)
FINE = grid(.5, .1)


def segment_distance(offsets, a, b):
    """Distances from candidate centers to the exposed edges near the old center."""
    if not len(a):
        return np.full(len(offsets), RADIUS + MARGIN)
    vx, vy = (b - a).T
    dx = offsets[:, 0, None] - a[:, 0]
    dy = offsets[:, 1, None] - a[:, 1]
    fraction = np.clip((dx * vx + dy * vy) / (vx * vx + vy * vy), 0, 1)
    dx = dx - fraction * vx
    dy = dy - fraction * vy
    return np.sqrt((dx * dx + dy * dy).min(axis=1))


def local_disk(boundary, center, original, old_radius, neighbors, target):
    # Both positions must support the same radius when contact alignment is toggled.
    origins = np.unique([center, original], axis=0)
    edges = []
    for start in origins:
        a, b = boundary.exposed_edges(start, padding=TRAVEL + RADIUS + 1)
        edges.append((a - start, b - start))
    locked = center != original

    def best(offsets):
        offsets = np.round(offsets, 2)
        travel = np.linalg.norm(offsets, axis=1)
        keep = (travel <= TRAVEL) & (offsets[:, locked] == 0).all(axis=1)
        # Keep separate stroke ends on their own side of their mutual bisector.
        for other in neighbors:
            keep &= 2 * (offsets @ other) < other @ other
        offsets, travel = offsets[keep], travel[keep]
        room = np.full(len(offsets), target + MARGIN)
        for a, b in edges:
            room = np.minimum(room, segment_distance(offsets, a, b))
            # A boundary crossing lies within half the sample spacing of a sample.
            # Require the whole *route* to stay in ink, including near narrow gaps.
            for fraction in (.25, .5, .75, 1.0):
                room[segment_distance(offsets * fraction, a, b) <= travel / 8 + .02] = -np.inf
        radii = np.floor(np.minimum(target, room - MARGIN) * 100 + 1e-7) / 100
        order = np.lexsort((travel, -radii))
        i = order[0]
        return offsets[i], radii[i], travel[i]

    coarse, _, _ = best(COARSE)
    offset, radius, _ = best(np.vstack([coarse + FINE, [0., 0.]]))
    if radius <= old_radius:
        return np.zeros(2), old_radius
    return offset, float(radius)


def enlarge_markers(glyph):
    radii = np.asarray(glyph.get('radii', []), dtype=float).ravel()
    small = np.flatnonzero(radii < RADIUS)
    if not len(small):
        return
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    boundary = InkBoundary([np.asarray(path) for path in pen.paths], find_faces=False)
    centers = np.array(glyph['strokes'], dtype=float).reshape(-1, 2)
    originals = glyph.get('originalPoints', {})
    def solve(i, target):
        center = centers[i]
        key = str(i) if str(i) in originals else i
        previous = np.asarray(originals.get(key, center))
        signature = (tuple(center), tuple(previous), radii[i], target)
        if signature not in solved:
            vectors = centers - center
            distance = np.linalg.norm(vectors, axis=1)
            neighbors = vectors[(distance > .001) & (distance < 2 * TRAVEL)]
            solved[signature] = local_disk(boundary, center, previous, radii[i], neighbors, target)
        return solved[signature]

    solved = {}
    # First establish a common radius. Then move only centers that need more room.
    common = min(solve(i, RADIUS)[1] for i in small)
    corrected = centers.copy()
    for i in np.flatnonzero(radii < common):
        offset, supported = solve(i, common)
        if supported < common:
            # The fine grid around a different coarse optimum can miss a valid
            # location already verified in the first pass.
            offset, _ = solve(i, RADIUS)
        corrected[i] = np.round(centers[i] + offset, 2)
        key = str(i) if str(i) in originals else i
        if key in originals:
            originals[key] = np.round(np.asarray(originals[key]) + offset, 2).tolist()
    glyph['strokes'] = corrected.reshape(-1, 4).tolist()
    glyph['radii'] = [[common, common] for _ in glyph['strokes']]
