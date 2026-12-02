"""Center a terminal marker on a verified, straight transverse stroke (240-unit frame)."""
import numpy as np
from fontTools.svgLib.path import parse_path

from alignment import crossing, disk_fits
from containment import InkBoundary
from geometry import SamplingPen, fit_reference, resample


def supporting_stroke(paths, stroke, side):
    own = paths[stroke][::-1] if side else paths[stroke]
    length = np.linalg.norm(np.diff(own, axis=0), axis=1).sum()
    if length < 13:
        return None
    direction = resample(own, np.array([min(.45, 8 / length)]))[0] - own[0]
    axis = int(np.argmax(abs(direction)))
    other = 1 - axis
    if abs(direction[other]) > .26 * abs(direction[axis]):
        # A short pen lead-in precedes some otherwise straight stems (王).
        if length < 40 or np.ptp(own[:, other]) > .045 * np.ptp(own[:, axis]):
            return None
        direction = resample(own, np.array([16 / length]))[0] - own[0]
        if abs(direction[other]) > .26 * abs(direction[axis]):
            return None
    neighbors = []
    for j, path in enumerate(paths):
        if j != stroke:
            distances = np.linalg.norm(path - own[0], axis=1)
            if distances.min() < 6:
                neighbors.append((j, distances.argmin()))
    if len(neighbors) != 1:
        return None
    host, nearest = neighbors[0]
    path = paths[host]
    if np.ptp(path[:, axis]) > max(7, .14 * np.ptp(path[:, other])):
        return None
    travel = np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    position = travel[nearest]
    if min(position, travel[-1] - position) < 12:
        return None
    a, b = resample(path, (position + np.array([-8, 8])) / travel[-1])
    tangent = b - a
    if (abs(tangent[axis]) > .24 * abs(tangent[other])
            or abs(tangent @ direction) > .27 * np.linalg.norm(tangent) * np.linalg.norm(direction)):
        return None
    return host, axis, np.sign(direction[axis])


def contact_target(ink, point, radius, host_ends, axis, sign):
    other = 1 - axis
    along = np.eye(2)[other]
    # Confirm the reference stroke actually spans this junction in the printed font.
    low, high = sorted(host_ends[:, other])
    if not low + 8 < point[other] < high - 8:
        return None
    bands = []
    for offset in (-14, -11, -9, 9, 11, 14):
        span = crossing(ink, point + offset * along, axis)
        if span is None or not 6 <= span[1] - span[0] <= 19:
            return None
        bands.append(span)
    if np.ptp(bands, axis=0).max() > .45:
        return None
    lo, hi = np.median(bands, axis=0)
    target = point.copy()
    target[axis] = round(float((lo + hi) / 2), 2)
    if max(abs(host_ends[:, axis] - target[axis])) > 1:
        return None
    if not .12 <= abs(target[axis] - point[axis]) <= min(1.8 + 1e-9, .32 * (hi - lo), radius):
        return None
    # The incoming stem should continue on its own side, and end at the far wall.
    beyond = point.copy()
    beyond[axis] = lo - .9 if sign > 0 else hi + .9
    if any(ink.room((beyond + offset * along)[None])[0] >= 0 for offset in (-2, 0, 2)):
        return None
    centers = []
    for distance in (1.5, 3, 5, 8):
        inside = point.copy()
        inside[axis] = hi + distance if sign > 0 else lo - distance
        stem = crossing(ink, inside, other)
        if stem is None or not 4 < stem[1] - stem[0] < 20:
            return None
        centers.append(np.mean(stem))
    # The typeface can have a slanted entrance even when the reference appears
    # orthogonal (列, 研). Measure both walls of the actual incoming stem.
    if (abs(centers[1] - point[other]) > 2 or np.ptp(centers) > .15 * (8 - 1.5)
            or not disk_fits(ink, target, radius)):
        return None
    return target


def align_terminals(glyph, commands, trace):
    """Run after radius selection. Preserve reviewed endpoints and existing alignments."""
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    contours = [np.asarray(path) for path in pen.paths]
    ink = InkBoundary(contours, find_faces=False)
    paths = []
    for path in fit_reference(commands, contours):
        length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        paths.append(resample(path, np.linspace(0, 1, max(41, int(length)))))
    points = np.asarray(glyph['strokes'], dtype=float).reshape(-1, 2)
    originals = {int(key) for key in glyph.get('originalPoints', {})}
    proposed = {}
    for k, point in enumerate(points):
        i, side = divmod(k, 2)
        if k in originals or trace[i][side] == 'reviewed':
            continue
        contact = supporting_stroke(paths, i, side)
        if contact is None:
            continue
        host, axis, sign = contact
        others = np.delete(points, k, axis=0)
        # Keep aligned rows and columns intact, including the corners of 買.
        if np.any(abs(others[:, axis] - point[axis]) <= .011) or np.any(np.linalg.norm(others - point, axis=1) < .12):
            continue
        target = contact_target(ink, point, glyph['radii'][i][side], points[2*host:2*host+2], axis, sign)
        if target is not None and np.all(np.linalg.norm(others - target, axis=1) >= .12):
            proposed[k] = (host, target)
    for k, (host, target) in proposed.items():
        if any(j != k and np.linalg.norm(target - other) < .12 for j, (_, other) in proposed.items()):
            continue
        i, side = divmod(k, 2)
        glyph.setdefault('originalPoints', {})[str(k)] = points[k].tolist()
        glyph['strokes'][i][2*side:2*side+2] = target.tolist()
        trace[i][side] = f'terminal-on-{host+1}'
