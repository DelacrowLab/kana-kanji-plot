"""Measure the lower lift of 氏 and the rectangular upper strokes of 良-like forms."""
import numpy as np
from fontTools.svgLib.path import parse_path

from alignment import crossing, disk_fits
from containment import InkBoundary
from geometry import SamplingPen, polygon_area
from marker_size import MARGIN

COMPONENTS = {'氏', '良', '艮', '食', '飠', '⻞'}
LIFT = '氏-lift'
FRAME = '良-frame'


def features(groups, types):
    """Resolve roles within each component, including both orders of its left wall."""
    result = set()
    for name, ids in groups:
        if name not in COMPONENTS:
            continue
        kinds = [types[i][0:1] for i in ids]
        if name == '氏':
            for j in range(len(ids) - 2):
                if kinds[j : j + 3] == ['㇙', '㇐', '㇂']:
                    result.add((LIFT, (ids[j], ids[j + 1])))
            continue
        for j in range(len(ids) - 2):
            if kinds[j : j + 3] != ['㇕', '㇐', '㇐']:
                continue
            if j + 3 < len(ids) and kinds[j + 3] == '㇙':
                wall = j + 3
            elif j and kinds[j - 1] == '㇑':
                wall = j - 1
            else:
                continue
            cap = min(wall, j) - 1
            roles = (ids[j], ids[j + 1], ids[j + 2], ids[wall])
            if cap >= 0 and kinds[cap] in ('㇑', '㇔', '㇒', '㇐'):
                roles += (ids[cap],)
            result.add((FRAME, roles))
    return sorted(result)


def lift_center(ink, contours, points, radii, roles):
    n, bar = roles
    old = points[n, 1]
    junction = points[bar, 0]
    # The slanted strip crosses the upright below its middle horizontal.
    if old[1] < junction[1] + 8:
        return {}
    candidates = []
    for contour in contours:
        low, high = contour.min(axis=0), contour.max(axis=0)
        width, height = high - low
        if width < 16 or height > 0.82 * width or polygon_area(contour) <= 0:
            continue
        if not (
            low[0] <= junction[0] <= high[0] - 8
            and low[0] - 1 <= old[0] <= high[0] + 1
            and low[1] - 2 <= old[1] <= high[1] + 2
        ):
            continue
        part = InkBoundary([contour])
        band = crossing(part, old, 1)
        if band is None or not 3 <= band[1] - band[0] <= 20:
            continue
        stem_x = junction[0]
        hit = (part.a[:, 0] > stem_x) != (part.b[:, 0] > stem_x)
        heights = part.a[hit, 1] + (stem_x - part.a[hit, 0]) * part.v[hit, 1] / part.v[hit, 0]
        if len(heights) != 2:
            continue
        for tip, inward, _, thickness in part.faces:
            if inward[0] > -0.8 or high[0] - tip[0] > thickness * 0.45 or np.mean(heights) - tip[1] < 1:
                continue
            radius = radii[n][1]
            center = (tip + inward * (radius + 0.25)).round(2)
            if (
                center[0] > junction[0] + 6
                and ink.room((tip - inward * 1.2)[None])[0] < 0
                and disk_fits(ink, center, radius, margin=MARGIN)
            ):
                candidates.append(center)
    if len(candidates) == 1 and np.linalg.norm(old - candidates[0]) > 1.25:
        return {(n, 1): candidates[0]}
    return {}


def straight_band(ink, axis, hint, samples):
    spans = []
    for along in samples:
        point = [hint, along] if axis == 0 else [along, hint]
        span = crossing(ink, point, axis)
        if span and 2.8 <= span[1] - span[0] <= 19:
            spans.append(span)
    if len(spans) < 3:
        return None
    spans = np.array(spans)
    nearby = np.abs(spans[:, None, :] - spans).max(axis=2) < 0.24
    same = spans[nearby[np.argmax(nearby.sum(axis=1))]]
    if len(same) < max(3, len(samples) * 0.42):
        return None
    return tuple(np.median(same, axis=0))


def frame_centers(ink, points, radii, roles):
    fold, middle, base, wall = roles[:4]
    left = np.median([points[n, 0, 0] for n in (fold, middle, base, wall)])
    right = np.median([points[n, 1, 0] for n in (fold, middle, base)])
    top = np.mean(points[[fold, wall], 0, 1])
    mid, bottom = [points[n, :, 1].mean() for n in (middle, base)]
    if right - left < 14 or min(mid - top, bottom - mid) < 6:
        return {}
    # Take sections between junctions, where only the walls or bars are present.
    xs = np.linspace(left, right, 15)[2:-2]
    rows = [straight_band(ink, 1, y, xs) for y in (top, mid, bottom)]
    if any(b is None for b in rows):
        return {}
    top, mid, bottom = [np.mean(b) for b in rows]
    if min(rows[i + 1][0] - rows[i][1] for i in (0, 1)) < 2:
        return {}
    ys = np.concatenate([np.linspace(rows[i][1], rows[i + 1][0], 7)[1:-1] for i in (0, 1)])
    rails = [straight_band(ink, 0, x, ys) for x in (left, right)]
    if any(b is None for b in rails):
        return {}
    left, right = [np.mean(b) for b in rails]
    targets = {
        (fold, 0): (left, top),
        (wall, 0): (left, top),
        (middle, 0): (left, mid),
        (middle, 1): (right, mid),
        (base, 0): (left, bottom),
        (base, 1): (right, bottom),
    }
    # Some fonts let the upright extend below the last horizontal.
    if abs(points[fold, 1, 1] - bottom) < radii[fold][1] + 1:
        targets[fold, 1] = (right, bottom)
    if len(roles) == 5:
        tick = roles[4]
        begin, end = points[tick]
        if left + 3 < end[0] < right - 3 and abs(end[1] - top) < 5 and top - begin[1] > 4:
            # Only align a vertical that actually reaches the horizontal band.
            ys = np.linspace(begin[1], rows[0][0], 9)[1:-1]
            post = straight_band(ink, 0, end[0], ys) if ys[-1] > ys[0] else None
            if post and abs(begin[0] - np.mean(post)) < 1.5 and abs(end[0] - np.mean(post)) < 2:
                x = round(float(np.mean(post)), 2)
                path = np.column_stack((np.full(12, x), np.linspace(begin[1], top, 12)))
                if np.min(ink.room(path)) > 0:
                    targets[tick, 1] = (x, top)
    # Keep the entire row on one ordinate. At a narrow outside corner the
    # center of the bar may leave less than a radius of ink. Move the whole
    # row towards the interior by the smallest hundredth that fits.
    changes = {}
    for y, direction in ((top, 1), (mid, 0), (bottom, -1)):
        members = [key for key, xy in targets.items() if xy[1] == y]
        if any(np.linalg.norm(points[n, side] - targets[n, side]) > 6 for n, side in members):
            return {}
        for step in range(101 if direction else 1):
            centers = {
                key: np.round([targets[key][0], y + direction * 0.01 * step], 2) for key in members
            }
            if all(
                disk_fits(ink, xy, radii[n][side], margin=MARGIN) for (n, side), xy in centers.items()
            ):
                changes.update(centers)
                break
        else:
            return {}
    return changes


def measurements(glyph, groups, contours=None):
    roles = [(name, ids) for name, ids in groups if name in (LIFT, FRAME)]
    if not roles:
        return {}
    if contours is None:
        pen = SamplingPen()
        parse_path(glyph['outline'], pen)
        contours = [np.array(c) for c in pen.paths]
    ink = InkBoundary(contours, find_faces=False)
    points = np.array(glyph['strokes']).reshape(-1, 2, 2)
    result = {}
    for name, ids in roles:
        if name == LIFT:
            measured = lift_center(ink, contours, points, glyph['radii'], ids)
        else:
            measured = frame_centers(ink, points, glyph['radii'], ids)
        for key, center in measured.items():
            result[key] = (name, center)
    return result


def align_component_axes(glyph, groups, trace):
    for (n, side), (name, point) in measurements(glyph, groups).items():
        if glyph['strokes'][n][2 * side : 2 * side + 2] == point.tolist():
            continue
        glyph['strokes'][n][2 * side : 2 * side + 2] = point.tolist()
        trace[n][side] = name
        original = glyph.get('originalPoints', {})
        original.pop(2 * n + side, None)
        original.pop(str(2 * n + side), None)
        if not original:
            glyph.pop('originalPoints', None)
