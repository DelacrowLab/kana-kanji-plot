"""Align endpoints on a measured horizontal band of 宀, 亠 or 冖."""
import numpy as np
from fontTools.svgLib.path import parse_path

from alignment import crossing
from marker_size import MARGIN, segment_distance
from containment import InkBoundary
from geometry import SamplingPen, fit_reference


def roof_groups(groups):
    # 宀 contains a nested 冖. Measure that bar only once.
    result = {}
    for name, ids in groups:
        expected = {'宀': 3, '亠': 2, '冖': 2}.get(name)
        if len(ids) == expected and (ids[-1] not in result or name == '宀'):
            result[ids[-1]] = (name, ids)
    return list(result.values())


def native_band(contours, left, right, y_hint):
    width = right - left
    if width < 20:
        return None
    bands = set()
    for contour in contours:
        a, b = contour[:-1], contour[1:]
        edges = (np.abs(a[:, 1]-b[:, 1]) < .006) & (np.abs(a[:, 0]-b[:, 0]) > max(3, .09*width))
        walls = {}
        for p, q in zip(a[edges], b[edges]):
            if abs(p[1]-y_hint) > 14:
                continue
            y = round(float((p[1]+q[1])/2), 3)
            walls.setdefault(y, []).append(sorted((p[0], q[0])))
        if len(walls) < 2:
            continue
        boundary = InkBoundary([contour], find_faces=False)
        for top in walls:
            for bottom in walls:
                thickness = bottom - top
                if not 3 <= thickness <= 20:
                    continue
                mid = (top+bottom)/2
                if abs(mid-y_hint) > min(9, .75*thickness):
                    continue
                spans = walls[top] + walls[bottom]
                x0, x1 = min(lo for lo, _ in spans), max(hi for _, hi in spans)
                if abs(x0-left) > max(8, .16*width) or abs(x1-right) > max(8, .16*width):
                    continue
                # Probe both sides of the middle. A post or a hanging corner
                # can hide either wall at a single x coordinate.
                support = []
                for fraction in np.linspace(.10, .90, 13):
                    x = left + fraction*width
                    interval = crossing(boundary, np.array([x, mid]), 1)
                    if interval and np.max(np.abs(np.array(interval)-[top, bottom])) < .07:
                        support.append(fraction)
                if len(support) >= 4 and min(support) < .45 and max(support) > .55:
                    bands.add((top, bottom))
    return next(iter(bands)) if len(bands) == 1 else None


def fit_row(full, glyph, endpoints, middle):
    # Keep a common radius within each character. A bar can be a fraction of a
    # unit thinner than a nominal dot (優). First try a common subpixel shift.
    offsets = np.r_[0., np.stack((np.arange(.01, .251, .01), -np.arange(.01, .251, .01)), axis=1).ravel()]
    shifts = np.column_stack((np.zeros(len(offsets)), offsets))
    spare = np.full(len(offsets), np.inf)
    for i, side, _ in endpoints:
        origin = np.array([glyph['strokes'][i][2*side], middle])
        if full.room(origin[None])[0] <= 0:
            return None
        a, b = full.exposed_edges(origin)
        if len(a):
            distance = segment_distance(shifts, a-origin, b-origin)
            spare = np.minimum(spare, distance - glyph['radii'][i][side] - MARGIN)
    options = np.flatnonzero(spare >= 0)
    if len(options):
        return round(float(middle + offsets[options[0]]), 2)
    # When posts enter the band from opposite sides no common shift may fit.
    # Only allow a tiny adjustment, and only for an already uniform glyph.
    radii = np.array(glyph['radii'])
    if spare[0] < -.12 or np.ptp(radii) > 0:
        return None
    radius = float(np.floor((radii.flat[0]+spare[0])*100)/100)
    glyph['radii'] = [[radius, radius] for _ in radii]
    return middle


def align_roofs(glyph, commands, groups, trace):
    roofs = roof_groups(groups)
    if not roofs:
        return []
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    contours = [np.asarray(p) for p in pen.paths]
    full = InkBoundary(contours, find_faces=False)
    paths = fit_reference(commands, contours)
    caps = None
    measures = []
    for name, ids in roofs:
        host = ids[-1]
        bar = glyph['strokes'][host]
        left, right = bar[0], bar[2]
        if name == '亠' and abs(bar[3]-bar[1]) > 20:
            # Some horizontal strokes turn back down before their endpoint (之).
            span = crossing(full, np.array(bar[:2]), 0)
            if span and abs(span[0]-left) < 9 and abs(span[1]-paths[host][:,0].max()) < 20:
                right = span[1]
        band = native_band(contours, left, right, bar[1])
        if band is None:
            continue
        top, bottom = band
        middle = round((top+bottom)/2, 2)
        known = {(host, 0)}
        if name == '亠':
            known.update(((host, 1), (ids[0], 1)))
        else:
            known.add((ids[-2], 0))
            if name == '宀':
                known.add((ids[0], 1))
        refs = paths[host]
        # Exclude the downward turn on the right side of a roof.
        if name != '亠':
            refs = refs[:np.argmax(refs[:, 0])+1]
        inspected = []
        for i, row in enumerate(glyph['strokes']):
            for side in (0, 1):
                k = 2*side
                x, y = row[k:k+2]
                is_roof = (i, side) in known
                if not is_roof and (i in ids or not left+3 < x < right-3):
                    continue
                if not top-.16 <= y <= bottom+.16:
                    continue
                if not is_roof:
                    path = paths[i][::-1] if side else paths[i]
                    # A nearby independent or parallel endpoint is not a
                    # junction, even if its projected height looks similar.
                    far = np.flatnonzero(np.linalg.norm(path-path[0], axis=1) >= 5)
                    if not len(far):
                        continue
                    dx, dy = path[far[0]] - path[0]
                    if abs(dy) < .45*abs(dx) or np.min(np.linalg.norm(refs-path[0], axis=1)) > 14:
                        # In the printed 穴 the two legs touch the roof even
                        # where the handwritten reference leaves a gap. Require
                        # a physical stroke cap at this endpoint, facing inward.
                        if caps is None:
                            # A cap covered by the roof is invisible in the union.
                            caps = [face for contour in contours for face in InkBoundary([contour]).faces]
                        unit = np.array([dx, dy]) / np.hypot(dx, dy)
                        if not any(np.linalg.norm(cap-[x,y]) < 1 and normal @ unit > .30
                                   for cap, normal, _, _ in caps):
                            continue
                if trace[i][side] in ('reviewed', 'reviewed-falling-start', 'stroke-cap'):
                    continue
                inspected.append((i, side, y))
        target_y = fit_row(full, glyph, inspected, middle) if inspected else None
        applied = []
        if target_y is not None:
            for i, side, y in inspected:
                applied.append((i, side, y, target_y))
                if y != target_y:
                    glyph['strokes'][i][2*side+1] = target_y
                    trace[i][side] = 'roof-center'
        measures.append((name, host, top, bottom, applied))
    return measures
