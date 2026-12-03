"""Measure the stem contacts of 匕 and four-stroke 礻 on the printed outline."""
import numpy as np
from fontTools.svgLib.path import parse_path

from alignment import crossing, disk_fits, preserves_contacts
from containment import InkBoundary, RADIUS
from geometry import SamplingPen, fit_reference, polygon_area, resample, unit
from square_contacts import joined_in_ink
from stroke_axis import projected_center, raster_errors


def hook_contact(ink, rows, members):
    if len(members) != 2:
        return {}
    for bar, stem in (members, members[::-1]):
        start, hook = rows[stem]
        ends = rows[bar]
        side = int(np.argmin(ends[:, 0]))
        point, far = ends[side], ends[1-side]
        run, rise = far-point
        if (run < 20 or not -.65 <= rise/run <= .1 or abs(point[0]-start[0]) > 14
                or point[1]-start[1] < 9 or hook[0]-start[0] < 15):
            continue
        x, y = start[0], point[1]
        walls = [crossing(ink, [x, y+d], 0) for d in (-13, -10, 10, 13)]
        if any(w is None for w in walls) or np.ptp(walls, axis=0).max() > .3:
            continue
        width = walls[0][1]-walls[0][0]
        if not 4 <= width <= 19 or abs(np.mean(walls[0])-x) > .25:
            continue
        distances = width/2 + np.array([2., 5., 8., 11.])
        if x+distances[-1]+2 >= far[0]:
            continue
        bands = [crossing(ink, [x+d, y+(x+d-point[0])*rise/run], 1) for d in distances]
        if any(b is None for b in bands):
            continue
        thickness = np.diff(bands).ravel()
        if thickness.min() < 3 or thickness.max() > 18 or np.ptp(thickness) > 1.3:
            continue
        centers = np.mean(bands, axis=1)
        curve = np.polyfit(distances, centers, 2)
        # Extrapolate across the junction only when both halves give the same slope.
        if abs(curve[0]) > .012 or abs(curve[1]-rise/run) > .32:
            continue
        target = np.round([x, curve[2]], 2)
        if (abs(target[1]-y) > max(2, .65*width) or abs(x-point[0]) > width
                or not joined_in_ink(ink, target, [x+distances[0], target[1]], 0)):
            continue
        return {(bar, side): target}
    return {}


def endpoint_owner(parts, point):
    owners = [wall for wall, ink in parts if ink.room(point[None])[0] > 0]
    return owners[0] if len(owners) == 1 else None


def sweep_tip(wall, contours, ink, point, direction, radius):
    fit = projected_center(wall, point, direction, radius)
    if fit is None:
        return None
    center, tangent, width = fit
    for inset in (0., .25, .5, .75, 1.):
        target = np.round(center+inset*tangent, 2)
        if disk_fits(ink, target, radius, margin=.22):
            errors = raster_errors(contours, point, target, tangent, radius, width)
            if errors is not None and errors[0]-errors[1] > .3 and errors[1] <= .3:
                return target
            break
    return None


def stem_branch(rows, radii, members, parts, sweep):
    _, _, stem, short = members
    base = rows[stem, 1]
    old = rows[stem, 0]
    if base[1]-old[1] < 22:
        return {}
    wall = endpoint_owner(parts, base)
    tip_wall = endpoint_owner(parts, rows[short, 1])
    if wall is None or tip_wall is None or wall is tip_wall or wall is sweep or tip_wall is sweep:
        return {}
    upright = InkBoundary([wall], find_faces=False)
    spans = [crossing(upright, [base[0], base[1]-d], 0) for d in (4, 10, 16)]
    if any(s is None for s in spans) or np.ptp(spans, axis=0).max() > .25:
        return {}
    if abs(base[0]-np.mean(spans[0])) > .2 or not 4 <= np.ptp(spans[0]) <= 19:
        return {}
    falling = InkBoundary([sweep], find_faces=False)
    # Intersect the vertical stem axis with the midpoint of the falling band.
    x = base[0]
    hits = (falling.a[:, 0] > x) != (falling.b[:, 0] > x)
    ys = np.sort(falling.a[hits, 1]+(x-falling.a[hits, 0])*falling.v[hits, 1]/falling.v[hits, 0])
    if len(ys) != 2 or not 5 <= np.ptp(ys) <= 24:
        return {}
    joint = np.round([x, np.mean(ys)], 2)
    if np.linalg.norm(joint-old) > 15 or upright.room(joint[None])[0] < -1:
        return {}
    short_ink = InkBoundary([tip_wall])
    faces = [(mid, inward) for mid, inward, _, _ in short_ink.faces
             if inward[0] > .35 and inward[1] > .35 and np.linalg.norm(mid-joint) < 10
             and np.linalg.norm(mid-rows[short, 0]) < 9]
    if len(faces) != 1:
        return {}
    mid, inward = faces[0]
    if falling.room(mid[None])[0] < 0:
        return {}
    for inset in np.arange(radii[short, 0]+.25, radii[short, 0]+4.1, .25):
        target = np.round(mid+inset*inward, 2)
        if (np.linalg.norm(target-joint) >= radii[short, 0]+radii[stem, 0]+.15
                and disk_fits(short_ink, target, radii[short, 0])):
            return {(stem, 0): joint, (short, 0): target}
    return {}


def align_top_dot(ink, rows, members):
    dot, bar = members[:2]
    top, foot = rows[dot]
    left = rows[bar, 0]
    if (abs(foot[0]-top[0]) > .25 or foot[1]-top[1] < 10
            or foot[0]-left[0] < 12 or not .01 <= abs(foot[1]-left[1]) < 1.5):
        return {}
    xs = left[0] + (foot[0]-left[0])*np.array([.25, .45, .65])
    bands = [crossing(ink, [x, left[1]], 1) for x in xs]
    if (any(b is None for b in bands) or np.ptp(bands, axis=0).max() > .2
            or not 4 <= np.ptp(bands[0]) <= 18 or abs(np.mean(bands[0])-left[1]) > .2):
        return {}
    target = np.array([foot[0], left[1]])
    return {(dot, 1): target} if joined_in_ink(ink, target, left, 0) else {}


def radical_points(ink, contours, rows, radii, members, commands, name):
    if len(members) != (4 if name == '礻' else 5):
        return {}
    stroke = members[1]
    parts = [(c, InkBoundary([c], find_faces=False)) for c in contours if polygon_area(c) > 0]
    point = rows[stroke, 1]
    wall = endpoint_owner(parts, point)
    if wall is None:
        return {}
    path = fit_reference(commands, contours)[stroke][::-1]
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    if length < 25 or np.linalg.norm(point-path[0]) > 15:
        return {}
    a, b = resample(path, np.array([1., 10.])/length)
    inward = unit(b-a)
    if inward[0] < .4 or inward[1] > -.25:
        return {}
    proposals = {}
    target = sweep_tip(wall, contours, ink, point, inward, radii[stroke, 1])
    if target is not None:
        proposals[stroke, 1] = target
    if name == '礻':
        proposals.update(align_top_dot(ink, rows, members))
        proposals.update(stem_branch(rows, radii, members, parts, wall))
        short = members[-1]
        start, end = rows[short]
        owner = endpoint_owner(parts, end)
        if owner is not None and np.linalg.norm(end-start) > 14:
            target = sweep_tip(owner, contours, ink, end, unit(start-end), radii[short, 1])
            if target is not None:
                proposals[short, 1] = target
    return proposals


def align_radical(glyph, name, members, trace=None, commands=None):
    if len(members) != {'匕': 2, '礻': 4, '衤': 5}[name]:
        return
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    contours = [np.asarray(p) for p in pen.paths]
    ink = InkBoundary(contours, find_faces=False)
    rows = np.asarray(glyph['strokes'], dtype=float).reshape(-1, 2, 2)
    radii = np.asarray(glyph.get('radii', [[RADIUS]*2]*len(rows)))
    proposed = (hook_contact(ink, rows, members) if name == '匕'
                else radical_points(ink, contours, rows, radii, members, commands, name))
    locked = {int(k) for k in glyph.get('originalPoints', {})}
    final = rows.copy()
    for (stroke, side), target in proposed.items():
        if np.array_equal(target, rows[stroke, side]):
            continue
        if (2*stroke+side in locked or (trace and str(trace[stroke][side]).startswith('reviewed'))
                or not disk_fits(ink, target, radii[stroke, side])):
            return
        final[stroke, side] = target
    if not preserves_contacts(rows, final, radii):
        return
    for (stroke, side), target in proposed.items():
        if not np.array_equal(target, rows[stroke, side]):
            glyph['strokes'][stroke][2*side:2*side+2] = target.tolist()
            if trace:
                trace[stroke][side] = 'hook-contact' if name == '匕' else 'radical-axis'
