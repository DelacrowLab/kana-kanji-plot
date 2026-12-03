"""Place a T-junction endpoint on the centerline of the transverse stroke."""
import numpy as np
from fontTools.svgLib.path import parse_path

from alignment import crossing, disk_fits, preserves_contacts
from containment import InkBoundary
from geometry import SamplingPen, fit_reference, resample


def pen_approaches(path, host, end, axis):
    """Check a local pen segment, including the last segment of a bent stroke."""
    path = path[::-1] if end else path
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    if length < 9 or np.linalg.norm(host - path[0], axis=1).min() > 11:
        return 0
    a, b = resample(path, np.minimum([2., 12.], length)/length)
    direction = b - a
    if abs(direction[axis]) < 4 or abs(direction[1-axis]) > .42*abs(direction[axis]):
        return 0
    return np.sign(direction[axis])


def joined_in_ink(ink, target, inside, axis):
    # Between consecutive outline intersections, winding is constant. Test
    # every interval, including subpixel white gaps between adjacent strokes.
    other = 1-axis
    level = target[other]
    mask = (ink.a[:, other] > level) != (ink.b[:, other] > level)
    hits = ink.a[mask, axis] + (level-ink.a[mask, other])*ink.v[mask, axis]/ink.v[mask, other]
    lo, hi = sorted((target[axis], inside[axis]))
    cuts = np.unique(np.r_[lo, hits[(lo < hits) & (hits < hi)], hi])
    samples = np.tile(target, (len(cuts)-1, 1))
    samples[:, axis] = (cuts[:-1]+cuts[1:])/2
    return len(samples) > 0 and np.all(ink.room(samples) > 0)


def measured_contact(ink, point, radius, host, axis, sign, *, distances=(6, 8, 10, 12, 14)):
    """Measure host walls on either side and verify the incoming stem in the font."""
    other = 1 - axis
    along = np.eye(2)[other]
    across = np.eye(2)[axis]
    low, high = sorted(host[:, other])
    sides = []
    for direction, available in ((-1, point[other]-low), (1, high-point[other])):
        bands = []
        for distance in distances:
            if distance > available:
                break
            hit = crossing(ink, point + direction*distance*along, axis)
            if hit and 4 <= hit[1]-hit[0] <= 19:
                bands.append(hit)
        if len(bands) < 2 or np.ptp(bands, axis=0).max() > .35:
            return None
        sides.append(np.median(bands, axis=0))
    if np.max(np.abs(sides[0]-sides[1])) > .35:
        return None
    lo, hi = np.mean(sides, axis=0)
    center = round(float((lo+hi)/2), 2)
    if (np.max(np.abs(host[:, axis]-center)) > .18 or
            abs(point[axis]-center) > min(radius, .4*(hi-lo))):
        return None
    # If the existing endpoints share a line within the measured ink center,
    # use that exact coordinate (their stored values can be quarter-pixel rounded).
    if host[0, axis] == host[1, axis]:
        center = host[0, axis]
    # A T has ink only on the incoming side beyond the transverse band.
    target = point.copy()
    target[axis] = center
    outside = target.copy()
    outside[axis] = lo-.8 if sign > 0 else hi+.8
    if np.any(ink.room(outside + np.array([-2., 0., 2.])[:, None]*along) >= 0):
        return None
    edge = target.copy()
    edge[axis] = hi if sign > 0 else lo
    if not joined_in_ink(ink, target, edge + 8*sign*across, axis):
        return None
    centers = []
    for distance in (1.5, 4, 8):
        span = crossing(ink, edge + distance*sign*across, other)
        if span is None or not 3.5 <= span[1]-span[0] <= 19:
            return None
        centers.append(np.mean(span))
    if (abs(centers[0]-point[other]) > 1.6 or np.ptp(centers) > 1.2 or
            not disk_fits(ink, target, radius)):
        return None
    return target


def align_square_contacts(glyph, commands, trace):
    sources = np.asarray(glyph['strokes'], dtype=float).reshape(-1, 2, 2)
    points = sources.reshape(-1, 2)
    radii = np.asarray(glyph['radii']).reshape(-1)
    locked = {int(k) for k in glyph.get('originalPoints', {})}
    proposals = {}
    ink = paths = None
    for host_index, host in enumerate(sources):
        extent = np.abs(host[1]-host[0])
        axis = int(np.argmin(extent))
        other = 1-axis
        if extent[axis] > .35 or extent[other] < 18:
            continue
        lo, hi = sorted(host[:,other])
        gap = np.abs(points[:,axis]-host[:,axis].mean())
        candidates = np.flatnonzero((gap >= .12) & (gap <= np.minimum(3.6,radii)) &
                                    (points[:,other] >= lo+8) & (points[:,other] <= hi-8))
        for k in candidates:
            i, end = divmod(int(k), 2)
            label = str(trace[i][end])
            if (i == host_index or k in locked or label.startswith(('reviewed','automatic-falling','terminal-on','square-on'))
                    or label in ('stroke-cap', 'roof-center')):
                continue
            point = points[k]
            peers = np.delete(points, k, axis=0)
            if np.any(np.abs(peers[:,axis]-point[axis]) <= .011):
                continue
            if ink is None:
                pen = SamplingPen()
                parse_path(glyph['outline'], pen)
                contours = [np.asarray(p) for p in pen.paths]
                ink = InkBoundary(contours, find_faces=False)
                paths = fit_reference(commands, contours)
            sign = pen_approaches(paths[i], paths[host_index], end, axis)
            if sign:
                target = measured_contact(ink, point, radii[k], host, axis, sign)
                if target is not None and np.linalg.norm(target-point) >= .12 and np.all(np.linalg.norm(peers-target,axis=1) > .12):
                    proposals.setdefault(k, []).append((host_index, target))
    unique = {k: v[0] for k,v in proposals.items() if len(v) == 1}
    for k, (host, target) in unique.items():
        if any(j != k and np.linalg.norm(other_target-target) <= .12 for j, (_,other_target) in unique.items()):
            continue
        i, end = divmod(int(k), 2)
        glyph['strokes'][i][2*end:2*end+2] = target.tolist()
        trace[i][end] = f'square-on-{host+1}'


def align_enclosure_base(glyph, members, trace):
    """Center the closing bar of 囗 on its two straight, protruding uprights."""
    if len(members) != 3:
        return
    left, right, bar = members
    tips = np.asarray([glyph['strokes'][i][2:] for i in (left, right)])
    ends = np.asarray(glyph['strokes'][bar], dtype=float).reshape(2, 2)
    width = ends[1, 0] - ends[0, 0]
    if width < 32 or abs(ends[0, 1] - ends[1, 1]) > .1:
        return
    if np.any(tips[:, 1] - ends[:, 1] < 4) or np.all(tips[:, 0] == ends[:, 0]):
        return
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    ink = InkBoundary([np.asarray(p) for p in pen.paths], find_faces=False)
    targets = []
    for side, (point, tip) in enumerate(zip(ends, tips)):
        radius = glyph['radii'][bar][side]
        if abs(point[0] - tip[0]) > min(2.5, radius):
            return
        inward = 1 if side == 0 else -1
        bars = [crossing(ink, point + [inward*d, 0], 1) for d in (10, 14)]
        if any(b is None for b in bars) or np.ptp(bars, axis=0).max() > .2:
            return
        top, bottom = bars[0]
        if not 3 <= bottom-top <= 20 or abs((top+bottom)/2 - point[1]) > .4 or tip[1] < bottom+.25:
            return
        # Measure above and below the joint, where the closing bar cannot
        # enlarge the cross-section. Both walls must continue vertically.
        bands = [crossing(ink, [tip[0], y], 0) for y in (top-2, top-5, bottom+1, tip[1])]
        if any(b is None for b in bands) or np.ptp(bands, axis=0).max() > .2:
            return
        lo, hi = bands[0]
        if not 3 <= hi-lo <= 20 or abs((lo+hi)/2 - tip[0]) > .1:
            return
        target = np.array([tip[0], point[1]])
        if (not disk_fits(ink, target, radius) or
                not joined_in_ink(ink, target, point + [inward*10, 0], 0)):
            return
        targets.append(target.tolist())
    locked = {int(k) for k in glyph.get('originalPoints', {})}
    for side, target in enumerate(targets):
        if (ends[side, 0] != target[0] and
                (2*bar + side in locked or str(trace[bar][side]).startswith('reviewed'))):
            return
    final = np.array(glyph['strokes'], dtype=float)
    final[bar] = np.ravel(targets)
    if not preserves_contacts(glyph['strokes'], final, glyph['radii']):
        return
    for side, target in enumerate(targets):
        if ends[side, 0] != target[0]:
            glyph['strokes'][bar][2*side] = target[0]
            trace[bar][side] = 'enclosure-upright'


def align_ten_top(glyph, members, trace):
    """Align the start of the descending stroke with the top bar of 天."""
    if len(members) != 4:
        return
    bar, _, stem, _ = members
    host = np.asarray(glyph['strokes'][bar], dtype=float).reshape(2, 2)
    point = np.asarray(glyph['strokes'][stem][:2], dtype=float)
    radius = glyph['radii'][stem][0]
    if (host[0, 1] != host[1, 1] or not host[0, 0]+12 <= point[0] <= host[1, 0]-12
            or not .12 <= abs(point[1]-host[0, 1]) <= radius):
        return
    if (2*stem in {int(k) for k in glyph.get('originalPoints', {})}
            or str(trace[stem][0]).startswith(('reviewed', 'terminal-on', 'square-on'))):
        return
    peers = np.delete(np.reshape(glyph['strokes'], (-1, 2)), 2*stem, axis=0)
    if np.any(np.abs(peers[:, 1]-point[1]) <= .011):
        return
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    ink = InkBoundary([np.asarray(p) for p in pen.paths], find_faces=False)
    # The stem can overlap the bar as a separate contour. Measure both walls
    # beyond the stem, then verify its center and the unbroken T in the ink.
    target = measured_contact(ink, point, radius, host, 1, 1, distances=(10, 12, 14, 16))
    if target is not None and np.all(np.linalg.norm(peers-target, axis=1) > .12):
        glyph['strokes'][stem][1] = float(target[1])
        trace[stem][0] = f'square-on-{bar+1}'


def align_see_base(glyph, members, trace):
    """Measure the bottom band of 見 and align its corners and both leg starts."""
    if len(members) != 7:
        return
    left, right, _, _, bar, sweep, hook = members
    ends = [(left, 1), (right, 1), (bar, 0), (bar, 1), (sweep, 0), (hook, 0)]
    points = np.array([glyph['strokes'][i][2*k:2*k+2] for i, k in ends], dtype=float)
    xs, ys = points.T
    if (np.ptp(ys) == 0 or np.ptp(ys) > 8 or
            max(abs(xs[:2]-xs[2:4])) > 2 or not xs[2]+4 < xs[4] < xs[5] < xs[3]-4):
        return

    from kanji import winding_parts

    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    contours = [np.asarray(p) for p in pen.paths]
    centers = []
    for part in winding_parts(contours):
        # Three counters identify the eye. Measure its separate outline so an
        # overlapping leg cannot masquerade as the lower wall of the bar.
        if len(part) != 4:
            continue
        frame = InkBoundary(part, find_faces=False)
        y = (ys[2]+ys[3])/2
        bands = [crossing(frame, [x, y], 1) for x in np.linspace(xs[4], xs[5], 7)]
        if any(b is None for b in bands) or np.ptp(bands, axis=0).max() > .2:
            continue
        top, bottom = np.mean(bands, axis=0)
        if 4 <= bottom-top <= 18 and abs(frame.hi[:, 1].max()-bottom) < .2:
            centers.append((round(float((top+bottom)/2), 2), bottom))
    if len(centers) != 1:
        return
    y, bottom = centers[0]
    ink = InkBoundary(contours, find_faces=False)
    for x in xs[4:]:
        below = np.array([x, bottom+2])
        leg = crossing(ink, below, 0)
        if (leg is None or not 3 <= leg[1]-leg[0] <= 22 or abs(np.mean(leg)-x) > 2.5
                or not joined_in_ink(ink, np.array([x, y]), below, 1)):
            return
    for (i, k), (x, old_y) in zip(ends, points):
        if old_y == y:
            continue
        radius = glyph['radii'][i][k]
        if (str(trace[i][k]).startswith('reviewed') or abs(old_y-y) > radius+.5
                or not disk_fits(ink, np.array([x, y]), radius, margin=0)):
            return
    for (i, k), old_y in zip(ends, ys):
        if old_y != y:
            glyph['strokes'][i][2*k+1] = y
            trace[i][k] = 'see-base'
