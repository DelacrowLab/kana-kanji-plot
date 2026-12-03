"""Fit component landmarks to visible ink in an unreviewed typeface."""
import numpy as np

from alignment import disk_fits
from containment import RADIUS
from geometry import FRAME
from position_checks import runs
from winding_mask import winding_mask


def folded_arm(mask, target, stem):
    """Follow the arm beside 阝's stem. A median over both branches falls in the gap."""
    first, last = stem
    height = last[1] - first[1]
    if height < 30 or abs(last[0]-first[0]) > .18*height:
        return None
    span = int(np.clip(height*.08, 5, 13))
    lo = max(0, int(first[1]), int(target[1]-26-span))
    hi = min(len(mask), int(last[1]), int(target[1]+26+span)+1)
    centers = np.full(max(0, hi-lo), np.nan)
    for i, y in enumerate(range(lo, hi)):
        x = first[0] + (last[0]-first[0])*(y-first[1])/height
        intervals = runs(mask[y])
        for (left, right), (a, b) in zip(intervals, intervals[1:]):
            if (left-1 <= x <= right and right-left <= .24*height
                    and 2 <= a-right <= .55*height and 2 <= b-a <= .24*height):
                centers[i] = (a+b)/2
                break
    candidates = []
    for i in range(span, len(centers)-span):
        window = centers[i-span:i+span+1]
        if not np.isfinite(window).all() or np.max(abs(np.diff(window))) > 3:
            continue
        rise = min(window[0], window[-1])-centers[i]
        if rise < 2 or centers[i] != window.min():
            continue
        y = lo+i+.5
        point = np.array([centers[i], y])
        if np.linalg.norm(point-target) <= 26:
            candidates.append((rise-.06*np.linalg.norm(point-target), point))
    if not candidates:
        return None
    best = max(candidates, key=lambda v: v[0])[1]
    # Center a flat, rasterized reversal without mixing distinct local minima.
    plateau = [p for _, p in candidates if p[0] == best[0] and abs(p[1]-best[1]) <= 2]
    return np.mean(plateau, axis=0)


def roof_end(mask, left, right, radius, ink):
    """Require a narrow right leg, an exposed bottom, and an uninterrupted route."""
    a, b = np.reshape(right, (2, 2))
    depth = left[3]-left[1]
    if depth < 7 or b[0]-a[0] < 20 or abs(b[1]-a[1]) > min(6, .3*depth):
        return None
    probe = int(a[1]+np.clip(.7*depth, 7, 12))
    if probe >= len(mask):
        return None
    rails = [(lo, hi) for lo, hi in runs(mask[probe]) if 2*radius <= hi-lo <= .35*(b[0]-a[0])
             and lo-1 <= b[0] < hi+1]
    if len(rails) != 1:
        return None
    x = np.mean(rails[0])
    top, bottom = next(s for s in runs(mask[:, int(x)]) if s[0] <= probe < s[1])
    y = bottom-radius-.6
    if (abs(top-a[1]) > max(6, 2*radius) or not max(4, radius) < y-b[1] < 1.8*depth
            or y > left[3]+2*radius or abs(x-b[0]) > max(radius, 2)):
        return None
    xy = np.round([x, y], 2)
    if disk_fits(ink, xy, radius) and np.all(ink.room(np.linspace(b, xy, 12)) > 0):
        return xy
    return None


def diagonal_on_bar(mask, stroke, bar, radius, sign, ink):
    """Trace the narrow 羊 head stroke up to its first wide horizontal band."""
    start, end = np.reshape(stroke, (2, 2))
    x0, y0, x1, y1 = bar
    width = x1-x0
    if width < 20 or abs(y0-y1) > 2 or not x0 < start[0] < x1:
        return None
    bar_y = (y0+y1)/2
    if not 5 < bar_y-start[1] < min(42, .65*width):
        return None
    track = []
    x = start[0]
    for y in range(int(np.ceil(start[1])), min(len(mask), int(bar_y)+3)):
        options = [(l,h) for l,h in runs(mask[y]) if l-1 <= x <= h+1]
        if len(options) != 1:
            return None
        lo, hi = options[0]
        if hi-lo >= .8*width and lo <= x0+radius and hi >= x1-radius:
            break
        next_x = (lo+hi)/2
        if hi-lo > .27*width or (track and abs(next_x-x) > 2.5):
            return None
        track.append((y+.5,next_x))
        x = next_x
    else:
        return None
    if len(track) < 5 or not 0 <= bar_y-y <= max(2.5*radius, 5):
        return None
    samples = np.array(track[-10:])
    slope, intercept = np.polyfit(samples[:,0], samples[:,1], 1)
    if not .12 < sign*slope < 1.65 or abs(slope*samples[:,0]+intercept-samples[:,1]).max() > 1.35:
        return None
    for dy in (0, -.25, .25, -.5, .5):
        y = bar_y+dy
        xy = np.round([slope*y+intercept, y], 2)
        if (x0+radius < xy[0] < x1-radius and np.linalg.norm(xy-end) > 1.5*radius
                and disk_fits(ink, xy, radius, margin=.02)
                and min(ink.room(np.linspace(start, xy, 12))) > 0):
            return xy
    return None


def fit_component_ends(contours, boxes, types, glyph, trace, ink):
    mask = winding_mask(contours, FRAME, 1)
    strokes = glyph['strokes']
    radii = glyph.get('radii', [[RADIUS, RADIUS]] * len(types))

    def apply(i, target):
        if target is None:
            return
        # Reject a new collision with any previously separate marker.
        old = np.array(strokes[i][2:])
        points = np.asarray(strokes).reshape(-1, 2)
        peers = np.arange(len(points)) != 2*i+1
        gap = np.linalg.norm(points-old, axis=1)
        new_gap = np.linalg.norm(points-target, axis=1)
        limit = np.ravel(radii)+radii[i][1]
        if np.any(peers & (gap >= limit) & (new_gap < limit)):
            return
        strokes[i][2:] = target.tolist()
        trace[i][1] = 'component-end'
        glyph.get('originalPoints', {}).pop(2*i+1, None)

    for name, members in boxes:
        if name == '冖' and len(members) == 2:
            left, right = members
            if types[right].startswith(('㇖', '㇕', '㇆')):
                apply(right, roof_end(mask, strokes[left], strokes[right], radii[right][1], ink))
    for name, members in boxes:
        if name != '羊' or len(members) < 3:
            continue
        a, b, bar = members[:3]
        if types[a].startswith('㇔') and types[b].startswith('㇒') and types[bar].startswith('㇐'):
            for i, sign in ((a, 1), (b, -1)):
                apply(i, diagonal_on_bar(mask, strokes[i], strokes[bar], radii[i][1], sign, ink))
