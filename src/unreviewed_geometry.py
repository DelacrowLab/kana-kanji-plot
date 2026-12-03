"""Conservative second fits for ambiguous bars and exposed right-falling tips."""
import numpy as np
from scipy.ndimage import map_coordinates

from alignment import disk_fits
from geometry import resample, unit
from winding_mask import winding_mask


def bands(flags):
    return np.flatnonzero(np.diff(np.r_[False, flags, False])).reshape(-1, 2)


def separate_lower_bar(paths, strokes, pair, radii, mask, ink):
    """Resolve a duplicated closing bar or the wider crossbar immediately below it."""
    upper, lower = (i - 1 for i in pair)
    if lower != upper + 1 or strokes[upper] != strokes[lower]:
        return None
    x0, y0, x1, y1 = strokes[upper]
    a, b = (path[[0, -1]] for path in (paths[upper], paths[lower]))
    gap = np.mean(b[:, 1] - a[:, 1])
    width = a[1, 0] - a[0, 0]
    if (width < 12 or x1-x0 < 12 or abs(y1-y0) > 1 or gap < 6):
        return None
    # Require continuous ink across the central span and a clear gap on both sides.
    lo, hi = np.rint([x0+.2*(x1-x0), x1-.2*(x1-x0)]).astype(int)
    rows = bands(np.all(mask[:, lo:hi+1], axis=1))
    for current, following in zip(rows, rows[1:]):
        if not current[0] <= y0 < current[1]:
            continue
        y = np.mean(following)
        if not .55*gap <= y-y0 <= 1.55*gap or following[1]-following[0] > 1.5*(current[1]-current[0]):
            return None
        # Use the median edges across the middle half of the band. Nearby components
        # can join a bar at one edge of a raster row.
        def span(row):
            return next((edge for edge in bands(mask[int(row)]) if edge[0] <= lo and hi < edge[1]), None)
        old = span(y0)
        spans = [span(v) for v in np.linspace(following[0], following[1]-1, 5)[1:-1]]
        if old is None or any(s is None for s in spans):
            return None
        if np.max(abs(b[:, 0]-a[:, 0])) < .15*width:
            # An inner bar and the bottom of a rectangular frame have the same
            # width. Move its two descending side ends with the closing bar only
            # when the reference and the visible ends of both walls agree.
            changes = {lower: [x0, y, x1, y]}
            bottom = int(following[1])
            if bottom >= mask.shape[0]:
                return None
            for side, x in enumerate((x0, x1)):
                column = mask[:, int(x)]
                if not column[int(y0):bottom].all() or column[bottom]:
                    return None
                matches = [i for i in range(upper) if strokes[i][2:] == [x, y0]
                           and paths[i][-1, 1]-paths[i][0, 1] > gap
                           and np.linalg.norm(paths[i][-1]-b[side]) < .5*gap]
                if len(matches) != 1 or matches[0] in changes:
                    return None
                i = matches[0]
                changes[i] = [*strokes[i][:2], x, y]
            return changes
        if min(a[0, 0]-b[0, 0], b[1, 0]-a[1, 0]) < .15*width:
            return None
        # Take the intersection: a neighboring radical may touch one corner.
        left, right = max(s[0] for s in spans), min(s[1] for s in spans)
        if min(old[0]-left, right-old[1]) < 2:
            return None
        ends = [[left+radii[0]+.5, y], [right-radii[1]-.5, y]]
        if all(disk_fits(ink, np.asarray(p), r) for p, r in zip(ends, radii)):
            return {lower: np.ravel(ends).tolist()}
    return None


def cross_section(start, end, direction):
    a, b = start @ direction, end @ direction
    cut = (a > 0) != (b > 0)
    edges = (end-start)[cut]
    normal = np.array([-direction[1], direction[0]])
    offsets = (start[cut] + edges*(a[cut]/(a-b)[cut])[:, None]) @ normal
    left, right = np.flatnonzero(offsets < 0), np.flatnonzero(offsets >= 0)
    if not len(left) or not len(right):
        return None
    sides = [left[offsets[left].argmax()], right[offsets[right].argmin()]]
    slopes = abs(edges[sides] @ direction)/np.linalg.norm(edges[sides], axis=1)
    return offsets[sides], slopes.min()


def raster_matches(contours, point, normal, sides):
    origin = np.floor(point)-16
    local = [c-origin for c in contours if np.all(c.max(0) >= origin) and np.all(c.min(0) <= origin+32)]
    offsets = np.linspace(-14, 14, 701)
    for scale in (8, 16):
        mask = winding_mask(local, 32*scale, scale).astype(float)
        coords = (point+offsets[:, None]*normal-origin)*scale-.5
        inside = map_coordinates(mask, coords[:, ::-1].T, order=1, mode='constant') >= .5
        if not inside[350]:
            return False
        cuts = np.flatnonzero(inside[1:] != inside[:-1])
        walls = (offsets[cuts]+offsets[cuts+1])/2
        neg, pos = walls[walls < 0], walls[walls >= 0]
        if not len(neg) or not len(pos) or max(abs(sides-[neg[-1], pos[0]])) > .23:
            return False
    return True


def tip_section(point, radius, path, wall, contours):
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    if length < 5*radius or np.linalg.norm(point-path[-1]) > max(4*radius, .16*length):
        return None
    direction = unit(np.diff(resample(path[::-1], np.array([.6, 3])*radius/length), axis=0)[0])
    reference = direction.copy()
    stations = np.array([.4, .85, 1.3, 1.75, 2.2])*radius
    a, b = wall[:-1]-point, wall[1:]-point
    for iteration in range(3):
        normal = np.array([-direction[1], direction[0]])
        slices = [cross_section(a-s*direction, b-s*direction, direction) for s in stations]
        if any(pair is None or pair[1] < .72 for pair in slices):
            return None
        sides = np.array([pair[0] for pair in slices])
        widths, centers = np.ptp(sides, axis=1), sides.mean(axis=1)
        if min(widths) < 1.65*radius or max(widths) > 5*radius or np.ptp(widths) > .42*np.median(widths):
            return None
        slope, offset = np.polyfit(stations, centers, 1)
        if iteration < 2:
            direction = unit(direction+slope*normal)
            if direction @ reference < .83:
                return None
    cap = cross_section(a, b, normal)
    if (max(abs(centers-(slope*stations+offset))) > .22 or cap is None
            or not .4*radius <= cap[0][1] <= 2.8*radius):
        return None
    for distance in (-.1*radius, .12*radius, 0):
        section = cross_section(a-distance*direction, b-distance*direction, direction)
        if section is None or section[1] < .73 or abs(section[0].mean()-offset-slope*distance) > .32:
            return None
    sides = section[0]
    if max(abs(sides)) > 12 or not raster_matches(contours, point, normal, sides):
        return None
    return direction, normal, sides.mean()


def center_falling_tip(point, radius, path, parts, contours, ink, peers, peer_radii):
    owners = [(wall, part) for wall, lo, hi, part in parts
              if np.all((point >= lo) & (point <= hi)) and part.room(point[None])[0] > .03]
    if len(owners) != 1 or np.any(abs(peers-point) < .011):
        return None
    wall, owner = owners[0]
    section = tip_section(point, radius, path, wall, contours)
    if section is None or abs(section[2]) <= .50:
        return None
    direction, normal, _ = section
    for step in np.arange(0, .75*radius+.0001, .05):
        cut = point+step*direction
        walls = cross_section(wall[:-1]-cut, wall[1:]-cut, direction)
        if walls is None or walls[1] < .73:
            break
        target = np.round(cut+normal*walls[0].mean(), 2)
        if (not disk_fits(ink, target, radius) or not disk_fits(owner, target, radius)
                or np.any(np.linalg.norm(peers-target, axis=1) < radius+peer_radii+.1)):
            continue
        after = tip_section(target, radius, path, wall, contours)
        if after is not None and abs(after[2]) <= .30:
            return target
    return None
