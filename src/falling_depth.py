"""Place a recessed falling endpoint near its exposed end face, on the stroke axis."""
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from alignment import disk_fits
from geometry import resample, unit
from winding_mask import winding_mask


def falling_caps(wall):
    # A rounded or bevelled face may comprise many short segments between corners.
    vertices = wall[:-1]
    vertices = vertices[np.any(vertices != np.roll(vertices, 1, axis=0), axis=1)]
    edges = np.roll(vertices, -1, axis=0) - vertices
    tangents = edges / np.linalg.norm(edges, axis=1)[:, None]
    corners = np.flatnonzero(np.sum(tangents * np.roll(tangents, 1, axis=0), axis=1) < .82)
    for first, last in zip(corners, np.roll(corners, -1)):
        arc = (vertices[first:last+1] if first < last
               else np.vstack((vertices[first:], vertices[:last+1])))
        chord = arc[-1] - arc[0]
        width = np.linalg.norm(chord)
        if not 5 < width < 24:
            continue
        across = chord / width
        inward = np.array([-across[1], across[0]])
        sides = np.array([-tangents[first-1], tangents[last]]) @ inward
        if sides.mean() < 0:
            inward = -inward
            sides = -sides
        if (min(sides) < .60 or max(inward) > -.14
                or np.ptp((arc-arc[0]) @ inward) > .19*width
                or np.linalg.norm(np.diff(arc, axis=0), axis=1).sum() > 1.11*width):
            continue
        yield arc, (arc[0]+arc[-1])/2, across, inward, width


def measure_cap(cap, owner, point, radius):
    arc, middle, across, inward, width = cap
    depth = (point-middle) @ inward
    if (not 1.70*radius <= width <= 5.5*radius or not .25*radius <= depth <= min(27, 5.25*radius)
            or abs((point-middle) @ across) > .54*width or np.linalg.norm(point-middle) > 25):
        return None
    edges = np.diff(arc, axis=0)
    fractions = np.clip(np.sum((point-arc[:-1])*edges, axis=1)/np.sum(edges*edges, axis=1), 0, 1)
    if np.linalg.norm(point-arc[:-1]-fractions[:, None]*edges, axis=1).min() < radius+2:
        return None

    # Six sections inside the end face define a local quadratic centerline.
    starts = (owner.a-middle) @ inward
    ends = (owner.b-middle) @ inward
    offsets = (owner.a-middle) @ across
    slopes = owner.v @ across
    levels = radius*np.array([.8, 1.25, 1.75, 2.25, 2.8, 3.3])
    if abs(depth-levels.mean()) > levels[-1]+3:
        return None
    sections = []
    for level in levels:
        cut = (starts > level) != (ends > level)
        hits = offsets[cut] + (level-starts[cut])/(ends[cut]-starts[cut])*slopes[cut]
        left, right = hits[hits < 0], hits[hits > 0]
        if not len(left) or not len(right):
            return None
        sections.append((left.max(), right.min()))
    widths = np.ptp(sections, axis=1)
    if widths.min() <= .67*width or widths.max() >= 1.38*width or np.ptp(widths) > .28*width:
        return None
    centers = np.mean(sections, axis=1)
    curve = np.polyfit(levels, centers, 2)
    alternate = np.polyfit(levels[1:], centers[1:], 2)
    if (abs(curve[0]) > .025 or max(abs(np.polyval(curve, levels)-centers)) > .15
            or max(abs(np.polyval(curve-alternate, [radius, depth]))) > .35):
        return None
    drift = abs((point-middle) @ across - np.polyval(curve, depth))
    if drift / np.hypot(1, curve[1]+2*curve[0]*depth) > 1.0:
        return None
    depths = np.arange(.35*radius, 2.6*radius, .025)
    line = middle + depths[:, None]*inward + np.polyval(curve, depths)[:, None]*across
    fits = np.flatnonzero(owner.room(line) >= radius+.24)
    if not len(fits) or depth-depths[fits[0]] < 2:
        return None
    return np.round(line[fits[0]], 2)


def sweep_clear(contours, start, target, radius):
    scale = 12
    origin = np.floor(np.minimum(start, target))-12
    size = int(np.ceil(max(np.maximum(start, target)-origin)+14))*scale
    mask = winding_mask([wall-origin for wall in contours], size, scale)
    distances = distance_transform_edt(mask) / scale
    locations = ((np.linspace(start, target, 25)-origin)*scale-.5).T
    return map_coordinates(distances, locations[::-1], order=1).min() >= radius+.08


def advance_falling_ends(glyph, indices, protected, paths, contours, parts, ink, radii, trace):
    points = np.asarray(glyph['strokes'], dtype=float).reshape(-1, 2)
    cap_cache = {}
    for stroke in indices:
        index = 2*stroke+1
        if index in protected or (trace is not None and trace[stroke][1] not in ('tip', 'stroke-axis', 'face', 'projected')):
            continue
        point, radius = points[index], radii[index]
        owners = [(wall, owner) for wall, lo, hi, owner in parts
                  if np.all(lo <= point) and np.all(point <= hi) and owner.room(point[None])[0] > .05]
        if len(owners) != 1:
            continue
        wall, owner = owners[0]
        if owner not in cap_cache:
            cap_cache[owner] = list(falling_caps(wall))
        targets = []
        for cap in cap_cache[owner]:
            target = measure_cap(cap, owner, point, radius)
            if target is None:
                continue
            arc, _, _, inward, width = cap
            samples = arc[0] + np.array([.22, .5, .78])[:, None]*(arc[-1]-arc[0])
            if np.any(ink.room(samples-(width*.19+.5)*inward) >= 0):
                continue
            if disk_fits(ink, target, radius, margin=.22):
                targets.append(target)
        if len(targets) != 1:
            continue
        target = targets[0]
        path = paths[stroke]
        length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        near = resample(path, np.array([max(0, 1-12/max(.01, length))]))[0]
        if (unit(target-point) @ unit(path[-1]-near) < .83 or np.linalg.norm(target-path[-1]) > 15
                or not sweep_clear(contours, point, target, radius)):
            continue
        others = np.arange(len(points)) != index
        if (np.any(np.linalg.norm(points[others]-point, axis=1) < .05)
                or np.any(np.linalg.norm(points[others]-target, axis=1) < radius+radii[others]+.10)):
            continue
        glyph['strokes'][stroke][2:] = target.tolist()
        points[index] = target
        if trace is not None:
            trace[stroke][1] = 'falling-cap'
