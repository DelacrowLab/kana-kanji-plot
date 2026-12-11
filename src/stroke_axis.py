"""Center exposed oblique stroke endpoints across their width in a 240-unit frame."""
import hashlib
import json
from functools import lru_cache

import numpy as np
from fontTools.svgLib.path import parse_path

from scipy import ndimage

from alignment import disk_fits
from component_review import SOURCE as COMPONENT_REVIEW
from containment import InkBoundary, RADIUS
from dot_caps import fit_dot_caps, fit_local_caps
from falling_depth import advance_exposed_ends
from geometry import SamplingPen, fit_reference, polygon_area, resample, unit
from winding_mask import winding_mask
from rei_component import align_rei


@lru_cache(maxsize=1)
def component_records():
    return json.loads(COMPONENT_REVIEW.read_text('utf8'))


@lru_cache(maxsize=None)
def measured_endpoints(filename):
    return json.loads(COMPONENT_REVIEW.with_name(filename).read_text('utf8'))


def apply_calibrated_points(record, glyph, ink, trace, *, members=None, expected_radius=None):
    if not record or record['outline'] != hashlib.sha256(glyph['outline'].encode()).hexdigest():
        return
    adjusted = record.get('adjustedRadius')
    if adjusted is not None:
        radii = np.asarray(glyph.get('radii', [[RADIUS, RADIUS]] * len(glyph['strokes'])))
        if (members is not None or expected_radius is None or not 0 < adjusted < expected_radius
                or not (np.all(radii == expected_radius) or np.all(radii == adjusted))):
            return
    updates = []
    for n, side, before, after in record['points']:
        i, j = n-1, 2*side
        if members is not None and i not in members:
            continue
        current = glyph['strokes'][i][j:j+2]
        if current == after:
            continue
        radius = glyph['radii'][i][side] if 'radii' in glyph else RADIUS
        if adjusted is None and expected_radius is not None and radius != expected_radius:
            return
        if current != before or not disk_fits(ink, np.array(after), adjusted or radius, margin=0):
            return
        updates.append((i, side, after))
    if adjusted is not None:
        glyph['radii'] = [[adjusted, adjusted] for _ in glyph['strokes']]
    for i, side, after in updates:
        glyph['strokes'][i][2*side:2*side+2] = list(after)
        if trace is not None:
            trace[i][side] = 'component-end'
        glyph.get('originalPoints', {}).pop(2*i+side, None)


@lru_cache(maxsize=1)
def axis_records():
    return json.loads(COMPONENT_REVIEW.with_name('axis-reviewed.json').read_text('utf8'))


@lru_cache(maxsize=1)
def falling_end_records():
    return json.loads(COMPONENT_REVIEW.with_name('right-falling-ends.json').read_text('utf8'))


def normal(direction):
    return np.array([-direction[1], direction[0]])


def projected_center(wall, point, direction, radius):
    """Extrapolate five normal-section midpoints to the tip's original station."""
    starts, ends = wall[:-1] - point, wall[1:] - point
    edges = ends - starts
    left, right = starts @ normal(direction), ends @ normal(direction)
    cut = (left > 0) != (right > 0)
    hits = (starts[cut] - edges[cut] * (left[cut] / (right[cut] - left[cut]))[:, None]) @ direction
    if len(hits) != 2 or not -2.3 * radius <= hits.min() <= -.1 or hits.max() < 3 * radius:
        return None

    original = direction
    stations = radius * np.array([1.6, 2.25, 2.9, 3.55, 4.2])
    for iteration in range(3):
        across = normal(direction)
        a, b = starts @ direction, ends @ direction
        sections = []
        for station in stations:
            cut = (a > station) != (b > station)
            if cut.sum() != 2 or min(abs(unit(e) @ direction) for e in edges[cut]) < .72:
                return None
            hits = starts[cut] + edges[cut] * ((station-a[cut]) / (b[cut]-a[cut]))[:, None]
            offsets = np.sort(hits @ across)
            if not offsets[0] < 0 < offsets[1]:
                return None
            sections.append(offsets)
        centers = np.mean(sections, axis=1)
        widths = np.ptp(sections, axis=1)
        width = np.median(widths)
        if not 1.6*radius <= width <= 4.5*radius or np.ptp(widths) > .35*width:
            return None
        curve = np.polyfit(stations, centers, 2)
        if np.max(abs(np.polyval(curve, stations) - centers)) > .25:
            return None
        if iteration < 2:
            direction = unit(direction + curve[1]*across)
            if direction @ original < .82:
                return None
    # Dropping the innermost section must leave the extrapolated tip stable.
    alternate = np.polyfit(stations[:-1], centers[:-1], 2)
    if abs(curve[1]) > .13 or abs(alternate[-1] - curve[-1]) > .28 or abs(curve[-1]) > min(radius, .33*width):
        return None
    return np.round(point + across*curve[-1], 2), direction, width


def raster_errors(contours, point, target, direction, radius, width):
    """Measure side-wall imbalance independently on the rasterized union."""
    origin = np.floor(point) - 16
    scale = 8
    mask = winding_mask([c-origin for c in contours], 32*scale, scale)
    grad_y, grad_x = np.gradient(ndimage.gaussian_filter(mask.astype(float), scale*.65))
    yy, xx = np.nonzero(mask ^ ndimage.binary_erosion(mask))
    coords = origin + (np.column_stack([xx, yy]) + .5)/scale
    gradients = np.column_stack([grad_x[yy, xx], grad_y[yy, xx]])
    gradients /= np.maximum(1e-9, np.linalg.norm(gradients, axis=1)[:, None])
    offsets = coords - point
    across = normal(direction)
    estimates = []
    for cutoff in (.78, .88):
        sides = []
        for sign in (-1, 1):
            valid = ((offsets @ across * sign > 0) & (gradients @ across * sign < -cutoff)
                     & (abs(offsets @ direction) < .72*radius))
            edges = coords[valid]
            if not len(edges):
                return None
            distances = np.linalg.norm(edges-point, axis=1)
            nearest = edges[np.argmin(distances)]
            if abs((nearest-point) @ direction) > .55*radius or distances.min() > width:
                return None
            ray = np.floor((np.linspace(point, nearest, 15)-origin)*scale).astype(int)
            if not np.all(mask[ray[:, 1], ray[:, 0]]):
                return None
            sides.append([distances.min(), np.linalg.norm(edges-target, axis=1).min()])
        if not .60*width <= sum(side[0] for side in sides) <= 1.4*width:
            return None
        estimates.append(abs(np.diff(sides, axis=0)[0])/2)
    if np.max(abs(estimates[0]-estimates[1])) > .25:
        return None
    return estimates[1].round(3)


def center_stroke_axes(glyph, commands, trace=None, *, locked=(), reviewed_character=None, character=None, groups=None, kana=False):
    """Fit all endpoints from one snapshot.

    Both entry points can match an outline-specific axis review. The catalog
    also supplies reviewed_character to protect its separate component repairs.
    """
    points = np.asarray(glyph['strokes'], dtype=float).reshape(-1, 2)
    radii = np.asarray(glyph.get('radii', np.full(len(points), RADIUS))).ravel()
    protected = set(locked) | {int(k) for k in glyph.get('originalPoints', {})}
    record = component_records().get(reviewed_character) if reviewed_character else None
    key = reviewed_character or character
    axis = axis_records().get(key)
    ends = falling_end_records().get(key)
    digest = hashlib.sha256(glyph['outline'].encode()).hexdigest() if record or axis or ends else None
    if record and record['outline'] == digest:
        protected.update(2*(s-1)+side for s, side, *_ in record['points'])
    # Match the actual exported outline, including its coordinate rounding.
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    contours = [np.asarray(path) for path in pen.paths]
    paths = fit_reference(commands, contours)
    full = InkBoundary(contours, find_faces=False)
    parts = [(wall, wall.min(0), wall.max(0), InkBoundary([wall], find_faces=False))
             for wall in contours if polygon_area(wall) > 0]
    proposals = {}
    for index, (point, radius) in enumerate(zip(points, radii)):
        stroke, side = divmod(index, 2)
        if index in protected or (trace is not None and trace[stroke][side] not in ('face', 'tip', 'projected')):
            continue
        peers = np.delete(points, index, axis=0)
        if np.any(abs(peers-point) < .011) or np.any(np.linalg.norm(peers-point, axis=1) < 2*radius+.5):
            continue
        path = paths[stroke][::-1] if side else paths[stroke]
        length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        if length < 5*radius or np.linalg.norm(point-path[0]) > 3*radius:
            continue
        samples = resample(path, np.array([.5, 1.8, 3.8])*radius/length)
        direction = unit(samples[2]-samples[0])
        if min(abs(direction)) < .17 or unit(samples[2]-samples[1]) @ unit(samples[1]-samples[0]) < .8:
            continue
        owners = [(wall, ink) for wall, lo, hi, ink in parts
                  if np.all((lo <= point) & (point <= hi)) and ink.room(point[None])[0] > .05]
        if len(owners) != 1:
            continue
        wall, owner = owners[0]
        candidate = projected_center(wall, point, direction, radius)
        if candidate is None:
            continue
        target, direction, width = candidate
        if (np.linalg.norm(target-point) < .5 or owner.room(target[None])[0] <= 0
                or np.any(np.linalg.norm(peers-target, axis=1) < 2*radius+.5)
                or not disk_fits(full, target, radius)):
            continue
        errors = raster_errors(contours, point, target, direction, radius, width)
        if errors is not None and errors[0]-errors[1] > .15 and errors[1] <= .30:
            proposals[index] = target

    # A reviewed position may refer to the output of the general axis fit.
    # Resolve both against the same snapshot before checking for overlaps.
    reviews = [axis] if axis and axis['outline'] == digest else []
    if ends and ends['outline'] == digest:
        reviews.extend(ends['points'])
    reviewed_indices = set()
    for review in reviews:
        stroke, side = review['stroke']-1, review['side']
        index = 2*stroke + side
        if stroke >= len(commands) or index in protected or radii[index] != review['radius']:
            continue
        if trace is not None and trace[stroke][side] not in ('face', 'tip', 'projected', 'reviewed-axis'):
            continue
        point = points[index].tolist()
        before, after = review['before'], review['after']
        if point == after:
            proposals.pop(index, None)
        elif point == before or (index in proposals and proposals[index].tolist() == before):
            proposals.pop(index, None)
            target = np.asarray(after)
            if disk_fits(full, target, radii[index]):
                proposals[index] = target
                reviewed_indices.add(index)

    # Independent proposals may approach one another. Reject both if their
    # simultaneous application would introduce a new overlap.
    final = points.copy()
    for i, target in proposals.items():
        final[i] = target
    for i, target in proposals.items():
        was_separate = np.linalg.norm(points-points[i], axis=1) >= radii+radii[i]
        if np.any(was_separate & (np.linalg.norm(final-target, axis=1) < radii+radii[i])):
            continue
        stroke, side = divmod(i, 2)
        glyph['strokes'][stroke][2*side:2*side+2] = target.tolist()
        if trace is not None:
            trace[stroke][side] = 'reviewed-axis' if i in reviewed_indices else 'stroke-axis'
    if groups is not None or kana:
        groups = groups or ()
        falling = next((ids for name, ids in groups if name == 'falling-ends'), ())
        depth_locks = protected | {2*(r['stroke']-1)+r['side'] for r in reviews}
        component = component_records().get(key)
        if component and component['outline'] == hashlib.sha256(glyph['outline'].encode()).hexdigest():
            depth_locks.update(2*(n-1)+side for n, side, *_ in component['points'])
        if not kana:
            advance_exposed_ends(glyph, falling, depth_locks, paths, contours, parts, full, radii, trace, commands, groups)
        for name, strokes in groups:
            if name in ('four-dots', 'diagonal'):
                roofs = [ids for label, ids in groups if label == '冖']
                current_radii = np.asarray(glyph.get('radii', radii)).ravel()
                fit_dot_caps(glyph, strokes, depth_locks, paths, parts, full, current_radii, trace, commands, roofs,
                             diagonal=name == 'diagonal')
        current_radii = np.asarray(glyph.get('radii', radii)).ravel()
        roofs = [ids for name, ids in groups if name == '冖']
        fit_local_caps(glyph, depth_locks, paths, parts, full, current_radii, trace, commands, roofs,
                       resize=not any(name == 'four-dots' for name, _ in groups)
                       and not any('reviewed' in row[:2] for row in (trace or [])))
        # These endpoint positions were measured after the geometric corrections.
        for filename in ('junction-starts.json', 'matsuri-ends.json'):
            record = measured_endpoints(filename).get(key)
            if record and not any(2*(n-1)+side in depth_locks for n, side, *_ in record['points']):
                apply_calibrated_points(record, glyph, full, trace, expected_radius=record['radius'])
        if component and 'initialRadius' in component:
            apply_calibrated_points(component, glyph, full, trace, expected_radius=component['initialRadius'])
        for filename in ('hook-tips.json', 'branch-reviewed.json', 'exposed-cap-reviewed.json', 'child-joins.json',
                         'hoko-reviewed.json', 'component-joins-reviewed.json'):
            record = measured_endpoints(filename).get(key)
            if record:
                apply_calibrated_points(record, glyph, full, trace, expected_radius=record['expectedRadius'])
        for filename in ('koromo-reviewed.json', 'related-component-joins.json'):
            record = measured_endpoints(filename).get(key)
            if record:
                # The CLI and the catalog can start from different fitted coordinates.
                apply_calibrated_points(record, glyph, full, trace, expected_radius=record['expectedRadius'])
                alternate = record.get('alternateFit')
                if alternate:
                    apply_calibrated_points({**record, **alternate}, glyph, full, trace,
                                            expected_radius=alternate['expectedRadius'])
        if reviewed_character:
            align_rei(glyph, groups, contours, full, trace)
