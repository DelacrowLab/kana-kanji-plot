"""Locate the exposed, slanted cut at the end of a printed upward hook."""
from collections import defaultdict

import numpy as np
from fontTools.svgLib.path import parse_path

from containment import InkBoundary
from geometry import SamplingPen, polygon_area
from marker_size import MARGIN

HOOK_TYPES = ('㇟', '㇄', '㇈', '㇂', '㇃')
MIN_MOVE = 3.0  # Tolerance in the 240-unit font frame.


def upward_faces(contour):
    # In the positive outer contour the inner wall rises, the cut goes
    # right and down, then the outer wall goes back down towards the bend.
    points = contour[np.linalg.norm(contour - np.roll(contour, 1, axis=0), axis=1) > 1e-5]
    if len(points) < 4:
        return
    edges = np.roll(points, -1, axis=0) - points
    edges /= np.linalg.norm(edges, axis=1)[:, None]
    previous = np.roll(edges, 1, axis=0)
    corners = np.flatnonzero((previous * edges).sum(axis=1) < 0.83)
    for first, last in zip(corners, np.roll(corners, -1)):
        left, right = points[first], points[last]
        width, drop = right - left
        if not (4.5 <= width <= 23 and 0.12 * width <= drop <= 1.15 * width):
            continue
        if previous[first, 1] >= -0.72 or edges[last, 1] <= 0.68:
            continue
        face = (
            points[first : last + 1] if last > first else np.vstack((points[first:], points[: last + 1]))
        )
        if np.any(np.diff(face[:, 0]) < -0.03):
            continue
        deviation = (face[:, 0] - left[0]) * drop / width - (face[:, 1] - left[1])
        if max(abs(deviation)) <= 0.22 * width:
            yield left, right


def section(contour, x, y):
    """Return the horizontal ink interval containing x at the given height."""
    following = np.roll(contour, -1, axis=0)
    hit = (contour[:, 1] > y) != (following[:, 1] > y)
    a, b = contour[hit], following[hit]
    cuts = np.sort(a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1]))
    for left, right in cuts.reshape(-1, 2):
        if left <= x <= right:
            return left, right
    return None


def fit_hook_disk(contour, ink, left, right, radius):
    x, y = (left + right) / 2
    width = right[0] - left[0]
    if ink.room(np.array([[x, y - 2.7]]))[0] >= 0:
        return None
    stem = section(contour, x, max(left[1], right[1]) + max(2, radius * 0.8))
    if stem is None or not 0.65 * width < stem[1] - stem[0] < 1.8 * width:
        return None
    samples = []
    for height in np.arange(
        y + min(radius, width / 2) * 0.8, y + min(radius, width / 2) * 1.55 + 0.45, 0.12
    ):
        interval = section(contour, x, height)
        if interval and 0.6 * width < interval[1] - interval[0] < 1.55 * width:
            samples.append([sum(interval) / 2, height])
    if not samples:
        return None
    centers = np.round(samples, 2)
    clearance = ink.room(centers) - MARGIN - 0.015
    # Use the original radius whenever it fits near the tip. For narrow
    # hooks retain a small clearance when rounding the reduced radius.
    fitted = radius if max(clearance) >= radius else np.floor((max(clearance) - 0.035) * 100) / 100
    if fitted < min(radius, 2.1):
        return None
    return centers[np.flatnonzero(clearance >= fitted)[0]], float(fitted)


def measure_hooks(glyph, strokes, contours=None):
    if not strokes:
        return {}
    if contours is None:
        pen = SamplingPen()
        parse_path(glyph['outline'], pen)
        contours = [np.asarray(path) for path in pen.paths]
    points = np.asarray(glyph['strokes']).reshape(-1, 2, 2)
    ink = None
    candidates = defaultdict(list)
    for contour in contours:
        if polygon_area(contour) <= 0:
            continue
        for left, right in upward_faces(contour):
            width = right[0] - left[0]
            if max(contour[:, 0]) - right[0] > max(12, width * 1.3):
                continue
            x, y = (left + right) / 2
            for n in strokes:
                start, end = points[n]
                if x < start[0] + 3 or abs(end[0] - x) > max(26, width * 2.4):
                    continue
                if not y - 7 < end[1] < y + max(45, width * 3.5):
                    continue
                if section(contour, *start) is None and section(contour, *end) is None:
                    continue
                if ink is None:
                    ink = InkBoundary(contours, find_faces=False)
                result = fit_hook_disk(contour, ink, left, right, glyph['radii'][n][1])
                if result is None:
                    continue
                target, _ = result
                # A free tip already claimed by another endpoint is ambiguous.
                other_points = np.delete(points.reshape(-1, 2), 2 * n + 1, axis=0)
                if np.min(np.linalg.norm(other_points - target, axis=1)) >= MIN_MOVE:
                    candidates[n].append(result)
    return {n: values[0] for n, values in candidates.items() if len(values) == 1}


def misplaced_hooks(glyph, strokes):
    return {
        n: (point, radius)
        for n, (point, radius) in measure_hooks(glyph, strokes).items()
        if np.linalg.norm(point - glyph['strokes'][n][2:]) >= MIN_MOVE
    }


def align_upward_hooks(glyph, strokes, trace):
    changes = misplaced_hooks(glyph, strokes)
    if not changes:
        return
    radius = min(r for _, r in changes.values())
    if radius < glyph['radii'][0][0]:
        glyph['radii'] = [[radius, radius] for _ in glyph['strokes']]
    for n, (point, _) in changes.items():
        glyph['strokes'][n][2:] = point.tolist()
        trace[n][1] = 'upward-hook'
        original = glyph.get('originalPoints', {})
        for key in (2 * n + 1, str(2 * n + 1)):
            original.pop(key, None)
    if not glyph.get('originalPoints'):
        glyph.pop('originalPoints', None)
