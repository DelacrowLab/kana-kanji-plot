"""Fit the six strokes above the enclosure in a ten-stroke 鬯 component."""
import numpy as np
from fontTools.svgLib.path import parse_path

from containment import InkBoundary
from geometry import SamplingPen
from marker_size import MARGIN


def cap_samples(contour, direction):
    """Measure available disk clearance on the individual stroke, including its caps."""
    low, high = contour.min(axis=0), contour.max(axis=0)
    axes = [np.arange(a, b + .04, .07) for a, b in zip(low, high)]
    grid = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
    boundary = InkBoundary([contour], find_faces=False)
    clearance = np.concatenate([boundary.room(grid[i:i+256]) for i in range(0, len(grid), 256)])
    return grid, clearance, grid @ direction, boundary


def cap_pair(samples, radius):
    grid, clearance, positions, boundary = samples
    safe = clearance >= radius + MARGIN + .015
    if not np.any(safe):
        return None
    ends = []
    for cap in (positions[safe].min(), positions[safe].max()):
        band = safe & (np.abs(positions - cap) < .20)
        ends.append(np.round(grid[band].mean(axis=0), 2))
    if np.linalg.norm(ends[1] - ends[0]) < 2 * radius + .15:
        return None
    if np.min(boundary.room(np.array(ends))) < radius + MARGIN:
        return None
    return np.concatenate(ends).tolist()


def fit_enclosed_dots(glyph, commands, members, groups, trace):
    if len(members) != 10:
        return
    strokes = members[:6]  # Crossing diagonals, then the top, left, right and bottom dots.
    samples = []
    owners = set()
    for i in strokes:
        endpoints = np.array(glyph['strokes'][i]).reshape(2, 2)
        matches = []
        for owner, part in enumerate(groups):
            contour = part[0]
            if (len(part) == 1 and np.all(endpoints >= contour.min(axis=0))
                    and np.all(endpoints <= contour.max(axis=0))
                    and np.all(InkBoundary(part, find_faces=False).room(endpoints) > 0)):
                matches.append(owner)
        if len(matches) != 1 or matches[0] in owners:
            return
        owner = matches[0]
        owners.add(owner)
        contour = groups[owner][0]
        pen = SamplingPen()
        parse_path(commands[i], pen)
        reference = np.subtract(pen.paths[0][-1], pen.paths[0][0])
        direction = endpoints[1] - endpoints[0]
        length = np.linalg.norm(direction)
        if length == 0 or reference @ direction < .8 * np.linalg.norm(reference) * length:
            return
        samples.append(cap_samples(contour, direction / length))
    # Keep the largest common radius (to .01) for which both ends of each
    # short stroke remain distinct. Other strokes retain their coordinates.
    initial = round(glyph['radii'][strokes[0]][0] * 100)
    for hundredths in range(initial, int(.8 * initial) - 1, -1):
        radius = hundredths / 100
        pairs = [cap_pair(sample, radius) for sample in samples]
        if all(pair is not None for pair in pairs):
            for i, pair in zip(strokes, pairs):
                glyph['strokes'][i] = pair
                trace[i][:2] = ['stroke-cap', 'stroke-cap']
            glyph['radii'] = [[radius, radius] for _ in glyph['strokes']]
            return
