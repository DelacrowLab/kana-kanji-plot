"""Measure the endpoints selected in the kana review on the exported Noto contours."""
from decimal import Decimal, ROUND_HALF_DOWN

import numpy as np
from fontTools.svgLib.path import parse_path

from alignment import crossing, disk_fits
from containment import CLEARANCE, RADIUS, InkBoundary
from geometry import SamplingPen
from marker_size import MARGIN


# One-based stroke number, start/end, and the feature identified in the review.
RULES = {
    character: (stroke, side, feature)
    for characters, stroke, side, feature in (
        ('の', 1, 'start', 'buried-cap'),
        ('るゐ', 1, 'end', 'buried-cap'),
        ('め', 1, 'end', 'exposed-cap'),
        ('タダホボポ', 3, 'end', 'exposed-cap'),
        ('ウゥヴ', 3, 'start', 'upper-left-corner'),
        ('ワヮヷロ', 2, 'start', 'upper-left-corner'),
        ('ユュ', 1, 'end', 'horizontal'),
        ('ヰヸ', 2, 'end', 'horizontal'),
        ('モ', 3, 'start', 'horizontal'),
        ('トド', 2, 'start', 'vertical'),
        ('チヂ', 3, 'start', 'sloping-bar'),
        ('ョ', 1, 'end', 'protruding-stem'),
    )
    for character in characters
}


def band_center(ink, probe, axis):
    span = crossing(ink, probe, axis)
    if span is not None and 1 < span[1] - span[0] <= 22:
        return sum(span) / 2
    return None


def contact_center(ink, contours, glyph, character, feature, point, axis):
    probe = point.copy()
    if feature in ('sloping-bar', 'protruding-stem'):
        # The adjoining stroke can hide one wall. Measure the original component.
        if feature == 'protruding-stem':
            probe[1] -= 3
        bands = [band_center(InkBoundary([part], find_faces=False), probe, axis)
                 for part in contours]
        centers = [value for value in bands if value is not None]
        return centers[0] if len(centers) == 1 else None

    offsets = (14, 16, 18, 20)
    if feature != 'upper-left-corner':
        offsets = (-20, -18, -16, -14, *offsets)
    if character == 'ロ':
        # Its horizontal start can fall just outside the bar. Probe at the
        # height of the adjacent vertical start to identify the intended band.
        probe[1] = glyph['strokes'][0][1]
    samples = []
    for offset in offsets:
        probe[1-axis] = point[1-axis] + offset
        center = band_center(ink, probe, axis)
        if center is not None:
            samples.append((offset, center))
    if len(samples) < 3:
        return None
    positions, centers = np.asarray(samples).T
    if np.all(centers == centers[0]):
        # A flat band needs no regression. At exactly half a hundredth keep
        # the lower reviewed coordinate (e.g. ウ at 84.575 -> 84.57).
        return float(Decimal(str(float(centers[0]))).quantize(Decimal('0.01'), rounding=ROUND_HALF_DOWN))
    slope, intercept = np.polyfit(positions, centers, 1)
    if np.max(abs(centers - (slope * positions + intercept))) <= 1:
        return intercept
    return None


def align_reviewed_kana(character, glyph, audit):
    rule = RULES.get(character)
    if rule is None:
        return
    number, side, feature = rule
    start = 0 if side == 'start' else 2
    stroke = glyph['strokes'][number - 1]
    point = np.array(stroke[start:start+2])
    radius = glyph['radii'][number-1][start//2] if 'radii' in glyph else RADIUS
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    contours = [np.asarray(path) for path in pen.paths]
    ink = InkBoundary(contours, find_faces=(feature == 'exposed-cap'))
    if feature == 'buried-cap':
        # Each reviewed loop has a straight end face buried in the same outline.
        # It disappears when only the outer silhouette is considered.
        eligible = (ink.length >= 6) & (ink.length <= 19)
        centers = (ink.a[eligible] + ink.b[eligible]) / 2
        if not len(centers):
            return
        nearest = np.argmin(np.linalg.norm(centers - point, axis=1))
        target = centers[nearest]
        dx, dy = ink.direction[eligible][nearest]
        normal = np.array([-dy, dx])
        if np.min(ink.room(target + np.array([[-.6], [.6]]) * normal)) <= 0:
            return
    elif feature == 'exposed-cap':
        if not ink.faces:
            return
        centers = np.array([mid + (radius + CLEARANCE + .02) * inward
                            for mid, inward, _, _ in ink.faces])
        target = centers[np.argmin(np.linalg.norm(centers - point, axis=1))]
    else:
        axis = 0 if feature in ('vertical', 'protruding-stem') else 1
        center = contact_center(ink, contours, glyph, character, feature, point, axis)
        if center is None:
            return
        target = point.copy()
        target[axis] = center
    target = np.round(target, 2)
    if np.linalg.norm(target - point) > 13 or not disk_fits(ink, target, radius, margin=MARGIN):
        return
    stroke[start:start+2] = target.tolist()
    audit[number-1][side + '_alignment'] = {
        'feature': feature, 'before': point.tolist(), 'after': target.tolist()}
