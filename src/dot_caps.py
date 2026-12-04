"""Fit four-dot components and isolated diagonal strokes to their exposed end faces."""
import numpy as np

from alignment import disk_fits, preserves_contacts
from falling_depth import exposed_caps
from geometry import unit
from marker_size import MARGIN
from stroke_checks import check_character


def near_face(owner, cap, point, radius):
    _, middle, across, inward, width = cap
    depth = (point - middle) @ inward
    if not radius + .6 < depth < min(22, 7 * radius) or abs((point-middle) @ across) > width / 2:
        return None
    # Intersect the actual sides at each depth. A tapered dot can be narrower
    # than the disk near its tip, even though the end face is clearly visible.
    start = (owner.a-middle) @ inward
    end = (owner.b-middle) @ inward
    side = (owner.a-middle) @ across
    slope = owner.v @ across
    candidates = []
    for offset in np.arange(max(.25, radius-.19*width), depth-.5, .08):
        crossing = (start > offset) != (end > offset)
        hits = side[crossing] + (offset-start[crossing]) * slope[crossing] / (end[crossing]-start[crossing])
        if len(hits) != 2 or min(hits) >= 0 or max(hits) <= 0:
            continue
        candidates.append(middle + offset*inward + np.mean(hits)*across)
    if candidates:
        candidates = np.round(candidates, 2)
        fits = np.flatnonzero(owner.room(candidates) >= radius + MARGIN + .015)
        if len(fits):
            return candidates[fits[0]]
    return None


def fit_dot_caps(glyph, strokes, protected, paths, parts, ink, radii, trace, commands, roofs, *, diagonal, resize=True):
    points = np.asarray(glyph['strokes'], dtype=float).reshape(-1, 2)
    changes = {}
    required_radii = {}
    uniform = np.all(radii == radii[0])
    for stroke in strokes:
        pair = points[2*stroke:2*stroke+2]
        owners = [(wall, owner) for wall, lo, hi, owner in parts
                  if np.all(pair >= lo) and np.all(pair <= hi) and np.all(owner.room(pair) > 0)]
        if len(owners) != 1:
            continue
        wall, owner = owners[0]
        direction = unit(pair[1]-pair[0])
        reference = unit(paths[stroke][-1]-paths[stroke][0])
        if direction @ reference < .65 or (not diagonal and direction[1] < .28):
            continue
        caps = list(exposed_caps(wall))
        if diagonal:
            # Both faces must terminate this same, nearly straight, isolated stroke.
            # Its entire contour must stay between those faces; a projecting branch
            # or a turn disqualifies it even if the two plotted ends are nearby.
            if min(abs(direction)) < .22 or direction @ reference < .9:
                continue
            along = (wall-pair[0]) @ direction
            lateral = np.abs((wall-pair[0]) @ np.array([-direction[1], direction[0]]))
            if (lateral.max() > 2.8 * radii[2*stroke] or along.min() < -19
                    or along.max() > np.linalg.norm(pair[1]-pair[0])+19):
                continue
            if any(not any(-cap[3] @ outward > .82 and np.linalg.norm(cap[1]-p) < 19
                           for cap in caps) for p, outward in zip(pair, (-direction, direction))):
                continue
        for side in (0, 1):
            i = 2*stroke + side
            if i in protected or (trace is not None and trace[stroke][side] not in ('face', 'tip', 'projected', 'stroke-axis')):
                continue
            outward = direction if side else -direction
            faces = [cap for cap in caps if -cap[3] @ outward > .82
                     and np.linalg.norm(cap[1]-pair[side]) < min(24, 7.5*radii[i])]
            if len(faces) != 1:
                continue
            cap = faces[0]
            _, middle, across, inward, width = cap
            # The whole face must open onto paper, including when the last dot
            # is close to the hook of 馬. A covered face belongs to a junction.
            outside = middle + np.array([-.3, 0, .3])[:, None]*width*across - .7*inward
            if np.max(ink.room(outside)) >= 0:
                continue
            target = near_face(owner, cap, pair[side], radii[i])
            radius = radii[i]
            # For a tapered dot, measure the maximum disk supported near the
            # end face. Only a clearly recessed four-dot endpoint can resize a glyph.
            if (resize and not diagonal and uniform and (pair[side]-middle) @ inward > 1.65 * radius
                    and (target is None or (target-middle) @ inward > radius + .60)):
                for hundredth in range(round(100*radius)-1, int(np.ceil(95*radius))-1, -1):
                    reduced = hundredth/100
                    near = near_face(owner, cap, pair[side], reduced)
                    if near is not None and (near-middle) @ inward <= reduced+.32:
                        target, radius = near, reduced
                        break
            if target is None or (target-pair[side]) @ outward < (1.5 if diagonal else .65):
                continue
            if (unit(target-pair[side]) @ outward < .75
                    or np.linalg.norm(target-paths[stroke][0 if side == 0 else -1]) > 22
                    or not disk_fits(ink, target, radius, margin=MARGIN)
                    or owner.room(np.linspace(pair[side], target, 12)).min() < radius + .025):
                continue
            others = np.arange(len(points)) != i
            if np.any(np.linalg.norm(points[others]-target, axis=1) < radii[others]+radii[i]+.05):
                continue
            changes[i] = target
            required_radii[i] = radius
    if not changes:
        return
    def warnings(pts):
        return set(check_character(commands, pts.reshape(-1, 4), roofs, check_spacing=True, check_direction=True))
    initial = warnings(points)
    trial = points.copy()
    for i, target in changes.items():
        trial[i] = target
        if not preserves_contacts(points, trial, radii) or warnings(trial) - initial:
            trial[i] = points[i]
    moved = np.flatnonzero(np.any(trial != points, axis=1))
    if len(moved) and min(required_radii[i] for i in moved) < radii[0]:
        radius = min(required_radii[i] for i in moved)
        # Refit all four strokes at the chosen uniform size. Coordinates from a
        # trial at a different radius must not determine the published centers.
        glyph['radii'] = [[radius, radius] for _ in glyph['strokes']]
        fit_dot_caps(glyph, strokes, protected, paths, parts, ink, np.full(radii.shape, radius, dtype=float),
                     trace, commands, roofs, diagonal=False, resize=False)
        return
    for i in moved:
        stroke, side = divmod(int(i), 2)
        glyph['strokes'][stroke][2*side:2*side+2] = trial[i].tolist()
        if trace is not None:
            trace[stroke][side] = 'dot-cap'
