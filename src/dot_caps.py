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


def tapered_fit(owner, cap, point, radius):
    """Largest radius within five percent that fits on the axis near the face."""
    _, middle, _, inward, _ = cap
    for hundredth in range(round(100*radius)-1, int(np.ceil(95*radius))-1, -1):
        reduced = hundredth/100
        target = near_face(owner, cap, point, reduced)
        if target is not None and (target-middle) @ inward <= reduced+.32:
            return target, reduced
    return None


def checked_positions(points, candidates, radii, commands, roofs):
    def warnings(pts):
        return set(check_character(commands, pts.reshape(-1, 4), roofs, check_spacing=True, check_direction=True))
    original = warnings(points)
    trial = points.copy()
    for index, target in candidates.items():
        trial[index] = target
        if not preserves_contacts(points, trial, radii) or warnings(trial) - original:
            trial[index] = points[index]
    return trial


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
                fit = tapered_fit(owner, cap, pair[side], radius)
                if fit is not None:
                    target, radius = fit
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
    trial = checked_positions(points, changes, radii, commands, roofs)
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


def fit_local_caps(glyph, locked, paths, parts, ink, radii, trace, commands, roofs, *, resize=True):
    """Match one exposed face to the local direction of its reference endpoint."""
    points = np.array(glyph['strokes'], dtype=float).reshape(-1, 2)
    candidates = {}
    faces = {}
    resized = {}
    uniform = resize and np.all(radii == radii[0]) and not locked
    for index, point in enumerate(points):
        stroke, side = divmod(index, 2)
        if index in locked or (trace is not None and trace[stroke][side] not in ('face', 'tip', 'projected', 'stroke-axis')):
            continue
        radius = radii[index]
        others = np.arange(len(points)) != index
        peers = points[others]
        if np.any(np.linalg.norm(peers-point, axis=1) < radii[others]+radius+.25):
            continue
        path = paths[stroke] if side else paths[stroke][::-1]
        if np.linalg.norm(path[-1]-point) > 15:
            continue
        # A fold or hook must agree locally at two distances from the tip.
        distances = np.cumsum(np.r_[0., np.linalg.norm(np.diff(path[::-1], axis=0), axis=1)])
        if distances[-1] < 3*radius:
            continue
        anchors = np.column_stack([np.interp([2*radius, 3*radius], distances, axis[::-1]) for axis in path.T])
        outward, longer = (unit(path[-1]-anchor) for anchor in anchors)
        if outward @ longer < .97:
            continue
        owners = [(wall, owner) for wall, lo, hi, owner in parts
                  if np.all(lo <= point) and np.all(point <= hi) and owner.room(point[None])[0] > 0]
        if len(owners) != 1:
            continue
        wall, owner = owners[0]
        if owner not in faces:
            faces[owner] = list(exposed_caps(wall))
        nearby = [cap for cap in faces[owner] if -cap[3] @ outward > .88
                  and np.linalg.norm(cap[1]-point) < min(17, 5*radius)
                  and abs((point-cap[1]) @ cap[2]) < .38*cap[4]]
        if len(nearby) != 1:
            continue
        cap = nearby[0]
        _, middle, across, inward, width = cap
        if not 1.65*radius < width < 5*radius or (point-middle) @ inward < radius+1.8:
            continue
        if np.linalg.norm(middle-path[-1]) > 11:
            continue
        # Crossings with another reference stroke or another ink contour make
        # ownership ambiguous even when one face is closest to this marker.
        if any(np.linalg.norm(other-middle, axis=1).min() < 2*radius for j, other in enumerate(paths) if j != stroke):
            continue
        outside = middle + np.array([-.35, 0, .35])[:, None]*width*across - .25*width*inward
        if np.max(ink.room(outside)) >= 0:
            continue
        target = near_face(owner, cap, point, radius)
        fit_radius = radius
        # Only shrink for an independent tapered stroke whose two reference
        # ends run in the same direction as its plotted ends. A bent stroke can
        # still receive a coordinate correction at its existing radius.
        if (uniform and width < 2.2*radius and (point-middle) @ inward > 1.85*radius
                and (target is None or (target-middle) @ inward > radius+.65)
                and owner.room(points[index ^ 1][None])[0] > 0
                and unit(point-points[index ^ 1]) @ outward > .92
                and np.linalg.norm(point-points[index ^ 1]) > 2.3*radius):
            fit = tapered_fit(owner, cap, point, radius)
            if fit is not None:
                target, fit_radius = fit
        if target is None:
            continue
        aligned = np.any(abs(peers-point) < .011, axis=0) if len(peers) else np.zeros(2, dtype=bool)
        if np.any(abs((target-point)[aligned]) > .20):
            continue
        target[aligned] = point[aligned]
        movement = target-point
        if movement @ outward < 1.75 or unit(movement) @ outward < .9:
            continue
        if (not disk_fits(ink, target, fit_radius, margin=MARGIN)
                or np.min(owner.room(np.linspace(point, target, 16))) < fit_radius+.025
                or np.any(np.linalg.norm(peers-target, axis=1) < radii[others]+radius+.2)):
            continue
        if any(other.room(target[None])[0] >= -radius for _, lo, hi, other in parts if other is not owner
               and np.all(lo <= target+radius) and np.all(hi >= target-radius)):
            continue
        candidates[index] = target
        if fit_radius < radius:
            resized[index] = fit_radius
    if not candidates:
        return
    trial = checked_positions(points, candidates, radii, commands, roofs)
    moved = np.flatnonzero(np.any(trial != points, axis=1))
    needed = [resized[i] for i in moved if i in resized]
    if needed:
        radius = min(needed)
        # Re-evaluate at the final common radius before committing the size.
        # If the triggering tip is rejected at this size, keep the old disks.
        rows = [r.copy() for r in glyph['strokes']]
        test = dict(glyph, strokes=rows)
        tags = [r.copy() for r in trace] if trace is not None else None
        fit_local_caps(test, locked, paths, parts, ink, np.full(radii.shape, radius), tags,
                       commands, roofs, resize=False)
        final = np.asarray(rows).reshape(-1, 2)
        if any(np.linalg.norm(final[i]-points[i]) >= 1.75 for i in resized):
            glyph['radii'] = [[radius, radius] for _ in rows]
            glyph['strokes'] = rows
            if trace is not None:
                trace[:] = tags
            return
        fit_local_caps(glyph, locked, paths, parts, ink, radii, trace, commands, roofs, resize=False)
        return
    for index in moved:
        target = trial[index]
        stroke, side = divmod(int(index), 2)
        glyph['strokes'][stroke][2*side:2*side+2] = target.tolist()
        if trace is not None:
            trace[stroke][side] = 'local-cap'
