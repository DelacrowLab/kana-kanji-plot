"""Locate right-fall entrances from KanjiVG component topology and printed outlines."""
import numpy as np
from fontTools.svgLib.path import parse_path

from alignment import disk_fits
from containment import InkBoundary
from geometry import FRAME, SamplingPen, adjacent, column_points, connections, fit_reference, resample, thin
from winding_mask import winding_mask


BRANCH_COMPONENTS = {'人', '火', '欠'}
CAP_COMPONENTS = {'水', '氺', '氷', '永', '豕', '豖', '豚', '象', '彖', '攵'}
CROSS_COMPONENTS = {'又', '夂', '乂'}
FALL_COMPONENTS = BRANCH_COMPONENTS | CAP_COMPONENTS | CROSS_COMPONENTS


def owner_of(point, boundaries):
    owners = [j for j, ink in enumerate(boundaries) if ink.room(point[None])[0] >= -.15]
    return owners[0] if len(owners) == 1 else None


def native_cap(part, full, end, start, radius, *, crossing=False):
    from kanji import cap_center

    if len(part) != 1:
        return None
    ink = InkBoundary(part)
    low, high = ink.lo.min(axis=0), ink.hi.max(axis=0)
    span = high - low
    if np.any(high-end > np.maximum(12, .30*span)):
        return None
    # Faces inclined sharply toward a vertical host (緑) can be bevelled.
    faces = [mid for mid, normal, _, width in ink.faces
             if normal[1] > 0 and normal[0] > -.4 and np.all(mid-low < np.maximum(8, .30*span))
             and np.linalg.norm(end-mid) > max(width, 6)]
    if not faces:
        for a, b, length in zip(ink.a, ink.b, ink.length):
            if not 5 <= length <= 21 or np.any(np.abs(np.minimum(a,b)-low) > .08):
                continue
            if np.any(np.maximum(a,b)-low > np.maximum(11, .30*span)):
                continue
            normal = np.array([a[1]-b[1], b[0]-a[0]]) / length
            if normal[1] < 0:
                normal = -normal
            mid = (a+b)/2
            if normal[0] >= -.55 and normal[1] >= .35 and ink.room((mid+normal)[None])[0] > 0:
                faces.append(mid)
    if len(faces) != 1:
        return None
    face = faces[0]
    # Do not shorten a horizontal pen entrance leading into the downstroke.
    if not crossing and start[0]+2*radius < face[0] and abs(start[1]-face[1]) < 2*radius:
        return None
    if crossing:
        # Crossing strokes do not begin at the intersection. Only recover an
        # isolated native entrance when the old start is clearly on another stroke.
        if ink.room(start[None])[0] > -.75*radius:
            return None
        point = cap_center(ink, ink, face, radius)
        if point is not None:
            centered = np.round(ink.width_center(point), 2)
            return centered if ink.room(centered[None])[0] >= radius+.16 else point
        # The cap normal can point out of the curved stroke. Follow the local
        # width center instead, accepting only a full disk in that stroke.
        normals = [normal for mid, normal, _, _ in ink.faces if np.linalg.norm(mid-face) < .08]
        if len(normals) == 1:
            for depth in np.arange(radius, 2*radius+.1, .25):
                centered = np.round(ink.width_center(face+depth*normals[0]), 2)
                if ink.room(centered[None])[0] >= radius+.22:
                    return centered
        return None
    return cap_center(ink, full, face, radius)


def shared_branch(left, right, end, reference_y, start, radius):
    lo, hi = right.lo.min(axis=0), right.hi.max(axis=0)
    if np.any(hi-end > np.maximum(15, .32*(hi-lo))):
        return None
    # Only single intervals represent a single right-fall cross section. Follow
    # its center until that center leaves the previous stroke's filled outline.
    heights = np.arange(lo[1]+radius, lo[1]+.72*(hi[1]-lo[1]), .25)
    centers = []
    for y in heights:
        hits = np.flatnonzero((right.a[:,1] > y) != (right.b[:,1] > y))
        if len(hits) == 2:
            xs = right.a[hits,0] + (y-right.a[hits,1])*right.v[hits,0]/right.v[hits,1]
            centers.append((xs.mean(), y))
    if not centers:
        return None
    centers = np.asarray(centers)
    good = (right.room(centers) >= radius+.22) & (left.room(centers) >= 0)
    run = centers[good]
    if not len(run) or np.any(np.diff(run[:,1]) > .26):
        return None
    point = run[np.argmin(abs(run[:,1]-reference_y))]
    # A very short overlap is also normal at a simple meeting of two caps.
    # Only override that placement when its error exceeds a whole marker.
    if run[-1,1]-run[0,1] < 4 and np.linalg.norm(point-start) < 2*radius+1.5:
        return None
    centered = np.round(right.width_center(point), 2)
    if right.room(centered[None])[0] >= radius+.16:
        return centered
    return np.round(point, 2)


def medial_fork(part, ink, left_end, right_end, start, radius):
    from kanji import falling_center

    skeleton = thin(winding_mask(part, FRAME, 1))
    forks = column_points(skeleton[1:-1,1:-1] & (connections(adjacent(skeleton)) == 3)) + 1
    spine = column_points(skeleton)
    candidates = []
    for fork in forks:
        if (not left_end[0]+4 < fork[0] < right_end[0]-4 or fork[1]+6 >= min(left_end[1],right_end[1])
                or np.linalg.norm(fork-start) >= 37):
            continue
        distance = min(10, .45*np.linalg.norm(fork-left_end), .45*np.linalg.norm(fork-right_end))
        offsets = spine-fork
        ring = offsets[abs(np.linalg.norm(offsets,axis=1)-distance) < 1]
        if len(ring):
            dx, dy = ring.T
            if np.any((dx < -2) & (dy > 1)) and np.any((dx > 2) & (dy > 1)) and np.any(dy < -2):
                candidates.append(fork)
    if not candidates or np.max(np.ptp(candidates,axis=0)) > 2:
        return None
    hint = min(candidates, key=lambda p: np.linalg.norm(p-start))
    # Use the same sub-pixel containment check as reviewed fork locations.
    return falling_center('fork', part, ink, ink, hint, radius)


def fit_automatic_falls(glyph, commands, groups, trace):
    """Run on the fitted points, before applying any character-specific corrections."""
    from kanji import winding_parts

    candidates = {}
    for name, indices in groups:
        if name not in FALL_COMPONENTS or len(indices) < 2:
            continue
        if name in BRANCH_COMPONENTS and len(indices) != (2 if name == '人' else 4):
            continue
        # In 攵 the last two strokes can also be tagged 乂. The enclosing
        # radical identifies the complete entrance, including its attachment.
        if indices[-1] not in candidates or name not in CROSS_COMPONENTS:
            candidates[indices[-1]] = (name, indices[-2])
    if not candidates:
        return
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    contours = [np.asarray(p) for p in pen.paths]
    parts = winding_parts(contours)
    boundaries = [InkBoundary(part, find_faces=False) for part in parts]
    full = InkBoundary(contours, find_faces=False)
    paths = fit_reference(commands, contours)
    for i, (name, previous) in candidates.items():
        if (str(trace[i][0]).startswith('reviewed') or trace[i][0] == 'stroke-cap'
                or str(2*i) in glyph.get('originalPoints', {}) or 2*i in glyph.get('originalPoints', {})):
            continue
        path = paths[i]
        delta = path[-1]-path[0]
        if min(delta) < 4 or np.any(np.ptp(path, axis=0) > 1.35*delta):
            continue
        start, end = np.array(glyph['strokes'][i], dtype=float).reshape(2,2)
        owner = owner_of(end, boundaries)
        if owner is None:
            continue
        radius = glyph['radii'][i][0]
        if name in CAP_COMPONENTS or name in CROSS_COMPONENTS:
            target = native_cap(parts[owner], full, end, start, radius, crossing=name in CROSS_COMPONENTS)
            mode = 'cap'
        else:
            left_path = paths[previous]
            left_start, left_end = np.array(glyph['strokes'][previous], dtype=float).reshape(2,2)
            if (left_end[0] >= left_start[0]-5 or left_end[1] <= left_start[1]+5
                    or end[0] < start[0]+5 or end[1] < start[1]+5):
                continue
            # 人冠 commonly starts both strokes at the top. Require the pen
            # source to begin part way along the left stroke before finding a fork.
            if (np.linalg.norm(path[0]-left_path[0]) < (12 if name == '人' else 8)
                    or (name == '人' and np.linalg.norm(left_path-path[0],axis=1).min() > 10)):
                continue
            left_owner = owner_of(left_end, boundaries)
            if left_owner is None:
                continue
            if left_owner == owner:
                target = medial_fork(parts[owner], boundaries[owner], left_end, end, start, radius)
                mode = 'fork'
            else:
                target = shared_branch(boundaries[left_owner], boundaries[owner], end, path[0,1], start, radius)
                mode = 'branch'
        if target is not None and np.linalg.norm(target-start) > radius+.8 and disk_fits(full, target, radius):
            glyph['strokes'][i][:2] = target.tolist()
            trace[i][0] = 'automatic-falling-' + mode


def fit_wood_left_tip(glyph, members, trace):
    """Recover a shortened left sweep when 木 has a distinct, exposed end cap."""
    if len(members) != 4:
        return
    i = members[2]
    if trace[i][1] != 'tip' or 2*i+1 in {int(k) for k in glyph.get('originalPoints', {})}:
        return
    start, end = np.asarray(glyph['strokes'][i], dtype=float).reshape(2, 2)
    radius = glyph['radii'][i][1]
    if start[0]-end[0] < 6 or end[1]-start[1] < 6:
        return
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    contours = [np.asarray(path) for path in pen.paths]
    targets = []
    for path in contours:
        vertices = path[:-1]
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        # The whole contour must run from this stroke's start to the lower left.
        if (abs(hi[0]-start[0]) > 2*radius+1 or abs(lo[1]-start[1]) > 2*radius+1
                or end[0] <= lo[0]+radius or end[1] >= hi[1]-radius):
            continue
        a, b = vertices[:, 0].argmin(), vertices[:, 1].argmax()
        chord = vertices[b]-vertices[a]
        width = np.linalg.norm(chord)
        if min(chord) < 1 or not 1.7*radius <= width <= 4.5*radius:
            continue
        # These two extreme corners bound the bevel at the end of the sweep.
        # Pick the short arc between them even when it crosses the contour seam.
        v = np.roll(vertices, -a, axis=0)
        split = (b-a) % len(v)
        arcs = (v[:split+1], np.vstack((v[split:], v[0])))
        lengths = [np.linalg.norm(np.diff(arc, axis=0), axis=1).sum() for arc in arcs]
        cap = arcs[np.argmin(lengths)]
        if min(lengths) > 1.12*width:
            continue
        mid = resample(cap, np.array([.5]))[0]
        inward = np.array([chord[1], -chord[0]])/width
        ink = InkBoundary([path], find_faces=False)
        if min(ink.room(np.array([start, end]))) < -.1:
            continue
        depth = (end-mid) @ inward
        if depth < 3*radius or abs((end-mid) @ chord/width) > radius:
            continue
        full = InkBoundary(contours, find_faces=False)
        if full.room((mid-inward)[None])[0] >= 0:
            continue
        for step in np.arange(radius, 1.75*radius+.01, .25):
            target = np.round(mid+step*inward, 2)
            if (np.min(ink.room(np.linspace(target, end, 12))) >= radius+.16
                    and disk_fits(full, target, radius)):
                targets.append(target)
                break
    if len(targets) == 1:
        glyph['strokes'][i][2:] = targets[0].tolist()
        trace[i][1] = 'wood-left-cap'
