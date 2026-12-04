"""Find an endpoint which can advance toward an exposed face at its current radius."""
import numpy as np

from alignment import crossing, disk_fits
from containment import InkBoundary
from falling_depth import exposed_caps
from geometry import polygon_area, unit


def rounded_faces(wall):
    """Find a flat end face between two finely sampled rounded corners."""
    edges = np.diff(wall, axis=0)
    active = np.linalg.norm(edges, axis=1) > 1e-8
    starts, edges = wall[:-1][active], edges[active]
    lengths = np.linalg.norm(edges, axis=1)
    for i in np.flatnonzero((lengths >= 2.0) & (lengths <= 16)
                            & (np.roll(lengths, 1) < .45) & (np.roll(lengths, -1) < .45)):
        across = edges[i] / lengths[i]
        inward = np.array([-across[1], across[0]])
        yield None, starts[i]+edges[i]/2, across, inward, lengths[i]


def centered_section(owner, middle, across, inward, starts, ends, depth, width, rounded):
    cut = (starts > depth) != (ends > depth)
    offsets = ((owner.a[cut]-middle) + owner.v[cut] *
               ((depth-starts[cut])/(ends[cut]-starts[cut]))[:, None]) @ across
    hits = np.sort(offsets)
    if rounded:
        left, right = hits[hits < 0], hits[hits > 0]
        if not len(left) or not len(right):
            return None
        hits = np.array([left[-1], right[0]])
    if len(hits) != 2 or not .65*width <= hits[1]-hits[0] <= (2.0 if rounded else 1.5)*width:
        return None
    return middle + inward*depth + across*hits.mean()


def advance(owner, face, old, radius):
    _, middle, across, inward, width = face
    rounded = face[0] is None
    starts, ends = (owner.a-middle) @ inward, (owner.b-middle) @ inward
    depth = (old-middle) @ inward
    current = centered_section(owner, middle, across, inward, starts, ends, depth, width, rounded)
    if current is None or np.linalg.norm(old-current) > max(1.5, .45*radius):
        return
    # A tapered stroke may clear the disk only several units behind the cap.
    # Measure actual sections there instead of assuming a fixed inset.
    stations = np.arange(radius + (.015 if rounded else 0), depth, .125)
    line = []
    for station in stations:
        p = centered_section(owner, middle, across, inward, starts, ends, station, width, rounded)
        if p is None:
            return
        line.append(p.round(2))
    if not line:
        return
    line = np.array(line)
    fits = owner.room(line) >= radius+.005
    last_blocked = np.flatnonzero(~fits)
    first = int(last_blocked[-1])+1 if len(last_blocked) else 0
    if first == len(line):
        return
    target = line[first]
    if depth-stations[first] < max(1.5, .4*radius):
        return
    return target


def curved_tip(owner, ink, old, inward, radius):
    """Follow the pen tangent to a curved, exposed face and measure its local ink band."""
    across = np.array([-inward[1], inward[0]])
    offsets = (owner.a-old) @ across
    end_offsets = (owner.b-old) @ across
    cut = (offsets > 0) != (end_offsets > 0)
    hits = (owner.a[cut]-old - owner.v[cut] *
            (offsets[cut]/(end_offsets[cut]-offsets[cut]))[:, None]) @ inward
    external = hits[hits < 0]
    if not len(external):
        return
    depth = -external.max()
    if not radius+1.5 <= depth <= 4*radius:
        return
    middle = old-depth*inward
    outside = middle + np.array([-.4, 0, .4])[:, None]*radius*across - radius*inward
    if ink.room(outside).max() >= -.12:
        return
    starts, ends = (owner.a-middle) @ inward, (owner.b-middle) @ inward
    width = 2*radius
    center = centered_section(owner, middle, across, inward, starts, ends, depth, width, True)
    if center is None or np.linalg.norm(center-old) > .35*radius:
        return
    # Follow a continuous band back from the tip. A sudden lateral change or
    # widening usually marks a junction with another stroke.
    stations = np.arange(radius*.75, depth, .125)
    centers = []
    for at in stations:
        point = centered_section(owner, middle, across, inward, starts, ends, at, width, True)
        if point is None or abs((point-old) @ across) > .55*radius:
            return
        centers.append(point.round(2))
    line = np.array(centers)
    fits = owner.room(line) >= radius+.015
    blocked = np.flatnonzero(~fits)
    first = int(blocked[-1])+1 if len(blocked) else 0
    if first == len(line) or depth-stations[first] < max(1.5, .4*radius):
        return
    return line[first]


def cap_findings(rows, paths, contours, radii, ink):
    points = np.reshape(rows, (-1, 2))
    sizes = radii.ravel()
    candidates = {}
    rounded_candidates = {}
    for wall in contours:
        if polygon_area(wall) <= 0:
            continue
        owner = None
        for face in (*exposed_caps(wall), *rounded_faces(wall)):
            _, middle, across, inward, width = face
            delta = points-middle
            depth = delta @ inward
            near = ((depth >= sizes+1.5) & (depth <= np.minimum(20, 5*sizes)) &
                    (np.abs(delta @ across) <= .65*width) & (width >= (1.0 if face[0] is None else 1.6)*sizes))
            if not near.any():
                continue
            # Partially buried faces are junctions. Require background beyond
            # three positions across the face in the composite printed glyph.
            outside = middle + np.array([-.25, 0, .25])[:,None]*width*across - inward
            if ink.room(outside).max() >= 0:
                continue
            if owner is None:
                owner = InkBoundary([wall], find_faces=False)
            for i in np.flatnonzero(near):
                n, side = divmod(int(i), 2)
                path = paths[n][::-1] if side else paths[n]
                direction = unit(path[min(12,len(path)-1)]-path[0])
                old = points[i]
                if (direction @ inward < .55 or owner.room(points[[i, i ^ 1]]).min() < -.05
                        or np.count_nonzero(np.linalg.norm(points-old, axis=1) < .5) > 1):
                    continue
                q = advance(owner, face, old, sizes[i])
                if q is None:
                    continue
                # Signed clearance inside the owner also protects against
                # crossing into a neighboring stroke while advancing.
                if (owner.room(np.linspace(q,old,12)).min() < sizes[i]-.01
                        or not disk_fits(ink, q, sizes[i], margin=0)):
                    continue
                limits = sizes + sizes[i]
                separate = np.linalg.norm(points-old, axis=1) >= limits
                if np.any(separate & (np.linalg.norm(points-q, axis=1) < limits)):
                    continue
                choices = (rounded_candidates if face[0] is None else candidates).setdefault(i, [])
                if all(np.linalg.norm(other-q) > .1 for other in choices):
                    choices.append(q)
        # A curved cap may have no straight face at all. Require both
        # ends of the same pen stroke in the wall and a clear area at the tip.
        edges = np.linalg.norm(np.diff(wall, axis=0), axis=1)
        if np.count_nonzero((edges > 0) & (edges < .45)) < 16:
            continue
        inside_box = np.all((points >= wall.min(axis=0)) & (points <= wall.max(axis=0)), axis=1)
        indices = np.flatnonzero(inside_box & inside_box.reshape(-1, 2)[:, ::-1].ravel())
        if not len(indices):
            continue
        owner = owner or InkBoundary([wall], find_faces=False)
        rooms = owner.room(points[indices])
        interior = set(indices[rooms > 0])
        for i in indices:
            if i in candidates or i in rounded_candidates or i not in interior or (i ^ 1) not in interior:
                continue
            if np.count_nonzero(np.linalg.norm(points-points[i], axis=1) < 3*sizes[i]) != 1:
                continue
            n, side = divmod(int(i), 2)
            path = paths[n][::-1] if side else paths[n]
            inward = unit(path[min(12, len(path)-1)]-path[0])
            q = curved_tip(owner, ink, points[i], inward, sizes[i])
            if q is None or not disk_fits(ink, q, sizes[i], margin=0):
                continue
            if owner.room(np.linspace(q, points[i], 24)).min() < sizes[i]-.01:
                continue
            neighbors = np.arange(len(points)) != i
            distance = np.linalg.norm(points-q, axis=1)
            if np.any(neighbors & (distance < sizes+sizes[i])):
                continue
            rounded_candidates[i] = [q]
    for i, choices in rounded_candidates.items():
        candidates.setdefault(i, choices)
    for i, choices in candidates.items():
        if len(choices) == 1:
            n, side = divmod(int(i), 2)
            yield dict(level='review', kind='recessed-exposed-cap', stroke=n+1, side=side,
                       actual=points[i].tolist(), measured=choices[0].tolist(),
                       radius=float(sizes[i]), advance=round(float(np.linalg.norm(choices[0]-points[i])),2))

def roof_cap_findings(rows, roofs, radii, ink):
    """Measure a short 冖 leg against its exposed bottom, even at a broad join."""
    points = np.asarray(rows).reshape(-1, 2)
    for n in sorted({n for ids in roofs if len(ids) == 2 for n in ids}):
        index = 2*n+1
        old = points[index]
        radius = radii[n, 1]
        original_distances = np.linalg.norm(points-old, axis=1)
        if np.count_nonzero(original_distances < .5) != 1:
            continue
        probes = old + np.array([[-.6, 0], [0, 0], [.6, 0]])*radius
        vertical = [crossing(ink, point, 1) for point in probes]
        if any(span is None for span in vertical):
            continue
        bottom = np.array([span[1] for span in vertical])
        room = bottom[1]-old[1]
        minimum = max(1.5, .4*radius)
        if np.ptp(bottom) > .4*radius or room-radius < minimum+.035 or room > min(16, 4.5*radius):
            continue
        probes[:, 1] = bottom
        if ink.room(probes+[0, 1]).max() > -.1 or ink.room(probes-[0, .6]).min() < .1:
            continue
        furthest = room-radius-.035
        for advance in np.linspace(furthest, minimum, int(np.ceil((furthest-minimum)/.1))+1):
            target = old+[0, advance]
            span = crossing(ink, target, 0)
            if span is None or not 1.9*radius < span[1]-span[0] < 3.9*radius:
                continue
            target[0] = np.mean(span)
            target = target.round(2)
            if abs(target[0]-old[0]) > .45*radius:
                continue
            distances = np.linalg.norm(points-target, axis=1)
            overlaps = (distances < radii.ravel()+radius) & (distances < original_distances-.015)
            if overlaps.any() or not all(disk_fits(ink, p, radius, margin=.012)
                                         for p in np.linspace(old, target, 16)):
                continue
            yield dict(level='review', kind='recessed-exposed-cap', stroke=n+1, side=1,
                       actual=old.tolist(), measured=target.tolist(), radius=float(radius),
                       advance=round(float(np.linalg.norm(target-old)), 2))
            break


def short_dot_findings(rows, types, contours, radii, ink, *, component_dots=()):
    """Measure the ends of detached dots in a run, including dots shorter than 3 radii."""
    dots = np.array([kind.startswith('㇔') for kind in types])
    if len(dots) < 2:
        return
    starts = np.flatnonzero(dots[:-1] & dots[1:])
    component_dots = set(component_dots)
    indices = sorted({int(start)+offset for start in starts for offset in range(2)} | component_dots)
    if not indices:
        return
    points = np.array(rows).reshape(-1, 2)
    for wall in contours:
        size = np.ptp(wall, axis=0)
        if size.max() > 46 or polygon_area(wall) <= 0:
            continue
        inside = np.all((points >= wall.min(0)) & (points <= wall.max(0)), axis=1)
        for n in indices:
            if not inside[2*n:2*n+2].all():
                continue
            owner = InkBoundary([wall], find_faces=False)
            members = np.flatnonzero(inside)
            members = members[owner.room(points[members]) >= 0]
            if members.tolist() != [2*n, 2*n+1]:
                continue
            start, end = points[members]
            length = np.linalg.norm(end-start)
            radius = radii[n, 0]
            if length < 1.5*radius or radius != radii[n, 1]:
                continue
            along = (end-start)/length
            across = np.array([-along[1], along[0]])
            origin = (start+end)/2
            local = (wall-origin) @ np.column_stack((along, across))
            a, b = local[:-1], local[1:]
            minimum = max(.8, .25*radius) if n in component_dots else max(1.5, .4*radius)
            for side, sign in enumerate((-1, 1)):
                old = points[2*n+side]
                tip = (sign*local[:, 0]).max()
                if tip-radius-length/2 < minimum:
                    continue
                for depth in np.arange(tip-radius-.02, length/2+minimum-.01, -.12):
                    cut = (sign*a[:, 0] > depth) != (sign*b[:, 0] > depth)
                    edge = b[cut]-a[cut]
                    hits = a[cut, 1]+(sign*depth-a[cut, 0])*edge[:, 1]/edge[:, 0]
                    if len(hits) != 2 or not 1.95*radius <= np.ptp(hits) <= 4*radius:
                        continue
                    if abs(hits.mean()) > .55*radius:
                        continue
                    q = (origin+sign*depth*along+hits.mean()*across).round(2)
                    if owner.room(q[None])[0] < radius+.01:
                        continue
                    if depth-length/2 < minimum:
                        break
                    line = np.linspace(old, q, 21)
                    if owner.room(line).min() < radius-.012 or not all(
                            disk_fits(ink, p, radius, margin=0) for p in line):
                        break
                    outside = origin+sign*(tip+.5)*along+hits.mean()*across
                    if ink.room(outside[None])[0] >= -.1:
                        break
                    distances = np.linalg.norm(points-q, axis=1)
                    overlaps = ((distances < radii.ravel()+radius-.005)
                                & (distances < np.linalg.norm(points-old, axis=1)-.01))
                    if not overlaps.any():
                        yield dict(level='review', kind='recessed-exposed-cap', stroke=n+1,
                                   side=side, actual=old.tolist(), measured=q.tolist(),
                                   radius=float(radius), advance=round(float(np.linalg.norm(q-old)), 2))
                    break
