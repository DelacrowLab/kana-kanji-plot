"""Find an endpoint which can advance toward an exposed face at its current radius."""
import numpy as np

from alignment import disk_fits
from containment import InkBoundary
from falling_depth import exposed_caps
from geometry import polygon_area, unit


def centered_section(owner, middle, across, inward, starts, ends, depth, width):
    cut = (starts > depth) != (ends > depth)
    offsets = ((owner.a[cut]-middle) + owner.v[cut] *
               ((depth-starts[cut])/(ends[cut]-starts[cut]))[:, None]) @ across
    hits = np.sort(offsets)
    if len(hits) != 2 or not .65*width <= hits[1]-hits[0] <= 1.5*width:
        return None
    return middle + inward*depth + across*hits.mean()


def advance(owner, face, old, radius):
    _, middle, across, inward, width = face
    starts, ends = (owner.a-middle) @ inward, (owner.b-middle) @ inward
    depth = (old-middle) @ inward
    current = centered_section(owner, middle, across, inward, starts, ends, depth, width)
    if current is None or np.linalg.norm(old-current) > max(1.5, .45*radius):
        return
    # A tapered stroke may clear the disk only several units behind the cap.
    # Measure actual sections there instead of assuming a fixed inset.
    stations = np.arange(radius, depth, .125)
    line = []
    for station in stations:
        p = centered_section(owner, middle, across, inward, starts, ends, station, width)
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


def cap_findings(rows, paths, contours, radii, ink):
    points = np.reshape(rows, (-1, 2))
    sizes = radii.ravel()
    candidates = {}
    for wall in contours:
        if polygon_area(wall) <= 0:
            continue
        owner = None
        for face in exposed_caps(wall):
            _, middle, across, inward, width = face
            delta = points-middle
            depth = delta @ inward
            near = ((depth >= sizes+1.5) & (depth <= np.minimum(20, 5*sizes)) &
                    (np.abs(delta @ across) <= .65*width) & (width >= 1.6*sizes))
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
                candidates.setdefault(i, []).append(q)
    for i, choices in candidates.items():
        if len(choices) == 1:
            n, side = divmod(int(i), 2)
            yield dict(level='review', kind='recessed-exposed-cap', stroke=n+1, side=side,
                       actual=points[i].tolist(), measured=choices[0].tolist(),
                       radius=float(sizes[i]), advance=round(float(np.linalg.norm(choices[0]-points[i])),2))
