"""Check whether a plotted contact can actually leave along its reference stroke."""
import numpy as np
from scipy.spatial import cKDTree

from alignment import disk_fits
from cap_audit import cap_findings
from containment import InkBoundary
from geometry import polygon_area, adjacent, column_points, connections, fit_reference, thin, unit
from winding_mask import winding_mask


ANGLES = np.arange(72) * (2*np.pi/72)
RAYS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def exits(mask, center, radius):
    samples = np.floor(center + radius*RAYS).astype(int)
    x, y = samples.T
    valid = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    covered = np.zeros(len(RAYS), dtype=bool)
    covered[valid] = mask[y[valid], x[valid]]
    starts = np.flatnonzero(covered & ~np.roll(covered, 1))
    ends = np.flatnonzero(covered & ~np.roll(covered, -1))
    directions = []
    for start in starts:
        width = int(np.min((ends-start) % len(RAYS)))+1
        if 3 <= width <= 26:
            directions.append(RAYS[(start+(width-1)//2) % len(RAYS)])
    return np.asarray(directions).reshape(-1, 2)


def junction_fit(mask, center, radii, arm, support):
    scores = []
    for radius in radii:
        directions = exits(mask, center, radius)
        if len(directions) != 3:
            return False
        cosines = np.array([arm, support, -support]) @ directions.T
        matches = cosines.argmax(axis=1)
        if len(set(matches)) != 3 or cosines.max(axis=1).min() < .80:
            return False
        scores.append(cosines.max(axis=1).mean())
    return min(scores) >= .90


def wall_direction(vertices, index, step):
    """Look past short Bézier samples at each corner of a possible end face."""
    corner = vertices[index]
    for offset in range(1, len(vertices)):
        v = vertices[(index + step*offset) % len(vertices)] - corner
        if np.linalg.norm(v) >= 4:
            return unit(v)
    return np.zeros(2)


def matches_own_cap(contours, ink, point, opposite, arm, radius):
    """Veto a fork suggestion only with independent evidence for the plotted cap."""
    for contour in contours:
        if polygon_area(contour) <= 0:
            continue
        vertices = contour[:-1]
        edges = np.roll(vertices, -1, axis=0) - vertices
        centers = vertices + edges/2
        lengths = np.linalg.norm(edges, axis=1)
        nearby = ((lengths >= 2.4) & (lengths <= 24) &
                  (np.linalg.norm(centers-point, axis=1) <= radius+1.2))
        for k in np.flatnonzero(nearby):
            left = wall_direction(vertices, k, -1)
            right = wall_direction(vertices, (k+1) % len(vertices), 1)
            inward = unit(left + right)
            if left @ right < .60 or inward @ arm < .50 or abs(unit(edges[k]) @ inward) > .85:
                continue
            mid = centers[k]
            owner = InkBoundary([contour], find_faces=False)
            if (owner.room(opposite[None])[0] < -1 or
                    owner.room(mid + np.array([3,6,9])[:,None]*inward).min() <= 0):
                continue
            distance = np.linalg.norm(point-mid)
            if distance <= .85 and disk_fits(ink, mid, radius, margin=.06):
                return True
            # At an exposed cap the disk may have to move inward. An earlier
            # fitting position must genuinely be impossible in the combined ink.
            setback = (point-mid) @ inward
            if (setback > 0 and np.linalg.norm(point-mid-setback*inward) <= .65
                    and not disk_fits(ink, mid+max(0, setback-.85)*inward, radius, margin=.06)
                    and disk_fits(ink, point, radius, margin=0)):
                return True
    return False


def misplaced_bars(rows, paths, contours, mask, radii, ink):
    """A straight stroke can miss its rail even when both ends land on uprights."""
    rails = []
    for contour in contours:
        if polygon_area(contour) <= 0:
            continue
        vertices = contour[:-1]
        vertices = vertices[np.any(vertices != np.roll(vertices, 1, axis=0), axis=1)]
        if len(vertices) != 4:
            continue
        edges = np.roll(vertices, -1, axis=0) - vertices
        lengths = np.linalg.norm(edges, axis=1)
        k = int(lengths.argmin())
        if lengths[k] < 2 or lengths[k] > 20 or lengths[k] * 2.5 > lengths[(k+1)%4]:
            continue
        if unit(edges[(k+1)%4]) @ unit(edges[(k+3)%4]) > -.995:
            continue
        ends = vertices + edges/2
        rails.append(ends[[k,(k+2)%4]])
    if not rails:
        return
    for n, (row, path) in enumerate(zip(rows, paths)):
        actual = np.reshape(row, (2,2))
        axis = unit(actual[1]-actual[0])
        normal = np.array([-axis[1],axis[0]])
        source_axis = unit(path[-1]-path[0])
        source_normal = np.array([-source_axis[1],source_axis[0]])
        if (np.linalg.norm(actual[1]-actual[0]) < 24 or axis @ source_axis < .97
                or np.abs((path-path[0]) @ source_normal).max() > 3):
            continue
        samples = actual[0] + np.linspace(.15,.85,9)[:,None]*(actual[1]-actual[0])
        xy = np.floor(samples).astype(int)
        if xy.min() < 0 or xy.max() >= len(mask) or mask[xy[:,1],xy[:,0]].sum() > 3:
            continue
        matches = []
        for rail in rails:
            if (rail[1]-rail[0]) @ axis < 0:
                rail = rail[::-1]
            occupied = np.linalg.norm(np.reshape(rows, (-1,2,2))-rail, axis=2).max(axis=1) < 2
            if occupied.any():
                continue
            delta = rail-actual
            depths = delta @ normal
            if (np.abs(delta @ axis).max() <= 4 and np.abs(depths).min() >= 3
                    and np.abs(depths).max() <= 18 and abs(depths[0]-depths[1]) < 2
                    and all(disk_fits(ink, q, r, margin=0) for q,r in zip(rail,radii[n]))):
                matches.append(rail)
        if len(matches) == 1:
            for side, q in enumerate(matches[0]):
                yield dict(level='review', kind='displaced-bar', stroke=n+1, side=side,
                           actual=actual[side].tolist(), measured=q.round(2).tolist())


def branch_findings(rows, commands, contours, radii, ink=None, *, check_caps=False):
    points = np.asarray(rows).reshape(-1, 2)
    sizes = radii.ravel()
    pairs = cKDTree(points).query_pairs(2*sizes.max()+1)
    crowded = {i for a,b in pairs if a//2 != b//2 and
               np.linalg.norm(points[a]-points[b]) <= sizes[a]+sizes[b]+1 for i in (a,b)}
    paths = fit_reference(commands, contours)
    if ink is None:
        ink = InkBoundary(contours, find_faces=False)
    if check_caps:
        yield from cap_findings(rows, paths, contours, radii, ink)
    if len(rows) < 2:
        return
    # Only source paths passing near an endpoint can support it. Index their
    # interior samples once, including when the plotted point is isolated.
    interiors = [path[7:-7] for path in paths]
    if not any(map(len, interiors)):
        return
    source_points = np.concatenate(interiors)
    owners = np.repeat(np.arange(len(paths)), [len(p) for p in interiors])
    tree = cKDTree(source_points)
    endpoints = np.array([p[k] for p in paths for k in (0,-1)])
    nearby = tree.query_ball_point(endpoints, 17)
    hosts = [set(owners[indices]) - {i//2} for i,indices in enumerate(nearby)]
    mask = winding_mask(contours, 240, 1)

    def locate(i, partner=None):
        n, side = divmod(i, 2)
        path = paths[n][::-1] if side else paths[n]
        if len(path) < 17:
            return
        arm = unit(path[15]-path[0])
        radius = sizes[i]
        rings = (max(9, 2.9*radius), max(12, 3.8*radius))
        # Require a contact with the interior of a distinct pen path in the source.
        supports = []
        anchors = []
        for j in hosts[i]:
            host = paths[j]
            distances = np.linalg.norm(host-path[0], axis=1)
            k = int(distances.argmin())
            if distances[k] > (17 if partner is not None else 8) or not 7<=k<len(host)-7:
                continue
            tangent = unit(host[k+6]-host[k-6])
            if abs(arm@tangent)<.86:
                supports.append(tangent)
                # Register a straight supporting stroke by its two printed ends.
                # Handwritten and printed heights can differ across the glyph.
                span = host[-1] - host[0]
                length = np.linalg.norm(span)
                if length < 20:
                    continue
                direction = span / length
                normal = np.array([-direction[1], direction[0]])
                printed = points[2*j+1] - points[2*j]
                if (np.abs((host-host[0]) @ normal).max() < .10*length
                        and direction @ unit(printed) > .94):
                    fraction = (host[k]-host[0]) @ direction / length
                    anchors.append(points[2*j] + fraction*printed)
        if not supports:
            return
        old = points[i]
        # A well-supported outgoing arm at the current position is sufficient to abstain.
        present = [exits(mask, old, r) for r in rings]
        supported = any(np.any(directions @ arm > .85) for directions in present)
        other_fork = False
        if partner is None and supported:
            # A different T can also admit the outgoing arm. Compare the two
            # directions of the supporting stroke when the plot merges endpoints
            # which are distinctly separate in the pen source.
            other_fork = (i in crowded and all(len(d) == 3 for d in present)
                          and any(j//2 != n and np.linalg.norm(points[j]-old) < 1
                                  and np.linalg.norm(endpoints[j]-path[0]) > 14 for j in crowded)
                          and all(abs(arm@t) < .5 for t in supports))
            if not other_fork or any(junction_fit(mask, old, rings, arm, t) for t in supports):
                return
        elif partner is not None and any(len(directions) != 2 for directions in present):
            return
        # Near a misplaced endpoint, a junction in continuous ink must admit three
        # distinct arms at both scales. The nearest matching center is only a hint.
        # Thinning only the neighborhood keeps the normal audit inexpensive.
        # Crop beyond the search radius so a cropped stroke cannot create a fork.
        search = 36 if other_fork else 18
        margin = search + 14
        origin = np.maximum(np.floor(old).astype(int)-margin, 0)
        x, y = origin
        local = mask[y:y+2*margin+1, x:x+2*margin+1]
        skeleton = thin(local)
        inside = skeleton[1:-1,1:-1]
        forks = column_points(inside & (connections(adjacent(skeleton)) >= 3))+origin+1.5
        offsets = np.array([(0,0),(-2,0),(2,0),(0,-2),(0,2)])
        centers = np.unique((forks[:,None]+offsets).reshape(-1,2),axis=0)
        distances = np.linalg.norm(centers-old,axis=1)
        for index in np.argsort(distances):
            if not 4 <= distances[index] <= search:
                continue
            q = centers[index]
            if other_fork or i not in crowded:
                landmarks = anchors or [path[0]]
                if not any(np.linalg.norm(q-a) <= 14 and
                           np.linalg.norm(old-a)-np.linalg.norm(q-a) >= 4 for a in landmarks):
                    continue
            line = np.floor(np.linspace(old,q,24)).astype(int)
            if (line.min()<0 or line.max()>=240 or not mask[line[:,1],line[:,0]].all()):
                continue
            if partner is not None and np.linalg.norm(q-partner) < rings[0]:
                continue
            if any(junction_fit(mask,q,rings,arm,t) for t in supports):
                if matches_own_cap(contours, ink, old, points[i ^ 1], arm, radius):
                    return
                return dict(level='review',kind='displaced-branch',stroke=n+1,side=side,
                           actual=old.tolist(),nearJunction=q.round(2).tolist())

    bars = {(r['stroke']-1)*2+r['side']: r
            for r in misplaced_bars(rows, paths, contours, mask, radii, ink)}
    yield from bars.values()
    displaced = {}
    for i, candidates in enumerate(hosts):
        if not candidates or i in bars:
            continue
        finding = locate(i)
        if finding:
            displaced[i] = np.array(finding['nearJunction'])
            yield finding
    # One misplaced marker can hide another on the same unbranched stem. Require
    # an independently detected neighbor and a physically distinct second fork.
    for i in sorted(crowded - displaced.keys() - bars.keys()):
        partners = [q for j,q in displaced.items() if j//2 != i//2 and
                    np.linalg.norm(points[i]-points[j]) < sizes[i]+sizes[j]]
        if len(partners) == 1:
            finding = locate(i, partners[0])
            if finding:
                yield finding
