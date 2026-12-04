"""Check whether a plotted contact can actually leave along its reference stroke."""
import numpy as np
from scipy.spatial import cKDTree

from geometry import adjacent, column_points, connections, fit_reference, thin, unit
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


def branch_findings(rows, commands, contours, radii):
    points = np.asarray(rows).reshape(-1, 2)
    sizes = radii.ravel()
    pairs = cKDTree(points).query_pairs(2*sizes.max()+1)
    crowded = {i for a,b in pairs if a//2 != b//2 and
               np.linalg.norm(points[a]-points[b]) <= sizes[a]+sizes[b]+1 for i in (a,b)}
    if len(rows) < 2:
        return
    paths = fit_reference(commands, contours)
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
                return dict(level='review',kind='displaced-branch',stroke=n+1,side=side,
                           actual=old.tolist(),nearJunction=q.round(2).tolist())

    displaced = {}
    for i, candidates in enumerate(hosts):
        if not candidates:
            continue
        finding = locate(i)
        if finding:
            displaced[i] = np.array(finding['nearJunction'])
            yield finding
    # One misplaced marker can hide another on the same unbranched stem. Require
    # an independently detected neighbor and a physically distinct second fork.
    for i in sorted(crowded - displaced.keys()):
        partners = [q for j,q in displaced.items() if j//2 != i//2 and
                    np.linalg.norm(points[i]-points[j]) < sizes[i]+sizes[j]]
        if len(partners) == 1:
            finding = locate(i, partners[0])
            if finding:
                yield finding
