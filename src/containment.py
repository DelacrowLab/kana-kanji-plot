"""Fit circular markers inside the local filled outline, including its holes."""

import numpy as np

import native_contour


RADIUS = 4.0
# Allow for curve flattening, three-decimal SVG paths and export rounding.
CLEARANCE = 0.22


def _cross(left, right):
    return left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0]


def _split_at_intersections(starts, vectors):
    ends = starts + vectors
    low = np.minimum(starts, ends)
    high = np.maximum(starts, ends)
    cuts = {}
    # Compare a bounded batch against all edges, including edges in other batches.
    for first in range(0, len(starts), 96):
        batch = slice(first, first + 96)
        owner, other = np.nonzero(
            (high[batch, 0, None] >= low[:, 0]) & (low[batch, 0, None] <= high[:, 0])
            & (high[batch, 1, None] >= low[:, 1]) & (low[batch, 1, None] <= high[:, 1])
        )
        owner += first
        distinct = owner != other
        owner, other = owner[distinct], other[distinct]
        left, right = vectors[owner], vectors[other]
        delta = starts[other] - starts[owner]
        denominator = _cross(left, right)
        crossing = abs(denominator) > 1e-10
        t = _cross(delta[crossing], right[crossing]) / denominator[crossing]
        u = _cross(delta[crossing], left[crossing]) / denominator[crossing]
        interior = (u >= 0) & (u <= 1) & (t > 0) & (t < 1)
        for index, fraction in zip(owner[crossing][interior], t[interior]):
            cuts.setdefault(index, []).append(fraction)

        collinear = ~crossing & (abs(_cross(delta, left)) < 1e-9)
        for index, offset, edge in zip(owner[collinear], delta[collinear], right[collinear]):
            direction = vectors[index]
            length2 = direction @ direction
            for tip in (offset, offset + edge):
                fraction = (tip @ direction) / length2
                if 0 < fraction < 1:
                    cuts.setdefault(index, []).append(fraction)

    # Preserve contour order and copy uninterrupted runs in one slice.
    pieces_start, pieces_end = [], []
    first = 0
    for index in sorted(cuts):
        fractions = np.unique(np.round([0., *cuts[index], 1.], 12))
        if len(fractions) > 2:
            points = starts[index] + fractions[:, None] * vectors[index]
            pieces_start.extend((starts[first:index], points[:-1]))
            pieces_end.extend((ends[first:index], points[1:]))
            first = index + 1
    if not pieces_start:
        return starts, ends
    pieces_start.append(starts[first:])
    pieces_end.append(ends[first:])
    return np.concatenate(pieces_start), np.concatenate(pieces_end)


class InkBoundary:
    def __init__(self, contours, *, find_faces=True):
        a = np.concatenate([p[:-1] for p in contours])
        b = np.concatenate([p[1:] for p in contours])
        active = np.any(a != b, axis=1)
        self.a, self.b = a[active], b[active]
        self.v = self.b - self.a
        self.length2 = np.sum(self.v**2, axis=1)
        self.length = np.sqrt(self.length2)
        self.direction = self.v / self.length[:, None]
        self.lo = np.minimum(self.a, self.b)
        self.hi = np.maximum(self.a, self.b)
        self._reset_index()
        self.faces = []
        if not find_faces:
            return
        for contour in contours:
            vertices = contour[:-1]
            vertices = vertices[np.any(vertices != np.roll(vertices, 1, axis=0), axis=1)]
            sides = np.roll(vertices, -1, axis=0) - vertices
            lengths = np.linalg.norm(sides, axis=1)
            if not len(lengths):
                continue
            tangents = sides / lengths[:, None]
            for i in np.flatnonzero((lengths >= 3.5) & (lengths <= 19)):
                edge = tangents[i]
                incoming, outgoing = -tangents[i-1], tangents[(i+1) % len(vertices)]
                if max(abs(edge @ incoming), abs(edge @ outgoing)) > .57 or incoming @ outgoing < .48:
                    continue
                normal = np.array([-edge[1], edge[0]])
                if normal @ incoming < 0:
                    normal = -normal
                mid = vertices[i] + .5*sides[i]
                inside, outside = self.room(np.array([mid+normal, mid-normal]))
                if inside > 0 and outside < 0:
                    self.faces.append((mid, normal, edge, lengths[i]))

    def _reset_index(self):
        self._index = None
        self._can_index = (native_contour.LIBRARY is not None and self.a.dtype == np.float64
                           and bool(len(self.a)) and np.isfinite(self.length2).all()
                           and (self.length2 > 0).all())

    def __getstate__(self):
        # A native pointer has meaning only in the process that allocated it.
        state = vars(self).copy()
        del state['_index'], state['_can_index']
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._reset_index()

    def width_center(self, anchor):
        """Bisect the two facing outline edges in the local stroke cross-section."""
        travel = np.clip(np.sum((anchor-self.a)*self.v, axis=1)/self.length2, 0, 1)
        gap = np.linalg.norm(self.a + travel[:, None]*self.v - anchor, axis=1)
        weights = np.minimum(self.length, 12) * np.exp(-.5*(gap/6)**2)
        moment = self.direction.T @ (self.direction*weights[:, None])
        values, axes = np.linalg.eigh(moment)
        if values[-1] < 1.6*values[0]:
            return anchor
        normal, along = axes[:, 0], axes[:, 1]
        # Project segments into the stroke frame and intersect with the normal
        # through the anchor. Only the two boundaries immediately around it count.
        a = (self.a-anchor) @ along
        b = (self.b-anchor) @ along
        idx = np.flatnonzero((a > 0) != (b > 0))
        offset = (self.a[idx]-anchor) @ normal - a[idx]/(b[idx]-a[idx])*(self.v[idx] @ normal)
        left, right = np.flatnonzero(offset < 0), np.flatnonzero(offset > 0)
        if not len(left) or not len(right):
            return anchor
        left, right = left[np.argmax(offset[left])], right[np.argmin(offset[right])]
        if (offset[right]-offset[left] > 19 or
                min(abs(self.direction[idx[left]] @ along), abs(self.direction[idx[right]] @ along)) < .55):
            return anchor
        shift = (offset[left] + offset[right])/2
        if abs(shift) > 5:
            return anchor
        return anchor + shift*normal

    def local_target(self, anchor):
        faces = []
        for mid, normal, edge, width in self.faces:
            depth, sideways = (anchor-mid) @ normal, abs((anchor-mid) @ edge)
            if -1.6 <= depth <= min(12, width+3) and sideways <= min(width*.55, 5):
                desired = mid + normal*(min(RADIUS, width/2) + CLEARANCE + .2)
                if np.min(self.room(np.linspace(anchor, desired, 7)[1:])) > 0:
                    faces.append((np.linalg.norm(desired-anchor) + .5*sideways, desired))
        if faces:
            return self.width_center(min(faces, key=lambda f: f[0])[1])
        return self.width_center(anchor) if self.room(anchor[None])[0] > 0 else anchor

    def room(self, points):
        """Signed Euclidean clearance measured against the nearest contour segment."""
        if (self._can_index and points.dtype == np.float64 and points.ndim == 2
                and points.shape[1] == 2 and len(points)):
            if self._index is None:
                self._index = native_contour.ContourIndex(self)
            result = self._index.room(points)
            if result is not None:
                return result
        return self._room_numpy(points)

    def _room_numpy(self, points):
        lo, hi = points.min(axis=0), points.max(axis=0)
        nearby = ((self.hi[:, 0] >= lo[0]-12) & (self.lo[:, 0] <= hi[0]+12)
                  & (self.hi[:, 1] >= lo[1]-12) & (self.lo[:, 1] <= hi[1]+12))
        if not nearby.any():
            nearby = slice(None)
        # Project each point onto each candidate segment without allocating
        # a points × segments × coordinates array.
        dx = points[:, 0, None] - self.a[nearby, 0]
        dy = points[:, 1, None] - self.a[nearby, 1]
        vx, vy = self.v[nearby].T
        t = np.clip((dx*vx + dy*vy) / self.length2[nearby], 0, 1)
        dx = dx - t*vx
        dy = dy - t*vy
        distance = np.sqrt(np.min(dx*dx + dy*dy, axis=1)).clip(max=12)
        # Winding number for a ray in the positive x direction.
        ray = ((self.hi[:, 1] >= lo[1]) & (self.lo[:, 1] <= hi[1])
               & (self.hi[:, 0] >= lo[0]) & (self.v[:, 1] != 0))
        a, b, v = self.a[ray], self.b[ray], self.v[ray]
        y = points[:, 1, None]
        crosses = ((a[:, 1] > y) != (b[:, 1] > y)) & (
            a[:, 0] + (y-a[:, 1])*v[:, 0]/v[:, 1] > points[:, 0, None])
        winding = np.sum(crosses * np.sign(v[:, 1]), axis=1)
        return np.where(winding != 0, distance, -distance)

    def fit(self, anchor):
        """Keep the nominal circle near the selected stroke tip or reduce it locally."""
        anchor = np.round(self.local_target(np.asarray(anchor, dtype=float)), 2)
        available = self.room(anchor[None])[0]
        if available >= RADIUS + CLEARANCE:
            return anchor, RADIUS
        # Limit travel along fine strokes so a dot stays at its intended end.
        grid = np.arange(-4.5, 4.51, 0.25)
        offsets = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
        offsets = offsets[np.linalg.norm(offsets, axis=1) <= 4.5]
        positions = anchor + offsets
        room = self.room(positions) - CLEARANCE
        radii = np.minimum(RADIUS, room)
        travel = np.linalg.norm(offsets, axis=1)
        # Proximity breaks ties between equally large circles; a narrow terminal
        # retains its own smaller dot before a fat neighboring stroke can win.
        score = radii - 0.22*travel
        # On a thin gap, two close strokes may face each other. Stay on the same
        # local piece of ink that contains the selected anchor.
        if available > 0:
            for fraction in (.25, .5, .75):
                score[self.room(anchor + offsets*fraction) <= 0] = -np.inf
        best = int(np.argmax(score))
        radius = np.floor(radii[best]*100)/100
        if radius <= 0:
            raise ValueError(f'No room for a marker near {anchor}')
        return np.round(positions[best], 2), float(radius)

    def exposed_edges(self, point, padding=12):
        """Split nearby contour segments at crossings. Keep only filled/unfilled transitions."""
        subset = np.all((self.hi >= point-padding) & (self.lo <= point+padding), axis=1)
        a, v = self.a[subset], self.v[subset]
        # Classify only the local section of a long edge. An intersection far
        # away can hide its midpoint while the edge beside this marker is exposed.
        with np.errstate(divide='ignore', invalid='ignore'):
            low = (point-padding-a)/v
            high = (point+padding-a)/v
        near = np.where(v != 0, np.minimum(low, high), -np.inf)
        far = np.where(v != 0, np.maximum(low, high), np.inf)
        enter = np.maximum(0, near.max(axis=1))
        leave = np.minimum(1, far.min(axis=1))
        valid = leave > enter
        a = a[valid] + enter[valid, None]*v[valid]
        v = (leave[valid]-enter[valid])[:, None]*v[valid]
        if not len(v):
            return a, a
        starts, ends = _split_at_intersections(a, v)
        v = ends-starts
        keep = np.linalg.norm(v, axis=1)>1e-8
        starts, ends, v = starts[keep], ends[keep], v[keep]
        mid = (starts+ends)/2
        normal = np.column_stack((-v[:,1], v[:,0]))/np.linalg.norm(v,axis=1)[:,None]
        visible = (self.room(mid+.0001*normal)>0) != (self.room(mid-.0001*normal)>0)
        return starts[visible], ends[visible]

    def fit_join(self, mid, inward):
        a,b = self.exposed_edges(mid)
        positions = mid + np.arange(0,4.51,.25)[:,None]*inward
        if len(a):
            v = b-a
            relative = positions[:,None,:]-a
            t = np.clip(np.sum(relative*v,axis=2)/np.sum(v*v,axis=1),0,1)
            room = np.min(np.linalg.norm(relative-t[:,:,None]*v, axis=2), axis=1)
        else:
            room = np.full(len(positions), 7.)
        radius = np.minimum(RADIUS, room-CLEARANCE-.02)
        radius[self.room(positions)<0] = -np.inf
        i = int(np.argmax(radius-.22*np.linalg.norm(positions-mid,axis=1)))
        if radius[i] <= 0:
            # A face of a component can point into a counter of the final glyph.
            # Fit against the filled union in a bounded neighborhood of that face.
            return self.fit(mid)
        return np.round(positions[i],2), float(np.floor(100*radius[i])/100)

    def fit_strokes(self, points, joins=None):
        placements = [self.fit(p) for p in points]
        centers = np.array([p for p, _ in placements])
        radii = np.array([r for _, r in placements])
        if np.any(self.room(centers) < radii + CLEARANCE - 1e-7):
            raise ValueError('A final marker disk crosses the outline')
        for i,(mid, inward) in (joins or {}).items():
            centers[i], radii[i] = self.fit_join(mid, inward)
        return centers, radii
