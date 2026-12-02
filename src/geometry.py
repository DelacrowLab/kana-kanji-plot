"""Match handwriting stroke ends to the medial lines of a fixed font outline."""

from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations

import numpy as np
from fontTools.pens.basePen import BasePen
from fontTools.svgLib.path import parse_path
from PIL import Image, ImageDraw


FRAME = 240
MARK_RADIUS = 5.25


class SamplingPen(BasePen):
    def __init__(self, glyphs=None):
        super().__init__(glyphs)
        self.paths = []

    def _moveTo(self, point):
        self.paths.append([point])

    def _lineTo(self, point):
        self.paths[-1].append(point)

    def _curveToOne(self, control1, control2, point):
        a, b, c, d = np.array([self.paths[-1][-1], control1, control2, point])
        t = np.linspace(0, 1, 41)[1:, None]
        self.paths[-1].extend(map(tuple, (1-t)**3*a + 3*(1-t)**2*t*b + 3*(1-t)*t**2*c + t**3*d))

    def _qCurveToOne(self, control, point):
        a, b, c = np.array([self.paths[-1][-1], control, point])
        t = np.linspace(0, 1, 31)[1:, None]
        self.paths[-1].extend(map(tuple, (1-t)**2*a + 2*(1-t)*t*b + t**2*c))

    def _closePath(self):
        self.paths[-1].append(self.paths[-1][0])


def bounds(paths):
    points = np.concatenate(paths)
    return points.min(axis=0), points.max(axis=0)


def polygon_area(polygon):
    x, y = polygon.T
    return float(np.sum(x[:-1]*y[1:] - x[1:]*y[:-1]) / 2)


def mask_for(polygons):
    mask = np.zeros((FRAME, FRAME), dtype=np.int16)
    for polygon in polygons:
        layer = Image.new('1', (FRAME, FRAME))
        ImageDraw.Draw(layer).polygon(polygon.reshape(-1).tolist(), fill=1)
        mask += np.asarray(layer, dtype=np.int16) * int(np.sign(polygon_area(polygon)))
    return mask != 0


def adjacent(image):
    return (image[:-2, 1:-1], image[:-2, 2:], image[1:-1, 2:], image[2:, 2:],
            image[2:, 1:-1], image[2:, :-2], image[1:-1, :-2], image[:-2, :-2])


def connections(neighbors):
    return np.stack([~neighbors[i] & neighbors[(i+1)%8] for i in range(8)]).sum(axis=0, dtype=np.uint8)


def thin(mask):
    skeleton = mask.copy()
    inner = skeleton[1:-1, 1:-1]
    while True:
        changes = 0
        for phase in range(2):
            n = adjacent(skeleton)
            degree = np.stack(n).sum(axis=0, dtype=np.uint8)
            keep = (n[0] & n[2] & n[4]) | (n[2] & n[4] & n[6]) if phase == 0 else (n[0] & n[2] & n[6]) | (n[0] & n[4] & n[6])
            remove = inner & (degree >= 2) & (degree <= 6) & (connections(n) == 1) & ~keep
            changes += np.count_nonzero(remove)
            inner[remove] = False
        if changes == 0:
            return skeleton


def column_points(image):
    y, x = np.where(image)
    return np.column_stack((x,y))


def unit(vector):
    size = np.linalg.norm(vector)
    return vector / size if size else np.zeros(2)


def caps(skeleton):
    neighbors = adjacent(skeleton)
    endpoints = column_points(skeleton[1:-1, 1:-1] & (np.stack(neighbors).sum(axis=0, dtype=np.uint8) == 1)) + 1
    result = []
    for start in endpoints:
        only_this_arm = [start]
        visited = {tuple(start)}
        current = start
        while len(only_this_arm) < 9:
            x,y = current
            choices = [np.array([nx,ny]) for ny in range(y-1,y+2) for nx in range(x-1,x+2)
                       if skeleton[ny,nx] and (nx,ny) not in visited]
            if not choices:
                break
            direction = current - only_this_arm[-2] if len(only_this_arm) > 1 else np.zeros(2)
            current = max(choices, key=lambda q: np.dot(unit(q-current), direction) - .1*np.linalg.norm(q-current))
            visited.add(tuple(current))
            only_this_arm.append(current)
        result.append((start, unit(only_this_arm[-1] - start)))
    return result


def subdivide(path):
    if len(path) < 2:
        return path.copy()
    vectors = np.diff(path, axis=0)
    counts = np.maximum(1, np.linalg.norm(vectors, axis=1).astype(int))
    owners = np.repeat(np.arange(len(counts)), counts)
    first = np.cumsum(counts) - counts
    offsets = np.arange(len(owners)) - first[owners]
    step = vectors / counts[:, None]
    samples = path[owners] + step[owners] * offsets[:, None]
    return np.vstack((samples, path[-1]))


def fit_reference(commands, contours):
    paths = []
    for command in commands:
        pen = SamplingPen()
        parse_path(command, pen)
        if len(pen.paths) != 1:
            raise ValueError(f'Expected a single pen stroke, got {len(pen.paths)}')
        paths.append(np.array(pen.paths[0]))
    source_min, source_max = bounds(paths)
    target_min, target_max = bounds(contours)
    target_size = target_max - target_min
    pad = np.minimum(target_size * .12, 4)
    size = source_max - source_min
    # A horizontal stroke can have zero source height. Center it in the target height.
    factor = np.divide(target_size - 2*pad, size, out=np.zeros_like(size), where=size > 1e-6)
    base = np.where(size > 1e-6, target_min + pad, (target_min+target_max)/2)
    return [subdivide(base + (path-source_min)*factor) for path in paths]


def resample(path, positions):
    traveled = np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    return np.column_stack([np.interp(positions*traveled[-1], traveled, axis) for axis in path.T])


def outline_caps(contours, mask, medial, detected):
    """Find short flat end faces that can vanish when the ink is thinned."""
    result = []
    for contour in contours:
        # Closed contours from the pen already contain their first point at the end.
        points = contour[:-1]
        for index, start in enumerate(points):
            before = points[(index-1) % len(points)]
            end = points[(index+1) % len(points)]
            after = points[(index+2) % len(points)]
            edge = end-start
            width = np.linalg.norm(edge)
            if not 5 <= width <= 20:
                continue
            along_edge = edge/width
            entry = unit(start-before)
            exit_side = unit(after-end)
            if max(abs(np.dot(along_edge,entry)), abs(np.dot(along_edge,exit_side))) > .58:
                continue
            midpoint = (start+end)/2
            normal = np.array([-along_edge[1],along_edge[0]])
            inside, outside = np.rint([midpoint+3*normal,midpoint-3*normal]).astype(int)
            ink_in,ink_out = mask[inside[1],inside[0]],mask[outside[1],outside[0]]
            if ink_in == ink_out:
                continue
            if ink_out:
                normal = -normal
            point = np.rint(midpoint+min(5.,.38*width)*normal).astype(int)
            if any(np.linalg.norm(p-point) < 8 and np.dot(direction,normal) > .45
                   for p,direction in [*detected, *((p,n) for p,n,_ in result)]):
                continue
            distance = np.linalg.norm(medial-point,axis=1)
            node = int(np.argmin(distance))
            # Iterative thinning can shorten an oblique dash by more than a
            # stroke width. Extend that stem only when the cap points straight
            # into the surviving ink; reject sideways links to another stroke.
            gap = distance[node]
            alignment = np.dot(unit(medial[node]-point),normal)
            if gap > 18 and (gap > 3*width or alignment < .86):
                continue
            step = np.rint(np.linspace(point,medial[node],max(8, int(np.ceil(gap))+1))).astype(int)
            if not mask[step[:,1],step[:,0]].all():
                continue
            if gap > 2.5 and alignment < .28:
                continue
            result.append((point,normal,node))
    return result


class SkeletonGraph:
    def __init__(self, skeleton, contours, mask):
        self.points = column_points(skeleton)
        indices = {tuple(point): i for i,point in enumerate(self.points)}
        self.edges = []
        for x,y in self.points:
            self.edges.append([(indices[x+dx,y+dy], 1.414 if dx and dy else 1.)
                               for dx,dy in ((0,-1),(1,-1),(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1))
                               if (x+dx,y+dy) in indices])
        detected = caps(skeleton)
        self.cap_vectors = {indices[tuple(point)]: inward for point,inward in detected}
        intersection = column_points(skeleton[1:-1,1:-1] & (connections(adjacent(skeleton)) >= 3)) + 1
        self.junctions = {indices[tuple(point)] for point in intersection}
        self.flat_caps = set()
        for point,inward,parent in outline_caps(contours,mask,self.points,detected):
            length = float(np.linalg.norm(self.points[parent]-point))
            if length <= 2.5:
                self.cap_vectors[parent] = inward
                self.flat_caps.add(parent)
                continue
            if tuple(point) in indices:
                continue
            index = len(self.points)
            self.points = np.vstack((self.points,point))
            self.edges.append([(parent,length)])
            self.edges[parent].append((index,length))
            self.cap_vectors[index] = inward
            self.flat_caps.add(index)
            old_tip = self.cap_vectors.get(parent)
            if old_tip is not None and parent not in self.flat_caps and np.dot(old_tip,inward) > .75:
                # This cap continues the same stem. Its old skeleton endpoint
                # is an interior point, not a fork with another drawable end.
                del self.cap_vectors[parent]
            else:
                self.junctions.add(parent)
            indices[tuple(point)] = index
        self.cap_bits = {index: 1 << bit for bit,index in enumerate(self.cap_vectors)}
        self.components = self.separate()

    def separate(self):
        components = []
        visited = set()
        for index in range(len(self.points)):
            if index in visited:
                continue
            pending = [index]
            visited.add(index)
            result = []
            while pending:
                node = pending.pop()
                result.append(node)
                for neighbor,_ in self.edges[node]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        pending.append(neighbor)
            components.append(np.array(sorted(result)))
        return components

    def closest_branch_lengths(self):
        distances = np.full(len(self.points), np.inf)
        queue = [(0., index) for index in sorted(self.junctions)]
        for _,index in queue:
            distances[index] = 0.
        while queue:
            distance, node = heappop(queue)
            if distance > distances[node]:
                continue
            for neighbor,length in self.edges[node]:
                total = distance+length
                if total < distances[neighbor]:
                    distances[neighbor] = total
                    heappush(queue, (total,neighbor))
        return distances

    def shortest_tree(self, root, weights):
        queue = [(0.,root)]
        distances = np.full(len(self.points), np.inf)
        parents = np.full(len(self.points), -1, dtype=int)
        distances[root] = 0.
        while queue:
            distance,node = heappop(queue)
            if distance > distances[node]:
                continue
            for neighbor,length in self.edges[node]:
                total = distance+length*(weights[node]+weights[neighbor])/2
                if total < distances[neighbor]:
                    distances[neighbor] = total
                    parents[neighbor] = node
                    heappush(queue,(total,neighbor))
        return parents


def traced_route(node, root, parents):
    points = [node]
    while node != root:
        node = parents[node]
        if node < 0:
            raise ValueError('Stroke route left its connected component')
        points.append(node)
    return points


def candidate_pairs(graph, component, path, others, isolated, nearby_branch):
    reference = resample(path, np.linspace(0,1,32))
    distances = np.linalg.norm(graph.points[:,None,:]-reference, axis=2)
    weights = 1 + .045*np.minimum(30, distances.min(axis=1))
    component_points = graph.points[component]
    cap_nodes = [int(i) for i in component if i in graph.cap_vectors]
    junction_nodes = [int(i) for i in component if i in graph.junctions]
    terminal_sides = {}
    if isolated and len(cap_nodes) >= 2:
        if len(cap_nodes) == 2 and not junction_nodes:
            terminal_sides = dict(zip(cap_nodes, (-1, 1)))
        else:
            # A flat oblique end can produce two corner spurs. For a narrow
            # component whose tips all lie at its two ends, pair opposite
            # ends. Never pair the two corners of a single end face.
            centered = component_points - component_points.mean(axis=0)
            _, spread, axes = np.linalg.svd(centered, full_matrices=False)
            if spread[0] > 3.2 * spread[1]:
                positions = component_points @ axes[0]
                span = np.ptp(positions)
                axial = (graph.points[cap_nodes] @ axes[0] - positions.min()) / span
                if np.all((axial < .18) | (axial > .82)) and axial.min() < .18 and axial.max() > .82:
                    terminal_sides = {node: -1 if t < .5 else 1 for node,t in zip(cap_nodes, axial)}
    anchor_points = resample(path, np.array([.22,.45,.68,.83]))
    anchors = [int(component[np.argmin(np.linalg.norm(component_points-point, axis=1))]) for point in anchor_points]
    parents = {anchor: graph.shortest_tree(anchor, weights) for anchor in dict.fromkeys(anchors)}
    middle = [anchors[0]]
    for first,last in zip(anchors, anchors[1:]):
        middle.extend(traced_route(first,last,parents[last])[1:])

    def ends(direction):
        tip = direction[0]
        last_segment = resample(direction, np.array([.035,.09]))-tip
        immediate, trend = map(unit,last_segment)
        distant = resample(direction,np.linspace(.27,1,28))
        touches_itself = np.min(np.linalg.norm(distant-tip,axis=1)) < 9
        reference_touches = touches_itself or (len(others) and np.min(np.linalg.norm(others-tip, axis=1)) < 8)
        ranked = []
        for node in cap_nodes:
            p = graph.points[node]
            cap_vector = graph.cap_vectors[node]
            agreement = .7*np.dot(cap_vector,immediate)+.3*np.dot(cap_vector,trend)
            delta = p-tip
            distance = np.linalg.norm(delta)
            corner = 6 if nearby_branch[node] < 8 and node not in graph.flat_caps else 0
            prolongation = 5 if 7 < distance < 36 and np.dot(unit(delta),-trend) > .91 and agreement > .65 else 0
            score = .23*distance + 6.5*(1-agreement) + corner - prolongation + (4 if reference_touches else 0)
            ranked.append((score, node))
        ranked.sort()
        if terminal_sides:
            # One reference stroke owns an open, unbranched piece of ink.
            # A small return hook in handwriting can disappear in this font.
            # Such a mismatch cannot introduce a third end inside the piece.
            return ranked[:7]
        nearby = sorted((np.linalg.norm(graph.points[node]-tip),node) for node in junction_nodes)
        interior = [(.33*distance + (0 if reference_touches else 9), node)
                    for distance,node in nearby[:3] if distance < 26]
        projected = int(component[np.argmin(np.linalg.norm(component_points-tip, axis=1))])
        interior.append((.29*np.linalg.norm(graph.points[projected]-tip) + (3 if reference_touches else 17),projected))
        choices = sorted(ranked[:6]+interior)
        unique = {}
        for cost,node in choices:
            unique.setdefault(node,cost)
        return [(cost,node) for node,cost in unique.items()]

    samples = np.linspace(0,1,28)
    trims = ((0.,1.), (0.,.89), (.1,1.), (.07,.93))
    target_samples = [(resample(path, start+(stop-start)*samples), 7*(1-stop+start)) for start,stop in trims]
    starts, finishes = ends(path), ends(path[::-1])
    options = []
    for start_cost,first in starts:
        head = traced_route(first,anchors[0],parents[anchors[0]])[:-1]
        for end_cost,last in finishes:
            if first == last or (terminal_sides and terminal_sides[first] == terminal_sides[last]):
                continue
            tail = traced_route(last,anchors[-1],parents[anchors[-1]])[::-1][1:]
            route = graph.points[head+middle+tail]
            fitted = resample(route,samples)
            match_cost = min(np.linalg.norm(fitted-target,axis=1).mean()+penalty for target,penalty in target_samples)
            bits = graph.cap_bits.get(first,0) | graph.cap_bits.get(last,0)
            options.append((float(match_cost+.65*(start_cost+end_cost)), first, last, bits))
    options.sort()
    if not options:
        first, last = anchors[0],anchors[-1]
        options.append((100.,first,last,0))
    return options[:14]


def fit_outline(commands, contours):
    """Rank glyph endpoints by whole-stroke paths over the font's medial graph."""
    paths = fit_reference(commands, contours)
    mask = mask_for(contours)
    graph = SkeletonGraph(thin(mask), contours, mask)
    nearby_branch = graph.closest_branch_lengths()
    affinities = []
    for path in paths:
        center = resample(path, np.linspace(.13,.87,30))
        whole = resample(path, np.linspace(0,1,30))
        def cost(component):
            shape = graph.points[component]
            middle = np.linalg.norm(center[:,None,:]-shape,axis=2).min(axis=1).mean()
            perimeter = np.linalg.norm(whole[:,None,:]-shape,axis=2).min(axis=1).mean()
            return float(.75*middle+.25*perimeter)
        affinities.append([cost(component) for component in graph.components])

    @lru_cache(None)
    def assign_component(index, used):
        if index == len(paths):
            missed = sum(min(26, 10 + .3*len(part)) for part_index,part in enumerate(graph.components)
                         if not used & (1 << part_index))
            return missed, ()
        return min((item + next_cost, (part_index, *choice))
                   for part_index,item in enumerate(affinities[index])
                   for next_cost,choice in [assign_component(index+1,used | (1 << part_index))])

    _, component_for = assign_component(0,0)

    variants = []
    for index,path in enumerate(paths):
        component_index = component_for[index]
        component = graph.components[component_index]
        if len(path) > 14 and np.linalg.norm(path[0]-path[-1]) < 1.5:
            joint = int(component[np.argmin(np.linalg.norm(graph.points[component]-path[0],axis=1))])
            variants.append([(0.,joint,joint,0)])
            continue
        other_paths = np.concatenate(paths[:index]+paths[index+1:]) if len(paths) > 1 else np.empty((0,2))
        variants.append(candidate_pairs(graph,component,path,other_paths,component_for.count(component_index) == 1,nearby_branch))

    reference_ends = np.concatenate([path[[0,-1]] for path in paths])
    reference_shape = np.concatenate(paths)
    strong_caps = {}
    for node,bit in graph.cap_bits.items():
        position = graph.points[node]
        to_end = np.linalg.norm(reference_ends-position,axis=1).min()
        to_path = np.linalg.norm(reference_shape-position,axis=1).min()
        # A long spur near a plausible stroke end is evidence. A small square corner
        # on an otherwise continuous part of a stroke carries much less evidence.
        if (nearby_branch[node] >= 11 or node in graph.flat_caps) and to_end <= 42 and not (to_path < 5 and to_end > 26):
            strong_caps[bit] = 16. if nearby_branch[node] >= 16 or node in graph.flat_caps else 10.

    @lru_cache(None)
    def select(index, used):
        if index == len(variants):
            return sum(weight for bit,weight in strong_caps.items() if not used & bit), ()
        return min((score + 12*(used & mask_bits).bit_count() + remaining, (choice, *chosen))
                   for choice,(score,first,last,mask_bits) in enumerate(variants[index])
                   for remaining,chosen in [select(index+1,used|mask_bits)])

    _, selected = select(0,0)
    audit = []
    points = []
    for index, chosen in enumerate(selected):
        quality,first,last,_ = variants[index][chosen]
        others = [cost for k,(cost,*_) in enumerate(variants[index]) if k != chosen]
        status = 'closed seam' if first == last and quality == 0 else ('fallback' if quality >= 100 else 'matched')
        audit.append({'status': status, 'fit': round(quality,2) if status == 'matched' else None,
                      'local_margin': round(min(others)-quality,2) if others else None,
                      'shortlist_count': len(variants[index]), 'component': component_for[index]})
        for terminal in (first,last):
            outward = graph.cap_vectors.get(terminal)
            p = graph.points[terminal] if outward is None else graph.points[terminal]+1.25*outward
            points.append(center_on_ink(mask,p,2.75 if outward is None else 4.5))
    return np.asarray(points), audit


def disk(radius, quantum=.5):
    values = np.arange(-int(radius/quantum), int(radius/quantum)+1) * quantum
    points = np.stack(np.meshgrid(values, values), axis=-1).reshape(-1,2)
    return points[np.linalg.norm(points, axis=1) <= radius]


MARK_DISK = disk(MARK_RADIUS)


def center_on_ink(mask, point, radius):
    candidates = point + disk(radius)
    xi,yi = np.rint(candidates).astype(int).T
    samples = np.rint(candidates[:,None,:] + MARK_DISK).astype(int)
    score = mask[samples[:,:,1], samples[:,:,0]].mean(axis=1) - .024*np.linalg.norm(candidates-point, axis=1)
    score[~mask[yi,xi]] = -1
    return candidates[int(np.argmax(score))]


def split_diacritic(base, composed):
    """Choose the contours whose relative areas and centers reproduce the base letter."""
    if len(composed) != len(base) + 2:
        return None

    def signature(contours):
        origin, edge = bounds(contours)
        size = edge - origin
        ordered = sorted(contours, key=lambda p: -abs(polygon_area(p)))
        answer = []
        for polygon in ordered:
            low, high = bounds([polygon])
            answer.append(np.r_[(low-origin)/size, (high-origin)/size, abs(polygon_area(polygon))/np.prod(size)])
        return np.asarray(answer)

    reference = signature(base)
    options = []
    for indices in combinations(range(len(composed)), 2):
        main = [contour for i, contour in enumerate(composed) if i not in indices]
        mark = [composed[i] for i in indices]
        options.append((np.linalg.norm(signature(main) - reference), main, mark))
    distance, main, mark = min(options, key=lambda x: x[0])
    return (main, mark) if distance < .45 else None
