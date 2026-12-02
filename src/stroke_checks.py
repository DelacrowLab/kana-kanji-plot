"""Check fitted strokes against independent geometric features of the pen reference."""
from itertools import combinations
from collections import defaultdict

import numpy as np
from fontTools.svgLib.path import parse_path

from geometry import SamplingPen


def overlap(a, b):
    return (min(a[1], b[1]) - max(a[0], b[0])) / min(a[1]-a[0], b[1]-b[0])


def check_character(commands, strokes, roofs=(), check_spacing=False, check_direction=False):
    """Return (finding, one-based stroke numbers) for review before publishing."""
    paths = []
    for command in commands:
        pen = SamplingPen()
        parse_path(command, pen)
        paths.append(np.asarray(pen.paths[0]))
    horizontal = []
    issues = []
    fitted = np.asarray(strokes).reshape(-1,2,2)
    if len(paths) != len(fitted):
        raise ValueError('Source and fitted strokes have different counts')
    for i, (path, ends) in enumerate(zip(paths, fitted), 1):
        width = path[-1,0] - path[0,0]
        if width < 9 or np.ptp(path[:,1]) > max(3.5, .2*width):
            continue
        dx, dy = ends[1] - ends[0]
        if dx < max(5, width*.5) or abs(dy) > max(8, .37*dx):
            issues.append(('horizontal-end', (i,)))
        if dx >= 5:
            horizontal.append((i, path[[0,-1],0], np.median(path[:,1]), ends[:,0], ends[:,1].mean()))
    for a,b in combinations(horizontal, 2):
        source_gap = a[2] - b[2]
        if (abs(source_gap) > 3.5 and overlap(a[1], b[1]) > .45
                and overlap(a[3], b[3]) > .45 and (a[4]-b[4])*np.sign(source_gap) < 1.5):
            issues.append(('horizontal-order', (a[0],b[0])))
    for i,j in combinations(range(len(fitted)), 2):
        if np.linalg.norm(fitted[i]-fitted[j], axis=1).max() > 1.2:
            continue
        # 貫 and 慣 trace opposite sides between the same two reference corners.
        if np.linalg.norm(paths[i][[0,-1]]-paths[j][[0,-1]],axis=1).max() > 5:
            issues.append(('duplicate-pair', (i+1,j+1)))
    shared = defaultdict(list)
    for i, ends in enumerate(fitted):
        for side, point in enumerate(ends):
            shared[tuple(point)].append((i, side))
    for group in shared.values():
        for (i, a), (j, b) in combinations(group, 2):
            # KanjiVG uses a 109-unit frame. Distant source tips assigned the
            # exact same point can expose an end attached to the wrong radical.
            distance = np.linalg.norm(paths[i][0 if a == 0 else -1] - paths[j][0 if b == 0 else -1])
            if distance >= 22:
                issues.append(('distant-shared-end', (i+1,j+1)))
    if check_spacing:
        source = np.array([path[[0, -1]] for path in paths]).reshape(-1, 2)
        target = fitted.reshape(-1, 2)
        first, second = np.triu_indices(len(source), 1)
        reference_gap = np.linalg.norm(source[first] - source[second], axis=1)
        fitted_gap = np.linalg.norm(target[first] - target[second], axis=1)
        near = (first // 2 != second // 2) & (reference_gap > 15) & (fitted_gap < 2)
        for a, b in zip(first[near], second[near]):
            issues.append(('nearby-endpoints', (int(a // 2 + 1), int(b // 2 + 1))))
        for i, (path, ends) in enumerate(zip(paths, fitted), 1):
            length = np.linalg.norm(path[0] - path[-1])
            if length > 4 and np.linalg.norm(ends[0] - ends[1]) < max(2, .47 * length):
                issues.append(('shortened-stroke', (i,)))
    if check_direction:
        for number, (path, ends) in enumerate(zip(paths, fitted), 1):
            reference = path[-1] - path[0]
            target = ends[1] - ends[0]
            length = np.linalg.norm(reference)
            fitted_length = np.linalg.norm(target)
            if length > 7 and fitted_length > 4 and reference @ target < .1 * length * fitted_length:
                issues.append(('direction', (number,)))
            if reference[1] > 9 and np.ptp(path[:, 0]) < max(3.5, .17 * reference[1]):
                if target[1] < 5 or abs(target[0]) > max(9, .42 * target[1]):
                    issues.append(('vertical', (number,)))
    for members in roofs:
        if len(members) == 2:
            left, right = (fitted[i] for i in members)
            left_drop = left[1,1] - left[0,1]
            if (left_drop >= 12 and right[1,0]-right[0,0] >= 25 and
                    abs(right[1,1]-right[0,1]) < .24*left_drop):
                issues.append(('roof-turn', (members[-1]+1,)))
    return issues


def check_deer(strokes, parts):
    """The vertical hook in the eleven-stroke 鹿 passes below its short crossbar."""
    failures = []
    for name, indices in parts:
        if name == '鹿' and len(indices) == 11:
            crossbar, hook = (strokes[i] for i in indices[7:9])
            if hook[3] <= max(crossbar[1], crossbar[3]) + 1:
                failures.append(indices[8] + 1)
    return failures
