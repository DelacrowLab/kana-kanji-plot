"""Recover rows of 車 and the short hanging stroke of a bamboo crown from printed ink."""
import numpy as np

from geometry import FRAME, fit_reference
from position_checks import PositionCheck, middle, runs
from winding_mask import winding_mask


def rails_between(line, probes):
    """Three ink runs with one of the two white windows between each pair."""
    a, b = probes
    spans = runs(line)
    return next(
        (
            [middle(left), middle(center), middle(right)]
            for left, center, right in zip(spans, spans[1:], spans[2:])
            if left[1] <= a < center[0] and center[1] <= b < right[0]
        ),
        None,
    )


def measure_frame(mask, ref, strokes):
    # Probe each of the four windows separately. A central upright can look
    # like a side wall if a single intersection is used to locate the frame.
    left, right = ref[3, :, 0]
    cx = np.mean(strokes[6][::2])
    width = right - left
    if width < 12 or abs(cx - (left + right) / 2) > 0.3 * width:
        return None
    cols = np.rint(cx + width * np.array([-0.24, 0.24])).astype(int)
    if cols.min() < 0 or cols.max() >= mask.shape[1]:
        return None
    bands = runs(mask[:, cols[0]] & mask[:, cols[1]])
    expected = np.array([ref[1, 0, 1], ref[3, :, 1].mean(), ref[4, :, 1].mean()])
    options = []
    for k in range(1, len(bands) - 3):
        rows = np.array([middle(b) for b in bands[k : k + 3]])
        gaps = np.diff(rows)
        if (
            gaps.min() < 5
            or gaps.max() > 2.3 * gaps.min()
            or max(abs(rows - expected)) > 0.55 * (expected[-1] - expected[0]) + 5
        ):
            continue
        rails = [rails_between(mask[int(y)], cols) for y in (rows[:-1] + rows[1:]) / 2]
        if any(r is None for r in rails) or np.max(np.ptp(rails, axis=0)) > 3:
            continue
        x = np.median(rails, axis=0)
        if abs(x[1] - cx) > max(4, 0.12 * width) or not 0.6 * width < x[2] - x[0] < 1.9 * width:
            continue
        # All three horizontal and vertical walls must run the length of the frame.
        if any(not mask[int(y), int(x[0]) : int(x[2]) + 1].all() for y in rows):
            continue
        if not mask[int(rows[0]) : int(rows[-1]) + 1, x.astype(int)].all():
            continue
        options.append((np.mean(abs(rows - expected)), rows, x, bands[k - 1], bands[k + 3]))
    options.sort(key=lambda opt: opt[0])
    if not options or (len(options) > 1 and options[1][0] - options[0][0] < 4):
        return None
    return options[0][1:]


def car_rows(mask, ref, strokes, radii):
    frame = measure_frame(mask, ref, strokes)
    if frame is None:
        return []
    ys, rails, above, below = frame
    left, center, right = rails
    top, mid, bottom = ys
    threshold = max(4.0, 0.32 * min(np.diff(ys)))
    changes = {}
    for i, row in enumerate(
        (
            [left, top, left, bottom],
            [left, top, right, bottom],
            [left, mid, right, mid],
            [left, bottom, right, bottom],
        ),
        1,
    ):
        for side in (0, 1):
            xy = np.array(row[2 * side : 2 * side + 2])
            old = strokes[i][2 * side : 2 * side + 2]
            # A descending side may extend a little past the bottom edge.
            if i <= 2 and side and 0 < old[1] - bottom <= 2 * radii[i][1]:
                xy[1] = old[1]
            if max(abs(xy - old)) > threshold:
                changes[i, side] = xy
    proposals = [changes] if changes else []
    for index, band, edge in [(0, above, top), (5, below, bottom)]:
        y = middle(band)
        if max(abs(strokes[index][1::2] - y)) <= threshold or abs(edge - y) > 1.9 * max(np.diff(ys)):
            continue
        if max(abs(strokes[index][1::2] - edge)) > threshold:
            continue
        span = next(((a, b) for a, b in runs(mask[int(y)]) if a < center < b), None)
        if span and span[0] < left + threshold and span[1] > right - threshold:
            a, b = span
            proposals.append(
                {
                    (index, 0): np.array([a + radii[index][0] + 0.4, y]),
                    (index, 1): np.array([b - radii[index][1] - 0.4, y]),
                }
            )
    return proposals


def bamboo_tip(checker, ids, mask):
    n = ids[-1]
    expected = checker.bamboo(ids)
    measured = [f for f in checker.findings.values() if f["stroke"] == n + 1]
    if expected is None or not measured:
        return []
    start, end = expected
    delta = end - start
    if delta[1] <= 4 or abs(delta[0]) > 1.2 * delta[1]:
        return []
    # Confirm uninterrupted ink and an exposed cap close to the proposed end.
    # A second radical can continue an otherwise plausible path below the bar.
    axis = delta / np.linalg.norm(delta)
    ray = np.linspace(start, end, 24)
    if not mask[ray[:, 1].astype(int), ray[:, 0].astype(int)].all():
        return []
    radius = checker.radii[n][1]
    ray = end + np.arange(0.5, 2.5 * radius + 2, 0.5)[:, None] * axis
    if np.any((ray < 0) | (ray >= len(mask))):
        return []
    white = np.flatnonzero(~mask[ray[:, 1].astype(int), ray[:, 0].astype(int)])
    if not len(white) or white[0] * 0.5 > 1.9 * radius:
        return []
    return [
        {
            (len(ids) - 1, side): xy
            for side, xy in enumerate(expected)
            if np.linalg.norm(checker.points[n, side] - xy) > 1.5
        }
    ]


def roof_above_car(mask, roof, car, ref, strokes, radii):
    """A bottom corner of 冖 may have snapped to the box of 軍 below it."""
    left, right = roof
    a, end = strokes[left].reshape(2, 2)
    start, other = strokes[right].reshape(2, 2)
    frame = measure_frame(mask, ref[car], strokes[car])
    if frame is None or other[1] - start[1] < 7 or abs(other[0] - end[0]) < 22:
        return None
    rows, rails, above, _ = frame
    if (
        np.linalg.norm(end - [rails[0], rows[0]]) > 5
        or abs(a[1] - start[1]) > 4
        or not a[1] < other[1] < middle(above)
    ):
        return None
    # Three neighboring columns must end at the same exposed cap, well
    # before the box. Its depth should agree with the opposite leg.
    ends = []
    for x in np.rint(a[0] + np.array([-1, 0, 1])).astype(int):
        band = next((s for s in runs(mask[:, x]) if s[0] <= a[1] < s[1]), None)
        if band is None:
            return None
        ends.append(band[1])
    y = np.median(ends) - radii[left, 1] - 0.4
    if (
        np.ptp(ends) > 2
        or abs(y - other[1]) > 4
        or y - a[1] < 7
        or end[1] - y < 6
        or max(ends) >= rows[0] - 4
    ):
        return None
    return {2 * left + 1: np.array([a[0], y])}


def measure_groups(glyph, contours, commands, types, groups):
    mask = winding_mask(contours, FRAME, 1)
    paths = fit_reference(commands, contours)
    reference = np.array([path[[0, -1]] for path in paths])
    checker = PositionCheck(glyph, reference, types, mask)
    strokes = np.asarray(glyph["strokes"])
    radii = np.asarray(checker.radii)
    for name, ids in groups:
        kinds = "".join(types[i][:1] for i in ids)
        if name == "車" and kinds == "㇐㇑㇕㇐㇐㇐㇑":
            proposals = car_rows(mask, reference[ids], strokes[ids], radii[ids])
        elif name == "竹" and len(ids) == 6 and kinds[1] == kinds[4] == "㇐":
            proposals = bamboo_tip(checker, ids, mask)
        else:
            continue
        corners = {2 * i + side for i in ids[1:5] for side in (0, 1)} if name == "車" else set()
        for proposal in proposals:
            yield {2 * ids[i] + side: target for (i, side), target in proposal.items()}, corners
        if name == "車":
            for other, roof in groups:
                if other == "冖" and len(roof) == 2 and roof[-1] + 1 == ids[0]:
                    correction = roof_above_car(mask, roof, ids, reference, strokes, radii)
                    if correction:
                        yield correction, set()
