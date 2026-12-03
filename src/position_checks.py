"""Compare fitted kanji endpoints with measured ink in the 240-unit print frame.

A rule abstains if it cannot identify its feature. Suggested centers are
diagnostic measurements, not replacement coordinates.
"""
import numpy as np

# Slices identify a conventional sub-box inside these KanjiVG components.
BOXES = {
    ('口', 3): slice(None),
    ('日', 4): slice(None),
    ('目', 5): slice(None),
    ('田', 5): slice(None),
    ('由', 5): slice(None),
    ('罒', 5): slice(None),
    ('貝', 7): slice(0, 5),
    ('車', 7): slice(1, 5),
    ('里', 7): slice(0, 4),
    ('束', 8): slice(1, 5),
    ('革', 9): slice(4, 7),
}
SUPPORTED = {k for k, _ in BOXES} | {'月', '肉', '⺼', '入', '臣', '竹', '言', '冂', '冖', '宀'}


def runs(line):
    """Half-open intervals of filled pixels along a scan line."""
    edges = np.flatnonzero(np.diff(np.r_[False, line, False]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def middle(span):
    return (span[0] + span[1]) / 2


def band_centers(mask, left, right):
    if right - left < 3:
        return []
    return [
        middle(span)
        for span in runs(mask[:, int(left) : int(right) + 1].mean(axis=1) >= 0.92)
        if span[1] - span[0] >= 2
    ]


def narrow_rail(mask, y, x, width):
    candidates = [
        middle(span) for span in runs(mask[int(y)]) if 2 <= span[1] - span[0] <= min(22, width * 0.43)
    ]
    if candidates:
        nearest = min(candidates, key=lambda v: abs(v - x))
        if abs(nearest - x) <= max(4.8, min(10, width * 0.14)):
            return nearest
    return None


class PositionCheck:
    def __init__(self, glyph, reference, stroke_types, mask):
        self.points = np.asarray(glyph['strokes']).reshape(-1, 2, 2)
        self.radii = glyph['radii']
        self.reference = reference
        self.types = stroke_types
        self.mask = mask
        self.findings = {}
        self.measured = False

    def flag(self, stroke, side, target, component, feature, tolerance):
        old = self.points[stroke, side]
        if np.linalg.norm(old - target) < tolerance:
            return
        key = int(stroke), side, feature
        self.findings[key] = dict(
            stroke=int(stroke) + 1,
            side=('start', 'end')[side],
            component=component,
            feature=feature,
            actual=old.tolist(),
            measured=np.round(target, 2).tolist(),
        )

    def box(self, name, ids):
        s = self.points[ids]
        r = self.reference[ids]
        bars = [i for i in range(2, len(ids)) if self.types[ids[i]].startswith('㇐')]
        if not bars or bars[-1] != len(ids) - 1 or not self.types[ids[0]].startswith('㇑'):
            return
        left = np.median(np.r_[s[0, :, 0], s[1, 0, 0], s[bars, 0, 0]])
        right = np.median(np.r_[s[1, 1, 0], s[bars, 1, 0]])
        width = right - left
        if width < 13:
            return
        levels = band_centers(self.mask, left + 0.19 * width, right - 0.19 * width)
        first = np.median(r[:2, 0, 1])
        last = r[-1, :, 1].mean()
        height = last - first
        if height < 7:
            return
        options = []
        for j in range(len(levels) - len(bars)):
            ys = np.array(levels[j : j + len(bars) + 1])
            gaps = np.diff(ys)
            if (
                min(gaps) < 5
                or max(gaps) > 4 * min(gaps)
                or abs(ys[0] - first) > max(23, height * 0.4)
                or abs(ys[-1] - last) > max(23, height * 0.35)
                or not 0.42 * height < ys[-1] - ys[0] < 2.25 * height
            ):
                continue
            pairs = [
                [narrow_rail(self.mask, y, x, width) for x in (left, right)]
                for y in (ys[:-1] + ys[1:]) / 2
            ]
            if any(None in pair for pair in pairs) or np.max(np.ptp(pairs, axis=0)) > 6:
                continue
            rails = np.median(pairs, axis=0)
            row0, row1 = int(ys[0]), int(ys[-1])
            if self.mask[row0 : row1 + 1, rails.astype(int)].mean() < 0.92:
                continue
            observed = np.r_[s[:2, 0, 1], s[bars, :, 1].ravel()]
            expected = np.r_[ys[0], ys[0], np.repeat(ys[1:], 2)]
            cost = np.minimum(abs(observed - expected), 16).mean() + 0.17 * (
                abs(ys[0] - first) + abs(ys[-1] - last)
            )
            options.append((cost, ys, rails))
        options.sort(key=lambda option: option[0])
        if not options or (len(options) > 1 and options[1][0] - options[0][0] < 3):
            return
        self.measured = True
        _, ys, rails = options[0]
        for i in [0, 1] + bars:
            for side in (0, 1):
                x = rails[0 if i == 0 else side]
                y = (ys[0] if side == 0 else ys[-1]) if i < 2 else ys[bars.index(i) + 1]
                delta = s[i, side, 1] - y
                # An upright may legitimately project below the closing bar.
                if i < 2 and ((side == 1 and delta >= -4) or (side == 0 and -7 < delta <= 0)):
                    continue
                if abs(delta) >= max(4.9, np.diff(ys).min() * 0.32):
                    self.flag(ids[i], side, [x, y], name, 'box-row', 0)

    def moon(self, name, ids):
        if not all(self.types[i].startswith('㇐') for i in ids[2:]):
            return
        s = self.points[ids]
        left, right = s[2:, :, 0].mean(axis=0)
        width = right - left
        if width < 13:
            return
        top = np.median(s[:2, 0, 1])
        ys = [
            y
            for y in band_centers(self.mask, left + width / 4, right - width / 4)
            if top - 5 <= y < s[0, 1, 1] - 4
        ]
        if len(ys) != 3 or abs(top - ys[0]) > 4:
            return
        self.measured = True
        for i, y in zip(ids[2:], ys[1:]):
            for side in (0, 1):
                self.flag(
                    i,
                    side,
                    [self.points[i, side, 0], y],
                    name,
                    'inner-row',
                    max(5, (ys[1] - ys[0]) * 0.45),
                )

    def folded_cap(self, ids):
        a, b = ids
        if self.reference[a, 0, 1] + 4 < self.reference[b, 0, 1]:
            return
        x = np.median([self.points[a, 0, 0], self.points[b, 0, 0], self.reference[b, 0, 0]])
        hint = self.reference[b, 0, 1]
        choices = []
        for y in range(max(0, int(hint) - 19), min(230, int(hint) + 10)):
            for lo, hi in runs(self.mask[y]):
                if not (11 <= hi - lo <= 50 and lo + 2 < x < hi + 7 and abs((lo + hi) / 2 - x) < 20):
                    continue
                column = next(span for span in runs(self.mask[:, lo + 2]) if span[0] <= y < span[1])
                thick = column[1] - column[0]
                if not 4 <= thick <= 14 or hi - lo < thick * 1.35 or column[1] + 2 >= 240:
                    continue
                for u, v in runs(self.mask[column[1] + 2]):
                    if (
                        hi - 3 <= v <= hi + 5
                        and lo + 4 < u < hi
                        and v - u <= 17
                        and abs((u + v) / 2 - self.points[a, 0, 0]) <= 12
                    ):
                        cost = abs(middle(column) - hint) + 0.4 * abs((u + v) / 2 - x)
                        choices.append((cost, [lo + self.radii[b][0] + 0.35, middle(column)]))
        if choices:
            self.measured = True
            self.flag(b, 0, min(choices, key=lambda q: q[0])[1], '入', 'folded-start', 4.7)

    def inner_corner(self, ids):
        folded, closing = ids[3:5]
        s = self.points[ids]
        left = np.median([s[3, 0, 0], s[4, 0, 0], s[0, 0, 0]])
        right = np.median(s[[1, 6], 1, 0])
        top = np.median([s[3, 0, 1], s[2, 1, 1]])
        bottom = np.median([s[4, 0, 1], s[5, 0, 1]])
        width = right - left
        if bottom - top < 7 or width < 17:
            return
        rails = [
            middle(v)
            for v in runs(self.mask[int((top + bottom) / 2)])
            if 3 <= v[1] - v[0] < min(19, width * 0.38) and left + 0.6 * width < middle(v) < right + 4
        ]
        if not rails:
            return
        x = min(rails, key=lambda v: abs(v - right))
        ys = [
            middle(span)
            for f in (0.23, 0.34, 0.71, 0.79)
            for span in runs(self.mask[:, int(left + f * (x - left))])
            if span[0] - 2 <= bottom <= span[1] + 1 and span[1] - span[0] <= 14
        ]
        if not ys:
            return
        y = float(np.median(ys))
        if self.mask[int(y), int(left + 4) : int(x)].mean() < 0.95:
            return
        self.measured = True
        post = next((b for a, b in runs(self.mask[:, int(x)]) if a <= y < b), y)
        tip = post - self.radii[folded][1] - 0.3
        self.flag(folded, 1, [x, tip if 1 < tip - y < 12 else y], '臣', 'inner-corner', 5.5)
        self.flag(closing, 1, [x, y], '臣', 'inner-corner', 5.5)

    def roof(self, name, ids):
        n = ids[-1]
        a, b = self.points[n]
        depth = self.points[ids[-2], 1, 1] - self.points[ids[-2], 0, 1]
        if (
            depth < 7
            or b[0] - a[0] < 20
            or abs(b[1] - a[1]) > 8
            or not self.types[n].startswith(('㇖', '㇕', '㇆'))
        ):
            return
        y = int(a[1] + max(7, min(12, depth * 0.7)))
        if y >= 240:
            return
        walls = [
            span
            for span in runs(self.mask[y])
            if 4 <= span[1] - span[0] <= 18 and span[0] - 3 <= b[0] <= span[1] + 2
        ]
        if len(walls) != 1:
            return
        x = middle(walls[0])
        lo, hi = next(span for span in runs(self.mask[:, int(x)]) if span[0] <= y < span[1])
        self.measured = True
        end = hi - self.radii[n][1] - 0.4
        if (
            abs(lo - a[1]) <= 13
            and 5.7 < end - b[1] < max(15, depth * 1.8)
            and end <= self.points[ids[-2], 1, 1] + 9
        ):
            self.flag(n, 1, [x, end], name, 'roof-leg', 0)

    def bamboo(self, ids):
        n = ids[-1]
        if not self.types[n].startswith(('㇔', '㇒')):
            return
        a, b = self.points[ids[-2]]
        width = b[0] - a[0]
        if width < 18 or abs(b[1] - a[1]) > 4:
            return
        y0 = (a[1] + b[1]) / 2
        radius = self.radii[n][1]
        options = []
        for y in range(int(y0 + 6), min(240, int(y0 + 14))):
            for lo, hi in runs(self.mask[y]):
                size = hi - lo
                x = (lo + hi) / 2
                if not (
                    max(3, radius * 1.2) < size < min(19, width * 0.55)
                    and a[0] + width * 0.12 < x < b[0] + 2
                ):
                    continue
                trace = [(y + 0.5, x, size)]
                for row in range(y + 1, min(240, int(y0 + 39))):
                    adjacent = [v for v in runs(self.mask[row]) if v[0] <= hi and v[1] >= lo]
                    if not adjacent:
                        break
                    lo, hi = min(adjacent, key=lambda v: abs(middle(v) - trace[-1][1]))
                    if abs((lo + hi) / 2 - trace[-1][1]) > 4 or hi - lo > min(20, width * 0.6):
                        break
                    trace.append((row + 0.5, (lo + hi) / 2, hi - lo))
                full = [(row, mid) for row, mid, w in trace if w >= 0.7 * size]
                if len(full) < 3 or trace[-1][0] >= y0 + 37 or trace[-1][1] < x - 0.8:
                    continue
                slope = np.clip(np.polyfit(*np.asarray(full).T, 1)[0], -0.08, 0.95)
                start = x - (y + 0.5 - y0) * slope
                end_y = trace[-1][0] - radius * 0.95
                end_x = start + (end_y - y0) * slope
                if (
                    a[0] + width * 0.08 < start < b[0]
                    and 0 <= end_x < 240
                    and self.mask[int(y0), int(start)]
                    and self.mask[int(end_y), int(end_x)]
                ):
                    options.append((len(trace), [[start, y0], [end_x, end_y]], trace))
        if options:
            self.measured = True
            _, expected, trace = max(options, key=lambda q: q[0])
            # An adjoining stroke can take over the trace. A marker at the
            # turn or at the neck already identifies the dot on the first limb.
            if len(trace) >= 9:
                rows, mids, widths = np.asarray(trace).T
                peak = np.argmax(mids)
                turns = []
                if 3 <= peak < len(mids) - 3 and mids[peak] - mids[-1] > 3.5:
                    turns.append(peak)
                turns.extend(
                    j
                    for j in range(3, len(rows) - 3)
                    if widths[j] + 4 < min(max(widths[:j]), max(widths[j + 1 :]))
                )
                tip = self.points[n, 1]
                if np.linalg.norm(self.points[n, 0] - expected[0]) < 7 and any(
                    abs(tip[1] - rows[j]) <= radius + 1 and abs(tip[0] - mids[j]) < 3 for j in turns
                ):
                    return
            # A dot can meet the next radical. Do not extend it across that joint
            # if both current tips already lie on the measured sloping post.
            axis = np.subtract(expected[1], expected[0])
            if np.linalg.norm(axis) > 0:
                old_tip = self.points[n, 1] - expected[0]
                fraction = old_tip @ axis / (axis @ axis)
                if (
                    0.55 < fraction < 1.35
                    and np.linalg.norm(old_tip - fraction * axis) < 2.3
                    and np.linalg.norm(self.points[n, 0] - expected[0]) < 4.7
                ):
                    return
            for side, target in enumerate(expected):
                self.flag(n, side, target, '竹', 'sloping-tip', 5.3)
            return np.asarray(expected)

    def speech(self, ids):
        s = self.points[ids]
        x = np.median(s[1:4, :, 0])
        width = s[4:7, :, 0].max() - s[4:7, :, 0].min()
        if width < 12:
            return
        # Sample across the interior; every retained level must be one solid
        # thin bar and must contain the estimated center of the component.
        levels = band_centers(self.mask, x - 0.23 * width, x + 0.23 * width)
        top_hint = self.reference[ids[0], 0, 1]
        bottom = s[4, 0, 1]
        bars = []
        for y in levels:
            if not top_hint - 24 < y < bottom - 4:
                continue
            span = next((v for v in runs(self.mask[int(y)]) if v[0] <= x < v[1]), None)
            if not span or not 0.6 * width < span[1] - span[0] < 2.1 * width:
                continue
            columns = [
                next(v for v in runs(self.mask[:, xx]) if v[0] <= int(y) < v[1])
                for xx in np.linspace(span[0] + 2, span[1] - 3, 11).astype(int)
            ]
            thin = [v for v in columns if 3 <= v[1] - v[0] <= 16]
            if len(thin) >= 8 and np.max(np.std(thin, axis=0)) <= 1.3:
                bars.append((span, np.median(thin, axis=0).astype(int)))
        if len(bars) != 4 or np.ptp([middle(bar[1]) for bar in bars]) < 16:
            return
        self.measured = True
        for n, (span, band) in zip(ids, bars):
            y = middle(band)
            edges = [v for row in self.mask[slice(*band)] for v in runs(row) if v[0] <= x < v[1]]
            for side, x_tip in enumerate((span[0] + self.radii[n][0], span[1] - self.radii[n][1])):
                # A touching neighbor can lengthen the middle scan line.
                # Use horizontal distance only for a flat, exposed cap.
                if len(edges) != band[1] - band[0] or any(abs(v[side] - span[side]) > 1 for v in edges):
                    x_tip = self.points[n, side, 0]
                self.flag(n, side, [x_tip, y], '言', 'separate-bars', 6)

    def leather(self, ids):
        s = self.points[ids]
        left, top = s[4, 0]
        center = s[-1, :, 0].mean()
        if center - left < 9:
            return
        bars = [
            middle(span)
            for span in runs(self.mask[:, int((left + center) / 2)])
            if span[1] - span[0] <= 17 and span[0] >= top - 8
        ]
        if len(bars) < 3 or abs(bars[0] - top) > 4 or np.diff(bars[:3]).max() > 70:
            return
        upper, bottom, lower = bars[:3]
        rails = [
            middle(v)
            for v in runs(self.mask[int((upper + bottom) / 2)])
            if 3 <= v[1] - v[0] <= 18 and middle(v) > center + 6
        ]
        if not rails:
            return
        right = min(rails, key=lambda x: abs(x - (2 * center - left)))
        if (
            abs((right - center) / (center - left) - 1) > 0.38
            or self.mask[int(bottom), int(left + 3) : int(right)].mean() < 0.95
        ):
            return
        span = next((v for v in runs(self.mask[int(lower)]) if v[0] < center < v[1]), None)
        if not span or span[0] > left - 2 or span[1] < right + 3:
            return
        self.measured = True
        for n in ids[5:7]:
            self.flag(n, 1, [right, bottom], '革', 'inner-corner', 6)
        for side in (0, 1):
            n = ids[7]
            # Adjacent strokes may touch the bar beyond its end. Only report
            # the lower bar when its marker is on a different horizontal level.
            self.flag(n, side, [self.points[n, side, 0], lower], '革', 'lower-bar', 6)

        # A broad, exposed vertical face at the right of the bar identifies
        # its terminal even when its marker is on the correct horizontal row.
        column = int((left + center) / 2)
        y0, y1 = next(v for v in runs(self.mask[:, column]) if v[0] <= lower < v[1])
        if y1 - y0 < 4:
            return
        ends = [v[1] for row in self.mask[y0:y1] for v in runs(row) if v[0] < center < v[1]]
        if len(ends) != y1 - y0:
            return
        cap = float(np.median(ends))
        if np.mean(abs(np.asarray(ends) - cap) <= 0.5) < 0.8 or cap < right + 4:
            return
        n = ids[7]
        target_x = cap - self.radii[n][1]
        if abs(self.points[n, 1, 1] - lower) < 4 and self.points[n, 1, 0] < target_x - 6:
            self.flag(n, 1, [target_x, lower], '革', 'bar-tip', 0)

    def inspect(self, components):
        for name, indices in components:
            ids = list(indices)
            size = len(ids)
            sub = BOXES.get((name, size))
            if sub is not None:
                self.box(name, ids[sub])
            if name in ('月', '肉', '⺼') and size == 4:
                self.moon(name, ids)
            elif name == '入' and size == 2:
                self.folded_cap(ids)
            elif name == '臣' and size == 7:
                self.inner_corner(ids)
            elif name == '革' and size == 9:
                self.leather(ids)
            elif name in ('冂', '冖', '宀') and size in (2, 3):
                self.roof(name, ids)
            elif name == '竹' and size == 6:
                self.bamboo(ids)
            elif name == '言' and size == 7:
                self.speech(ids)
        return list(self.findings.values())
