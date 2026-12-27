"""Map reviewed stroke endpoints onto horizontal text in an existing PNG."""
from functools import lru_cache

from fontTools.svgLib.path import parse_path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

from catalog_data import HERE, bundled, load_catalog
from geometry import FRAME, SamplingPen
from winding_mask import winding_mask


@lru_cache(maxsize=1)
def _catalog():
    return load_catalog(HERE / 'combined.json')


def _coverage(image):
    """Estimate ink coverage relative to a predominantly uniform border.

    Premultiplication makes transparent pixels independent of hidden RGB.
    The largest channel difference (including alpha) works for either
    polarity and for foreground and paper of equal luminance.
    """
    pixels = np.asarray(image.convert('RGBA').convert('RGBa'))
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    paper = np.rint(np.median(border, axis=0)).astype(np.int16)
    delta = np.zeros(pixels.shape[:2], np.uint8)
    for channel, base in enumerate(paper):
        np.maximum(delta, np.abs(pixels[..., channel].astype(np.int16)-base),
                   out=delta, casting='unsafe')
    hist = np.bincount(delta.ravel(), minlength=256)
    count = np.cumsum(hist, dtype=float)
    sums = np.cumsum(hist * np.arange(256), dtype=float)
    valid = count * (count[-1] - count)
    if not valid.any():
        raise ValueError('文字と背景を分離できません')
    # Estimate full ink from the upper tail of the foreground, so thin
    # antialiased strokes are not mistaken for a solid color.
    score = (sums * count[-1] - sums[-1] * count)**2 / np.maximum(valid, 1)
    level = score.argmax()
    edge = np.max(np.abs(border.astype(np.int16)-paper), axis=1)
    noise = np.percentile(edge, 60)
    peak = np.searchsorted(count, count[-1] - .03*(count[-1]-count[level]))
    if peak < max(16, 3*noise):
        raise ValueError('文字と背景を分離できません')
    lut = np.clip((np.arange(256)-noise)/(peak-noise), 0, 1)
    return np.rint(lut*255).astype(np.uint8)[delta]


def glyph_alpha(image, opacity):
    strength = _coverage(image)
    strength[~ndi.binary_dilation(strength >= 128)] = 0
    return np.rint(strength * (opacity/100)).astype('uint8')


def ink_mask(image):
    return _coverage(image) >= 128


def _runs(projection):
    changes = np.flatnonzero(np.diff(np.r_[False, projection, False]))
    return changes.reshape(-1, 2)


def _crop(mask):
    y, x = np.where(mask)
    return int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1


@lru_cache(maxsize=256)
def _reference(char, face='noto'):
    glyph = (_catalog()['glyphs'][char] if face == 'noto' else
             bundled(char, face, HERE.parent / 'font-plots'))
    if glyph is None:
        return None
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    mask = winding_mask(pen.paths, FRAME * 2, 2)
    x, y, u, v = _crop(mask)
    # Coordinates are relative to the ink rectangle, not the em square.
    points = np.asarray(glyph['strokes']).reshape(-1, 2)
    size = np.array([u-x, v-y]) / 2
    radius = glyph.get('radii', [[_catalog()['radius']]])[0][0]
    return mask[y:v, x:u], (points - [x/2, y/2]) / size, size, radius


def _resize(mask, shape):
    return np.asarray(Image.fromarray(mask.astype('uint8') * 255).resize(
        tuple(shape[::-1]), Image.Resampling.BILINEAR)) >= 128


def _similarity(ref, mask):
    # Check correspondence in both directions. A single large black patch
    # must not be accepted just because it covers all reference strokes.
    a, b = (_resize(m, (80, 80)) for m in (ref, mask))
    if not (a.any() and b.any()):
        return 0.

    def coverage(source, target):
        d = ndi.distance_transform_edt(~target)[source]
        return np.exp(-.5 * (d/3)**2).mean()

    recall, precision = coverage(a, b), coverage(b, a)
    return .5*(recall + precision) if min(recall, precision) > .6 else 0.


def _components(band, length):
    """When projections overlap, cut between whole connected components.

    Sort by horizontal center. Only allow small overhangs, never cuts through
    a connected stroke or between vertically stacked parts of the same glyph.
    """
    labels, count = ndi.label(band, np.ones((3, 3)))
    if not length <= count <= 12*length:
        return None
    spans = np.array([(x.start, x.stop) for _, x in ndi.find_objects(labels)])
    order = np.argsort(spans.sum(axis=1), kind='stable')
    left, right = spans[order].T
    lo = np.minimum.accumulate(left[::-1])[::-1]
    hi = np.maximum.accumulate(right)
    cuts = np.flatnonzero(hi[:-1] - lo[1:] <= .15 * len(band)) + 1
    if len(cuts) < length-1:
        return None
    groups = np.zeros(count+1, dtype=np.int32)
    groups[order+1] = np.searchsorted(cuts, np.arange(count), side='right') + 1
    cols = np.column_stack((lo[np.r_[0, cuts]], hi[np.r_[cuts, count]-1]))
    return cols, groups[labels]


def _split(mask, lines):
    """Prefer empty rows/columns. A glyph may span several ink runs."""
    rows = _runs(mask.any(axis=1))
    if len(rows) < len(lines) or len(rows) > 12 * len(lines):
        raise ValueError('画像と指定文字列の行を対応付けられません')

    def fit_line(top, bottom, line):
        band = mask[top:bottom]
        cols = _runs(band.any(axis=0))
        if len(cols) > 12*len(line):
            return None
        if len(cols) >= len(line):
            result = partition(top, band, line, cols, None)
            if result is not None or len(line) == 1:
                return result
        fallback = _components(band, len(line))
        if fallback is not None:
            return partition(top, band, line, *fallback)
        return None

    def partition(top, band, line, cols, groups):
        # Keep the best partition ending at each gap. Empty columns can also
        # occur inside e.g. 川, so simply taking the largest gaps is unsafe.
        best = {0: (0., [])}
        for i, char in enumerate(line):
            ref, _, extent, _ = _reference(char)
            choices = {}
            for start, (cost, boxes) in best.items():
                limit = min(start+12, len(cols) - (len(line)-i-1))
                for end in range(start+1, limit+1):
                    x, u = cols[start, 0], cols[end-1, 1]
                    local = band[:, x:u]
                    if groups is not None:
                        ids = groups[:, x:u]
                        local = (ids > start) & (ids <= end)
                    left, y, right, v = _crop(local)
                    if left or right != u-x:
                        local = local[:, left:right]
                        x, u = x+left, x+right
                    if min(u-x, v-y) < 3:
                        continue
                    stretch = (u-x)*extent[1]/((v-y)*extent[0])
                    if min(extent) >= 40 and not .55 <= stretch <= 1.8:
                        continue
                    score = _similarity(ref, local[y:v])
                    # Some kana connect differently across fonts. A failed
                    # Noto match should not discard a strong local match.
                    if score < .79:
                        for face in ('yu', 'hira'):
                            item = _reference(char, face)
                            if item is not None:
                                score = max(score, _similarity(item[0], local[y:v]))
                        if score < .79:
                            continue
                    box = (int(x), y+top, int(u), v+top)
                    total = cost + 1 - score
                    if end not in choices or total < choices[end][0]:
                        owned = local[y:v] if groups is not None else None
                        choices[end] = total, boxes + [(char, box, owned)]
            best = choices
        return best.get(len(cols))

    best = {0: (0., [])}
    for i, line in enumerate(lines):
        choices = {}
        for start, (cost, boxes) in best.items():
            limit = min(start+12, len(rows) - (len(lines)-i-1))
            for end in range(start+1, limit+1):
                if i == len(lines)-1 and end != len(rows):
                    continue
                result = fit_line(int(rows[start, 0]), int(rows[end-1, 1]), line)
                if result is not None:
                    total, fitted = result
                    if end not in choices or cost + total < choices[end][0]:
                        choices[end] = cost + total, boxes + fitted
        best = choices
    if len(rows) not in best:
        raise ValueError('画像と指定文字列の配置が合いません。改行・字数・字間を確認してください')
    return best[len(rows)][1]


def _ends(model, relative, r):
    angles = np.arange(72) * (np.pi/36)
    rays = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    src = np.pad(model, 40)
    xy = relative * model.shape[::-1] + 40
    # An exposed cap has ink on one side only at a few radii from its
    # endpoint. Two arms, even at a right angle, denote a joint.
    ring = (xy[:, None, :] + rays * (r*6)).astype(int)
    filled = src[ring[..., 1], ring[..., 0]]
    inward = filled @ rays
    lengths = np.linalg.norm(inward, axis=1)
    directions = inward / np.maximum(lengths[:, None], .001)
    near_edge = ndi.map_coordinates(ndi.distance_transform_edt(src), xy.T[::-1]-.5, order=1)
    keep = ((lengths > .65 * filled.sum(axis=1)) & (near_edge < r*2+1.6)
            & (filled.sum(axis=1) >= 7))
    # The ends of adjacent strokes can refer to the very same corner.
    distance = np.linalg.norm(xy[:, None] - xy, axis=2)
    joint = (distance < 1.2*r).sum(axis=1) > 1
    return directions * (keep & ~joint)[:, None], joint


def _axis_centers(mask):
    # Look for repeated column/row midpoints on straight stems, including
    # the visible segments just outside a crossing.
    rows = []
    for y, line in enumerate(mask):
        for lo, hi in _runs(line):
            if 4 <= hi-lo <= 56:
                rows.append((.5*(lo+hi), y+.5, hi-lo))
    return np.asarray(rows).reshape(-1, 3)


def _align(mask, points, directions, radius, relative, joint):
    room = ndi.distance_transform_edt(np.pad(mask, 16))

    def clearance(xy):
        return ndi.map_coordinates(room, (xy+15.5).T[::-1], order=1)

    for k in (0, 1):
        samples = _axis_centers(mask if not k else mask.T)
        for p, d in zip(points, directions):
            if abs(d[k]) > .5:
                continue
            near = samples[(np.abs(samples[:, 1]-p[1-k]) <= 20)
                           & (np.abs(samples[:, 0]-p[k]) <= np.maximum(5, samples[:, 2]*.18))]
            if len(near) >= 4:
                x = np.median(near[:, 0])
                if (np.abs(near[:, 0]-x) <= .8).sum() >= max(4, .6*len(near)):
                    q = p.copy()
                    q[k] = x
                    if clearance(q[None, :])[0] >= radius+.65:
                        p[k] = x
                        if d.any():
                            d[k] = 0
                            d[1-k] = np.sign(d[1-k])
    for p, d in zip(points, directions):
        if not d.any():
            continue
        q = p - np.arange(0, 5.1, .25)[:, None]*d
        allowed = clearance(q) >= radius+.75
        # A cap in the reference may be a join in this font. If ink
        # continues beyond our search, do not push blindly into the join.
        if allowed[0] and (not allowed[-1] or clearance((q[-1]-d*(radius+1))[None])[0] < 1):
            p[:] = q[np.cumprod(allowed).sum()-1]
    # Preserve a common corner in the output even if adjacent source
    # measurements differ by a fraction of a reference dot.
    for i in np.where(joint)[0]:
        take = joint & (np.linalg.norm((relative - relative[i])*mask.shape[::-1], axis=1) < radius*.65)
        center = points[take].mean(axis=0)
        if clearance(center[None, :])[0] >= radius+.65:
            points[take] = center
    return points


def _field(mask):
    room = ndi.distance_transform_edt(mask)
    # A bounded signed distance also accounts for white space on both sides
    # of a stroke. The local gradient distinguishes perpendicular edges.
    field = np.clip(room - ndi.distance_transform_edt(~mask), -11, 11)
    gy, gx = np.gradient(ndi.gaussian_filter(field, 1.5))
    return room, np.stack((field, 4*gx, 4*gy), axis=-1)


def _weight_match(ref, mask):
    """Adjust weight in a padded image, then refit the ink box.

    Dilation alone moves a heavy face's outer edges outside the target box.
    Carry the same change of coordinate system through to the endpoints.
    """
    size = np.array(ref.shape[::-1])
    # Very short or narrow ink boxes are already stretched to full width.
    if min(size) < 36:
        return ref, np.zeros(2), size
    pad = 10
    src = np.pad(ref, pad)
    field = ndi.distance_transform_edt(src) - ndi.distance_transform_edt(~src)
    count = int(mask.sum())
    if not count:
        raise ValueError('画を識別できません')
    level = np.clip(np.partition(field.ravel(), -count)[-count], -8, 4)
    if abs(level) <= 1:
        return ref, np.zeros(2), size
    weighted = field >= level
    x, y, u, v = _crop(weighted)
    if min(u-x, v-y) < min(size)*.85:
        return ref, np.zeros(2), size
    return (_resize(weighted[y:v, x:u], ref.shape), np.array([pad-x, pad-y]),
            np.array([u-x, v-y]))


def _islands(ref, mask, points):
    """Map disconnected short strokes one-to-one, e.g. two voicing marks."""
    def parts(bitmap):
        labels, count = ndi.label(bitmap, np.ones((3, 3)))
        if count < 2 or count > 48:
            return None
        boxes = np.array([[x.start, y.start, x.stop, y.stop]
                          for y, x in ndi.find_objects(labels)])
        return labels, (boxes[:, 2:]+boxes[:, :2])/2, boxes[:, 2:]-boxes[:, :2]

    source, target = parts(ref), parts(mask)
    if source is None or target is None:
        return {}
    labels, src, sizes = source
    actual, dst, extents = target
    distance = np.linalg.norm(src[:, None]-dst, axis=2)
    change = np.linalg.norm(sizes[:, None]-extents, axis=2)
    assigned = labels[tuple(points.astype(int).T[::-1])] - 1
    anchors = {}
    for i, j in zip(*linear_sum_assignment(distance + .5*change)):
        if distance[i, j] > 36 or change[i, j] > 32 or max(sizes[i]) > 95:
            continue
        # A voicing mark can merge into a longer stroke in bold faces.
        # Such a component cannot anchor that stroke on its own.
        if not .72 <= max(extents[j])/max(sizes[i]) <= 1.32:
            continue
        pair = np.flatnonzero(assigned == i)
        if len(pair) != 2 or pair[0]//2 != pair[1]//2:
            continue
        for index in pair:
            # Fit each end to the corresponding part's box, even if the
            # font changed the angle or spacing of its voicing marks.
            center = dst[j] + (points[index]-src[i])*extents[j]/sizes[i]
            anchors[index] = center, actual, j+1
    return anchors


def _register(ref, mask, points, radius):
    pad = 36
    match, shift, extent = _weight_match(ref, mask)
    # Correct the template before comparing neighborhoods. The offset
    # caused by extra weight is largest near the outermost strokes.
    scale = np.array(mask.shape[::-1])/extent
    centers = (points+shift)*scale + pad
    room, features = _field(np.pad(mask, pad))
    _, model = _field(np.pad(match, pad))
    dy, dx = np.mgrid[-15:16:3, -15:16:3]
    weight = np.exp(-(dx**2+dy**2)/210.)[..., None]
    weight = (weight/weight.sum()).astype(np.float32)
    model, features = model.astype(np.float32), features.astype(np.float32)
    anchors = _islands(ref, mask, points)
    candidates = []
    for index, (x, y) in enumerate(centers):
        i, j = int(x), int(y)
        if index in anchors:
            center, labels, component = anchors[index]
            x, y = centers[index] = center + pad
        cx, cy = int(x), int(y)
        ys, xs = np.mgrid[cy-15:cy+16, cx-15:cx+16]
        # Score shape before deciding the common radius: a thin stroke
        # must compete even when a thicker neighboring stroke is available.
        keep = room[ys, xs] >= 1.5
        if index in anchors:
            rows, cols = ys[keep]-pad, xs[keep]-pad
            keep[keep] = labels[rows, cols] == component
        xs, ys = xs[keep], ys[keep]
        if not len(xs):
            raise ValueError('画の近くに点を置く幅がありません')
        patch = features[ys[:, None, None]+dy, xs[:, None, None]+dx]
        delta = patch - model[j+dy, i+dx]
        cost = (weight*delta**2).sum(axis=(1, 2, 3))
        penalty = .45 if index in anchors else .055
        cost += penalty*((xs+.5-x)**2 + (ys+.5-y)**2)
        cost += 2*np.maximum(0, radius+.65-room[ys, xs])**2
        positions = np.column_stack((xs+.5, ys+.5))
        candidates.append((positions, cost))

    # A nearby group of strokes usually moves together. Estimate translation
    # without the point being scored, limiting the influence of outliers.
    offsets = np.array([q[c.argmin()] for q, c in candidates]) - centers
    distances = np.linalg.norm(centers[:, None] - centers, axis=2)
    weights = np.exp(-.5*(distances/42)**2)
    np.fill_diagonal(weights, 0)
    predicted = centers + weights @ np.clip(offsets, -8, 8) / (weights.sum(axis=1, keepdims=True)+.5)
    result = []
    for (q, cost), p in zip(candidates, predicted):
        cost += .07*np.minimum(((q-p)**2).sum(axis=1), 100)
        result.append(q[cost.argmin()])
    return np.array(result) - pad


def _choose(char, ink):
    # A high fixed overlap threshold discards the right reference for
    # thin text, hinting or a small change in the shape of the strokes.
    actual = _resize(ink, (128, 128))
    distance = ndi.distance_transform_edt(~actual)
    choice, best = None, -1.
    for key in ('noto', 'yu', 'hira'):
        item = _reference(char, key)
        if item is None:
            continue
        similarity = _similarity(item[0], ink)
        if similarity < .79:
            continue
        template = _resize(item[0], actual.shape)
        overlap = (actual & template).sum() / max(1, (actual | template).sum())
        expected = (item[1]*actual.shape[::-1]).astype(int)
        misses = distance[tuple(expected.T[::-1])]
        score = similarity + .3*overlap - .008*max(0, misses.max()-4)
        if choice is None or (overlap >= .46 and score > best + .01):
            choice, best = (key, similarity), score
    if choice is None:
        raise ValueError('輪郭が一致する見本がありません')
    return choice


def _refine_native(ink, points, radius):
    """Keep a subpixel center clear of native pixel corners, on its own stroke."""
    result = points.copy()
    # Work only inside a small, connected neighborhood. A shift cannot
    # cross a blank pixel to a second stroke.
    for i, p in enumerate(points):
        if _clearance(ink, [p]) >= radius+.01:
            continue
        step = min(.99, max(.55, radius*.5))
        grid = np.linspace(-step, step, 7)
        yy, xx = np.meshgrid(grid, grid)
        delta = np.column_stack((xx.ravel(), yy.ravel()))
        delta = delta[np.linalg.norm(delta, axis=1) <= step+.001]
        q = p+delta
        clear = np.array([_clearance(ink, [pos]) for pos in q])
        distance = np.linalg.norm(delta, axis=1)
        cost = np.minimum(clear, radius+.03) - .22*distance
        result[i] = q[cost.argmax()]
    return result


def _fit(char, ink, face, strength=None):
    model, relative, em, r = _reference(char, face)
    h, w = ink.shape
    scale = 192 / max(w, h)
    shape = (max(3, round(h*scale)), max(3, round(w*scale)))
    # Preserve antialiasing until after resizing the native bitmap.
    if strength is None:
        strength = ink.astype(np.uint8)*255
    mask = np.asarray(Image.fromarray(strength).resize(
        shape[::-1], Image.Resampling.BILINEAR)) >= 128
    ref = _resize(model, shape)
    radius = max(.55, r * min(np.array([w, h])/em))
    minimum_radius = max(.45, radius*.50)
    points = _register(ref, mask, relative * shape[::-1], radius * scale)
    directions, joint = _ends(model, relative, r)
    aligned = _align(mask, points.copy(), directions, radius * scale, relative, joint)
    # Local snapping must not collapse separate starts onto a shared axis.
    # Revert both ends of a conflict to the unaligned patch estimates.
    i, j = np.triu_indices(len(points), 1)
    apart = np.linalg.norm((relative[i] - relative[j]) * em, axis=1)
    before = np.linalg.norm(points[i]-points[j], axis=1)
    after = np.linalg.norm(aligned[i]-aligned[j], axis=1)
    collapsed = (apart > r) & (after < .8*before)
    restore = np.union1d(i[collapsed], j[collapsed])
    aligned[restore] = points[restore]
    aligned *= np.array([w, h])/shape[::-1]
    points = _refine_native(ink, aligned, radius)
    # Pixel-corner corrections can squeeze the two ends of a tiny stroke.
    native_gap = np.linalg.norm(aligned[i]-aligned[j], axis=1)
    squeezed = ((apart > r) & (native_gap >= radius)
                & (np.linalg.norm(points[i]-points[j], axis=1) < radius))
    restore = np.union1d(i[squeezed], j[squeezed])
    points[restore] = aligned[restore]
    # Keep one radius throughout a glyph. Constrain it by distinct nearby
    # ends, never by a shared joint. Do not shrink away a bad registration.
    gap = np.linalg.norm(points[i] - points[j], axis=1)
    if np.any((apart > r) & (gap < radius)):
        raise ValueError('異なる端点が重なっています')
    separate = gap[apart > r]
    if separate.size:
        # Spacing is cosmetic. A short stroke can leave less than 1.5px
        # between the dots while still fitting both at the minimum size.
        radius = min(radius, max(minimum_radius, radius*.65, (separate.min()-1.5)/2))
    # Check at native resolution. Each white pixel occupies its whole unit
    # square; also include the outside of the crop at border contacts.
    radius = min(radius, _clearance(ink, points) - .01)
    if radius < minimum_radius:
        raise ValueError('画が細すぎるか輪郭が一致しません')
    return points, radius


def _clearance(mask, points):
    margin = max(2, int(max(mask.shape)/15))
    best = float(margin)
    for x, y in points:
        left, top = int(x)-margin, int(y)-margin
        best = min(best, x, y, mask.shape[1]-x, mask.shape[0]-y)
        x0, y0 = max(0, left), max(0, top)
        dy, dx = np.where(~mask[y0:int(y)+margin+1, x0:int(x)+margin+1])
        if len(dy):
            distances = np.hypot(np.maximum(abs(dx+x0+.5-x)-.5, 0),
                                 np.maximum(abs(dy+y0+.5-y)-.5, 0))
            best = min(best, distances.min())
    return best


def map_text(image, text):
    lines = text.replace('\r\n', '\n').split('\n')
    if not all(lines):
        raise ValueError('空の行は指定できません')
    catalog = _catalog()
    missing = ''.join(dict.fromkeys(c for c in ''.join(lines) if c not in catalog['glyphs']))
    if missing:
        raise ValueError(f'画像照合用の字形がありません: {missing}')
    coverage = _coverage(image)
    mask = coverage >= 128
    chars = []
    for char, box, owned in _split(mask, lines):
        x, y, u, v = box
        try:
            crop = mask[y:v, x:u] if owned is None else owned
            strength = coverage[y:v, x:u]
            if owned is not None:
                strength = np.where(ndi.binary_dilation(crop), strength, 0)
            face, score = _choose(char, crop)
            xy, radius = _fit(char, crop, face, strength)
        except ValueError as exc:
            raise ValueError(f'「{char}」の照合に失敗しました: {exc}') from exc
        strokes = np.round((xy + [x, y]).reshape(-1, 4), 3)
        chars.append(dict(character=char, reference=face, box=box, strokes=strokes.tolist(),
                          radius=round(radius, 3), similarity=round(float(score), 4)))
    return dict(size=list(image.size), text=text, characters=chars, source=catalog['source'])
