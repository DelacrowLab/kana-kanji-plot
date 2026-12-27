"""Map reviewed stroke endpoints onto horizontal text in an existing PNG."""
from functools import lru_cache

from fontTools.svgLib.path import parse_path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from catalog_data import HERE, bundled, load_catalog
from geometry import FRAME, SamplingPen
from winding_mask import winding_mask


@lru_cache(maxsize=1)
def _catalog():
    return load_catalog(HERE / 'combined.json')


def _gray(image):
    paper = Image.new('RGBA', image.size, 'white')
    paper.alpha_composite(image.convert('RGBA'))
    return np.asarray(paper.convert('L'))


def glyph_alpha(image, opacity):
    """Retain antialiasing when recoloring dark text on a light background."""
    gray = _gray(image).astype(float)
    ink = ink_mask(image)
    paper, black = np.median(gray[~ink]), np.median(gray[ink])
    strength = np.clip((paper-gray) / max(1, paper-black), 0, 1)
    # Ignore pale texture far from any stroke.
    strength[~ndi.binary_dilation(ink)] = 0
    return np.rint(strength * (255*opacity/100)).astype('uint8')


def ink_mask(image):
    gray = _gray(image)
    hist = np.bincount(gray.ravel(), minlength=256)
    count = np.cumsum(hist, dtype=float)
    sums = np.cumsum(hist * np.arange(256), dtype=float)
    valid = count * (count[-1] - count)
    if not valid.any():
        raise ValueError('文字と背景を分離できません')
    # Otsu threshold, including the darker intensity on a two-tone image.
    score = (sums * count[-1] - sums[-1] * count)**2 / np.maximum(valid, 1)
    return gray <= score.argmax()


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


def _split(mask, lines):
    """Split only on empty rows/columns. A glyph may span several ink runs."""
    rows = _runs(mask.any(axis=1))
    if len(rows) < len(lines) or len(rows) > 12 * len(lines):
        raise ValueError('画像と指定文字列の行を対応付けられません')

    def fit_line(top, bottom, line):
        band = mask[top:bottom]
        cols = _runs(band.any(axis=0))
        if not len(line) <= len(cols) <= 12*len(line):
            return None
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
                    _, y, _, v = _crop(local)
                    if min(u-x, v-y) < 3:
                        continue
                    stretch = (u-x)*extent[1]/((v-y)*extent[0])
                    if min(extent) >= 40 and not .55 <= stretch <= 1.8:
                        continue
                    score = _similarity(ref, local[y:v])
                    if score < .79:
                        continue
                    box = (int(x), y+top, int(u), v+top)
                    total = cost + 1 - score
                    if end not in choices or total < choices[end][0]:
                        choices[end] = total, boxes + [(char, box, score)]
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
            if 4 <= hi-lo <= 31:
                rows.append((.5*(lo+hi), y+.5))
    return np.asarray(rows).reshape(-1, 2)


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
                           & (np.abs(samples[:, 0]-p[k]) <= 5)]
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
        if allowed[0]:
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


def _register(ref, mask, points, radius):
    pad = 28
    source = np.pad(ref, pad)
    target = np.pad(mask, pad)
    room, features = _field(target)
    # Thicken/thin the reference for matching only. Never change the PNG.
    distances = ndi.distance_transform_edt(source) - ndi.distance_transform_edt(~source)
    count = int(target.sum())
    shift = np.partition(distances.ravel(), -count)[-count]
    match = distances >= np.clip(shift, -5, 5)
    _, model = _field(match)
    dy, dx = np.mgrid[-16:17:2, -16:17:2]
    weight = np.exp(-(dx**2+dy**2)/210.)[..., None]
    usable = ndi.maximum_filter(room, size=21)[tuple((points + pad).astype(int).T[::-1])]
    radius = min(radius, usable.min() - .75)
    if radius < 1:
        raise ValueError('指定した画の近くに十分な線幅がありません')
    result = []
    for x, y in points + pad:
        i, j = int(x), int(y)
        # A bounded search and displacement penalty keep a matched corner
        # from jumping to the next line or side of a junction.
        ys, xs = np.mgrid[j-10:j+11, i-10:i+11]
        keep = room[ys, xs] >= radius + .75
        xs, ys = xs[keep], ys[keep]
        if not len(xs):
            raise ValueError('画の近くに点を置く幅がありません')
        patch = features[ys[:, None, None]+dy, xs[:, None, None]+dx]
        delta = patch - model[j+dy, i+dx]
        cost = (weight*delta**2).sum(axis=(1, 2, 3))/weight.sum()
        cost += .065*((xs+.5-x)**2 + (ys+.5-y)**2)
        cost -= .12*np.minimum(room[ys, xs], 10)
        best = cost.argmin()
        result.append([xs[best]+.5, ys[best]+.5])
    return np.array(result) - pad, radius


def _choose(char, ink):
    # Only use an optional local font when it closely matches actual ink.
    # The input does not contain a font name and no font file is required.
    actual = _resize(ink, (160, 160))
    face, best = 'noto', 0.
    for key in ('noto', 'yu', 'hira'):
        item = _reference(char, key)
        if item is None:
            continue
        template = _resize(item[0], actual.shape)
        overlap = (actual & template).sum() / max(1, (actual | template).sum())
        if key == 'noto' or (overlap >= .85 and overlap > best + .025):
            face, best = key, overlap
    return face


def _fit(char, ink, face):
    model, relative, em, r = _reference(char, face)
    h, w = ink.shape
    scale = 192 / max(w, h)
    shape = (max(3, round(h*scale)), max(3, round(w*scale)))
    mask = _resize(ink, shape)
    ref = _resize(model, shape)
    radius = r * min(np.array([w, h])/em)
    minimum_radius = max(.75, radius*.50)
    points, fitted_radius = _register(ref, mask, relative * shape[::-1], radius * scale)
    radius = min(radius, fitted_radius/scale)
    directions, joint = _ends(model, relative, r)
    points = _align(mask, points, directions, fitted_radius, relative, joint)
    points *= np.array([w, h])/shape[::-1]
    # Keep one radius throughout a glyph. Constrain it by distinct nearby
    # ends, never by a shared joint. Do not shrink away a bad registration.
    i, j = np.triu_indices(len(points), 1)
    apart = np.linalg.norm((relative[i] - relative[j]) * em, axis=1)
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
    mask = ink_mask(image)
    chars = []
    for char, box, score in _split(mask, lines):
        x, y, u, v = box
        try:
            crop = mask[y:v, x:u]
            face = _choose(char, crop)
            if face != 'noto':
                score = _similarity(_reference(char, face)[0], crop)
            xy, radius = _fit(char, crop, face)
        except ValueError as exc:
            raise ValueError(f'「{char}」の照合に失敗しました: {exc}') from exc
        strokes = np.round((xy + [x, y]).reshape(-1, 4), 3)
        chars.append(dict(character=char, reference=face, box=box, strokes=strokes.tolist(),
                          radius=round(radius, 3), similarity=round(float(score), 4)))
    return dict(size=list(image.size), text=text, characters=chars, source=catalog['source'])
