"""Match 令's last two strokes when the printed form has a hook and a vertical stem."""
import numpy as np
from scipy.ndimage import label

from alignment import disk_fits
from unreviewed_geometry import bands
from winding_mask import winding_mask


def hook_and_stem(mask, start, radius):
    """Require one top bar, two straight legs and a left-facing hook on the shorter leg."""
    components, _ = label(mask)
    x, y = np.floor(2 * np.asarray(start)).astype(int)
    if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]) or not components[y, x]:
        return None
    ys, xs = np.where(components == components[y, x])
    x0, y0 = xs.min(), ys.min()
    shape = components[y0:ys.max()+1, x0:xs.max()+1] == components[y, x]
    height, width = shape.shape
    if min(width, height) < 10 * radius:
        return None
    sections = [bands(shape[int(fraction * height)]) for fraction in (.32, .42, .52)]
    if any(len(section) != 2 for section in sections):
        return None
    centers = np.array(sections).mean(axis=2)
    if np.ptp(centers, axis=0).max() > 4:
        return None
    stem, right = np.median(centers, axis=0)
    gap = right - stem
    upper = bands(shape[:, int((stem + right) / 2)])
    if not len(upper):
        return None
    bar = upper[0]
    if bar[0] > .1 * height or bar[1] > .3 * height or gap < 6 * radius:
        return None
    stem_bands = bands(shape[:, int(stem)])
    if len(stem_bands) != 1 or stem_bands[0, 1] < .92 * height:
        return None
    # Below the bar, only the right leg may reach back into the gap.
    split = int(stem + .25 * gap)
    hy, hx = np.where(shape[int(.34 * height):, split:])
    if not len(hx) or int(.34 * height) + hy.max() >= height - 2 * radius:
        return None
    edge = split + hx.min()
    if right - edge <= 2 * radius:
        return None
    hook = bands(shape[:, int(min(edge + 2 * radius + 1, right - 2 * radius))])
    if len(hook) != 2 or hook[-1, 0] < .34 * height:
        return None
    # Raster bounds use half units. Leave one marker radius inside exposed ends.
    targets = np.array([[edge + 2 * (radius + .2), hook[-1].mean()],
                        [stem, bar.mean()], [stem, stem_bands[0, 1] - 2 * (radius + .14)]])
    return (targets + [x0, y0]) / 2


def align_rei(glyph, groups, contours, ink, trace):
    changed = False
    for name, ids in groups:
        if name != '令' or len(ids) != 5:
            continue
        fourth, fifth = ids[-2:]
        radius = glyph['radii'][fourth][1]
        if any(r != radius for r in glyph['radii'][fifth]):
            continue
        mask = winding_mask(contours, 480, 2)
        targets = hook_and_stem(mask, glyph['strokes'][fourth][:2], radius)
        if targets is None:
            continue
        # Preserve a measured hook tip if it had been assigned to the fifth stroke.
        old_tip = np.array(glyph['strokes'][fifth][:2])
        if np.linalg.norm(old_tip - targets[0]) < radius and disk_fits(ink, old_tip, radius, margin=0):
            targets[0] = old_tip
        updates = []
        for (n, side), target in zip([(fourth, 1), (fifth, 0), (fifth, 1)], targets):
            start = 2 * side
            if np.linalg.norm(target - glyph['strokes'][n][start:start+2]) <= max(radius, 3.6):
                continue
            target = target.round(2)
            if not disk_fits(ink, target, radius, margin=.02):
                steps = np.arange(-4, 4.01, .1)
                options = (target + np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)).round(2)
                safe = options[ink.room(options) >= radius + .04]
                if not len(safe):
                    break
                target = safe[np.argmin(np.linalg.norm(safe - target, axis=1))]
            if np.linalg.norm(target - glyph['strokes'][n][start:start+2]) > max(radius, 3.6):
                updates.append((n, side, target.tolist()))
        else:
            for n, side, point in updates:
                glyph['strokes'][n][2*side:2*side+2] = point
                glyph.get('originalPoints', {}).pop(2*n+side, None)
                if trace is not None:
                    trace[n][side] = 'component-end'
            changed |= bool(updates)
    return changed
