"""指定したフォントまたはPNGの字形に合わせて、かな・漢字の始点と終点を推定する。"""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import re
import sys
import unicodedata
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from fontTools.svgLib.path import parse_path
from fontTools.ttLib import TTFont, TTLibError
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from alignment import crossing, disk_fits
from containment import InkBoundary, RADIUS
from geometry import FRAME, SamplingPen, SkeletonGraph, fit_reference, polygon_area, thin, traced_route
from joyo import COMPONENTS, SOURCES, reviewed_strokes
from kanjivg_source import read_stroke_record
from jis import apply_reviewed_centers
from stroke_axis import apply_calibrated_points, center_stroke_axes, component_records
from font_components import fit_component_ends
from car_bamboo import measure_groups
from kanji import compute_character, winding_parts
from marker_counts import inspect_markers
from winding_mask import winding_mask
from jis_catalog import level_one, level_two
from stroke_checks import check_character
from unreviewed_geometry import center_falling_tip, separate_lower_bar
from plot_groups import read_groups
from rei_component import align_rei
from precompute import Builder, HERE, fit_kana, read_json


@lru_cache(maxsize=1)
def jis_reviews():
    return {**read_json(SOURCES / 'jis-reviewed.json'), **read_json(SOURCES / 'jis2-reviewed.json')}


@lru_cache(maxsize=1)
def gothic_reviews():
    return read_json(SOURCES / 'gothic-reviewed.json')


def font_weight(font, requested):
    axes = {a.axisTag: a for a in font['fvar'].axes} if 'fvar' in font else {}
    if 'wght' in axes:
        axis = axes['wght']
        weight = axis.defaultValue if requested is None else requested
        if not axis.minValue <= weight <= axis.maxValue:
            raise ValueError(f'wght は {axis.minValue:g}〜{axis.maxValue:g} の範囲で指定してください')
        return weight
    if requested is not None:
        raise ValueError('このフォントには可変ウェイトの wght 軸がありません')
    return None


def center_stem_entrance(glyph, stroke, mask, ink):
    """A flared Mincho cap can attract a tip to the side of the vertical stem."""
    x, y = glyph['strokes'][stroke][:2]
    if int(y) + 12 >= FRAME:
        return
    bands = []
    for offset in (0, 6, 9, 12):
        row = mask[int(y) + offset]
        edges = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
        near = [band for band in edges if band[0] - 4 <= x <= band[1] + 4]
        if len(near) != 1:
            return
        bands.append(near[0])
    widths = np.diff(bands, axis=1).ravel()
    centers = np.mean(bands[1:], axis=1)
    target = np.array([np.median(centers), y])
    if (widths[0] >= 1.35 * max(widths[1:]) and np.ptp(centers) <= 1.5
            and abs(x - target[0]) >= .25 * np.median(widths[1:])
            and disk_fits(ink, target, glyph['radii'][stroke][0])):
        glyph['strokes'][stroke][:2] = target.tolist()


def fit_person_branch(glyph, mask, ink):
    """Recover a right fall that the matcher placed on the detached left leg of 人."""
    start = np.asarray(glyph['strokes'][1][:2])

    def legs(row):
        edges = np.flatnonzero(np.diff(np.r_[False, mask[row], False])).reshape(-1, 2)
        return edges if len(edges) == 2 else None

    y = int(np.floor(start[1]))
    pair = legs(y)
    if pair is None or not pair[0, 0] <= start[0] < pair[0, 1]:
        return
    # Follow the open gap up from the false endpoint until both legs join.
    while y > 0 and (above := legs(y - 1)) is not None:
        if np.any(np.maximum(pair[:, 0], above[:, 0]) >= np.minimum(pair[:, 1], above[:, 1])):
            raise ValueError('左右の払いを合流位置まで追跡できません')
        pair = above
        y -= 1
    x = (pair[0, 1] + pair[1, 0]) / 2
    radius = glyph['radii'][1][0]
    # Approach from above the cusp. For overlapping outlines the disk may
    # cross an interior contour, so check the exposed edges of the filled union.
    for depth in np.arange(.5, 2*radius + 4, .25):
        center = np.array([x, y - depth])
        if y > 0 and mask[y-1, int(x)] and disk_fits(ink, center, radius):
            glyph['strokes'][1][:2] = center.tolist()
            return
    raise ValueError('右払いの分岐に点が収まりません')


def fit_junction_disk(ink, center, radius, margin=.16):
    if disk_fits(ink, center, radius, margin=margin):
        return center
    # The centerline is pixel-based. Search only the immediate neighborhood
    # of this junction and verify clearance on the actual outline.
    limit = min(2.0, radius)
    axis = np.arange(-2, 2.01, .25)
    offsets = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    lengths = np.linalg.norm(offsets, axis=1)
    nearby = offsets[lengths <= limit]
    candidates = center + nearby
    safe = ink.room(candidates) >= radius + margin
    if np.any(safe):
        idx = np.argmin(np.linalg.norm(nearby[safe], axis=1))
        return candidates[safe][idx]
    return None


def fit_ei_junctions(glyph, contours, ink):
    """Locate the two junctions of 永 when the stem and both right arms share one outline."""
    stem, sweep, fall = (np.reshape(glyph['strokes'][i], (2, 2)) for i in (1, 3, 4))
    tips = np.array([fall[1], stem[0], stem[1], sweep[0]])
    owners = [part for part in winding_parts(contours)
              if (InkBoundary(part, find_faces=False).room(tips) >= 0).all()]
    if len(owners) != 1:
        return
    mask = winding_mask(owners[0], FRAME, 1)
    graph = SkeletonGraph(thin(mask), owners[0], mask)
    root, *ends = [int(np.argmin(np.linalg.norm(graph.points - tip, axis=1))) for tip in tips]
    parents = graph.shortest_tree(root, np.ones(len(graph.points)))
    if any(parents[i] < 0 for i in ends):
        return
    top, bottom, upper_right = [traced_route(i, root, parents)[::-1] for i in ends]

    def junction(other):
        shared = [a for a, b in zip(top, other) if a == b]
        if not shared or len(shared) == min(len(top), len(other)):
            return None
        return graph.points[shared[-1]] + .5

    # Follow the centerlines from the right fall's tip. The upper-right
    # stroke joins it first; the upright stem joins it farther up and left.
    start, end = junction(bottom), junction(upper_right)
    if start is None or end is None or not np.all(end - start > 2):
        return
    start = fit_junction_disk(ink, start, glyph['radii'][4][0])
    end = fit_junction_disk(ink, end, glyph['radii'][3][1])
    if start is not None and end is not None and np.all(end - start > 2):
        glyph['strokes'][4][:2] = start.tolist()
        glyph['strokes'][3][2:] = end.tolist()


def fit_box_end(glyph, mask, ink):
    """Follow the right upright of 口 below the closing bar if it protrudes."""
    left, _, right, bar_y = glyph['strokes'][2]
    end = np.array(glyph['strokes'][1][2:])
    radius = glyph['radii'][1][1]
    if np.linalg.norm(end - (right, bar_y)) > radius + 1 or right <= left:
        return
    middle = round((left + right) / 2)
    bar = np.flatnonzero(mask[:, middle])
    if not len(bar):
        return
    rows, cols = np.nonzero(mask[bar[-1]+1:, middle:])
    if not len(rows) or min(rows) != 0 or np.ptp(cols) > (right-left)/4:
        return
    bottom = bar[-1] + 2 + max(rows)
    if bottom - bar[-1] < radius + 2:
        return
    for y in np.arange(bottom-radius, bar[-1], -.25):
        xs = cols[rows == int(y) - bar[-1] - 1]
        if len(xs) and np.all(np.diff(xs) == 1):
            probe = middle + (xs[0]+xs[-1]+1)/2
            walls = crossing(ink, [probe, y], 0)
            if walls is None:
                continue
            target = np.round([np.mean(walls), y], 2)
            if abs(target[0] - right) <= radius+2 and disk_fits(ink, target, radius, margin=.02):
                glyph['strokes'][1][2:] = target.tolist()
                return


def normalize_kana_input(text):
    # NFC on the whole string would also fold compatibility kanji such as 神.
    full_width = re.sub(r'[\uff66-\uff9f]+', lambda m: unicodedata.normalize('NFKC', m[0]), text)
    return re.sub(r'[ぁ-ゖゝァ-ヺヽ][\u3099\u309a]', lambda m: unicodedata.normalize('NFC', m[0]), full_width)


@lru_cache(maxsize=1)
def published_kanji():
    common = read_json(SOURCES / 'joyo-catalog.json')['entries']
    return set(level_one() + level_two()) | {entry['character'] for entry in common}


@lru_cache(maxsize=1)
def published_outlines():
    # Keep fingerprints only. The same character in another font can be fitted.
    hashes = {}
    for layer in ('combined', 'joyo-glyphs', 'jis-glyphs', 'jis2-glyphs'):
        glyphs = read_json(HERE / (layer + '.json'))['glyphs']
        hashes.update((c, hashlib.sha256(g['outline'].encode()).digest()) for c, g in glyphs.items())
    return hashes


def published_shape(character, outline):
    return (character in published_kanji() and
            published_outlines().get(character) == hashlib.sha256(outline.encode()).digest())


def introduces_overlap(before, after, radii):
    a, b = np.triu_indices(radii.size, 1)
    points = np.asarray(before).reshape(-1, 2)
    changed = np.asarray(after).reshape(-1, 2)
    limit = radii.ravel()[a]+radii.ravel()[b]
    separate = np.linalg.norm(points[a]-points[b], axis=1) >= limit
    return np.any(separate & (np.linalg.norm(changed[a]-changed[b], axis=1) < limit))


def review_signature(glyph, commands):
    """Bind a human-reviewed finding to this exact outline, pen source and plot."""
    digest = hashlib.sha256(glyph['outline'].encode())
    digest.update(json.dumps(commands, ensure_ascii=False).encode())
    for numbers in (glyph['strokes'], glyph.get('radii', [[RADIUS, RADIUS]] * len(commands))):
        digest.update(np.asarray(numbers, dtype='<f8').tobytes())
    return digest.hexdigest()


def remaining_findings(issues, review, glyph, commands):
    if not review or not issues or review['signature'] != review_signature(glyph, commands):
        return issues
    accepted = {(kind, tuple(numbers)) for kind, numbers in review['issues']}
    return [issue for issue in issues if issue not in accepted]


def review_fit(character, outline, commands, types, boxes, glyph, trace, ink, locked):
    strokes = glyph['strokes']
    roofs = [ids for name, ids in boxes if name == '冖']
    def findings(rows):
        return check_character(commands, rows, roofs, check_spacing=True, check_direction=True)

    issues = findings(strokes)
    paired = [ids for kind, ids in issues if kind == 'duplicate-pair' and ('horizontal-order', ids) in issues]
    ends = [i for i, kind in enumerate(types) if kind.startswith('㇏')
            and trace[i][1] in ('face', 'tip', 'projected', 'stroke-axis')]
    if not (paired or ends):
        return issues
    if published_shape(character, glyph['outline']):
        return issues
    contours = outline.contours
    paths = fit_reference(commands, contours)
    radii = np.array(glyph.get('radii', [[RADIUS, RADIUS]] * len(strokes)))
    protected = set(locked) | {int(k) for k in glyph.get('originalPoints', {})}
    if paired:
        mask = winding_mask(contours, FRAME, 1)
        for pair in paired:
            i = pair[1]-1
            if protected.intersection((2*i, 2*i+1)):
                continue
            trial = separate_lower_bar(paths, strokes, pair, radii[i], mask, ink)
            if trial is not None:
                rows = strokes.copy()
                for j, row in trial.items():
                    rows[j] = row
                moved = [(j, side, np.array(row[k:k+2])) for j, row in trial.items()
                         for side, k in enumerate((0, 2)) if row[k:k+2] != strokes[j][k:k+2]]
                if any(2*j+side in protected or not disk_fits(ink, xy, radii[j, side])
                       for j, side, xy in moved):
                    continue
                remaining = findings(rows)
                if (set(remaining) < set(issues) and ('duplicate-pair', pair) not in remaining
                        and not introduces_overlap(strokes, rows, radii)):
                    strokes[:] = rows
                    issues = remaining
    if ends:
        parts = [(c, c.min(0), c.max(0), InkBoundary([c], find_faces=False))
                 for c in contours if polygon_area(c) > 0]
        points = np.asarray(strokes).reshape(-1, 2).copy()
        for i in ends:
            index = 2*i+1
            if index in protected:
                continue
            target = center_falling_tip(points[index], radii[i, 1], paths[i], parts, contours, ink,
                                        np.delete(points, index, axis=0), np.delete(radii.ravel(), index))
            if target is not None:
                rows = strokes.copy()
                rows[i] = [*strokes[i][:2], *target.tolist()]
                remaining = findings(rows)
                if set(remaining) <= set(issues):
                    strokes[i] = rows[i]
                    points[index] = target
                    issues = remaining
    return issues


@lru_cache(maxsize=1)
def common_reviews():
    return reviewed_strokes()


def calibrated_component_points(character, glyph, ink, trace, *, members=None):
    apply_calibrated_points(component_records().get(character), glyph, ink, trace, members=members)


def component_targets(previous, radii, proposal, corners, ink):
    fitted = previous.copy()
    for index, point in proposal.items():
        target = fit_junction_disk(ink, point, radii[index])
        if target is None:
            target = fit_junction_disk(ink, point, radii[index], margin=.02)
        if target is None:
            return None
        fitted[index] = np.round(target, 2)
        if not disk_fits(ink, fitted[index], radii[index], margin=0):
            return None
    # Exact common corners within the component are intentional.
    for i in proposal:
        gap = np.linalg.norm(fitted-fitted[i], axis=1)
        old_gap = np.linalg.norm(previous-previous[i], axis=1)
        new = (old_gap >= radii+radii[i]) & (gap < radii+radii[i])
        if any(i not in corners or j not in corners or gap[j] > .1 for j in np.flatnonzero(new)):
            return None
    return fitted


def fit_car_bamboo(glyph, contours, commands, types, components, trace, ink):
    strokes = glyph['strokes']
    radii = np.ravel(glyph['radii'])
    for proposal, corners in measure_groups(glyph, contours, commands, types, components):
        fitted = component_targets(np.asarray(strokes).reshape(-1, 2), radii, proposal, corners, ink)
        if fitted is not None:
            for index in proposal:
                i, side = divmod(index, 2)
                strokes[i][2*side:2*side+2] = fitted[index].tolist()
                trace[i][side] = 'component-end'
                glyph.get('originalPoints', {}).pop(index, None)


def generate(font, text, weight):
    kana = read_json(HERE / 'stroke-source.json')
    commit = kana['commit']
    cmap = font.getBestCmap() or {}
    text = normalize_kana_input(text)
    characters = list(dict.fromkeys(text))
    missing = ''.join(c for c in characters if ord(c) not in cmap)
    if missing:
        raise ValueError(f'このフォントに字形がありません: {missing}')
    commands, boxes, groups, types = {}, {}, {}, {}
    missing_sources = []
    with ZipFile(SOURCES / 'kanjivg.zip') as archive:
        for c in characters:
            if c in kana['characters']:
                commands[c] = kana['characters'][c]
                base = unicodedata.normalize('NFD', c)[0]
                if base in kana['characters'] and ord(base) in cmap:
                    commands[base] = kana['characters'][base]
            else:
                try:
                    commands[c], types[c], boxes[c] = read_stroke_record(archive, commit, c, COMPONENTS | {'冖', '羊', '車', '竹'})
                except KeyError:
                    missing_sources.append(c)
                    continue
                groups[c] = [*boxes[c], *read_groups(archive, commit, c, commands[c])]
    if missing_sources:
        raise ValueError(f"筆順原本に文字がありません: {''.join(missing_sources)}")
    builder = Builder(font, commands.keys(), commands, weight=weight, normalize=True)
    glyphs = {}
    font_reviews = gothic_reviews().get(font['name'].getDebugName(6), {})
    for c in characters:
        issues = []
        try:
            if c in boxes:
                names = {name for name, _ in boxes[c]}
                outline = builder.outlines[c]
                components = [(name, ids) for name, ids in boxes[c] if name in ('車','竹')]
                # Published JIS landmarks apply only to the exact reviewed outline.
                review = jis_reviews().get(c, {})
                adaptable = bool(names & {'冖', '⻖', '⻏', '羊', '車', '竹'})
                enclosed_dots = '鬯' in names and c in common_reviews()
                calibrated = (bool(review) or adaptable or enclosed_dots) and published_shape(c, outline.path)
                if not calibrated:
                    review = {}
                adapt = adaptable and not calibrated
                reviewed = review.get('strokes')
                if enclosed_dots and calibrated and not reviewed:
                    # These anchors determine the common radius before fitting exposed ends.
                    reviewed = common_reviews()[c]
                if components and calibrated and not reviewed:
                    ids = {i+1 for _, members in components for i in members}
                    reviewed = {n: points for n, points in common_reviews().get(c, {}).items() if int(n) in ids}
                _, glyph, trace = compute_character(c, builder.outlines[c], commands[c], boxes[c], reviewed,
                                                plot_groups=groups[c], use_reviewed_falls=bool(review), defer_axes=True,
                                                measure_fold=adapt and bool(names & {'⻖', '⻏'}))
            else:
                glyph = fit_kana(builder, c, reviewed=False)
            if inspect_markers(c, glyph)['points'] != 2*len(commands[c]):
                raise ValueError('筆順原本と点数が一致しません')
            ink = InkBoundary(builder.outlines[c].contours, find_faces=False)
            if c in boxes:
                apply_reviewed_centers(glyph, trace, review)
                original = np.reshape(glyph['strokes'], (-1, 2)).copy()
                if adapt and names & {'冖', '羊'}:
                    fit_component_ends(outline.contours, boxes[c], types[c], glyph, trace, ink)
            if c in ('人', '心'):
                mask = winding_mask(builder.outlines[c].contours, FRAME, 1)
                center_stem_entrance(glyph, 0 if c == '人' else 1, mask, ink)
                if c == '人':
                    fit_person_branch(glyph, mask, ink)
            if c == '口':
                fit_box_end(glyph, winding_mask(builder.outlines[c].contours, FRAME, 1), ink)
            if c == '永':
                fit_ei_junctions(glyph, builder.outlines[c].contours, ink)
            if c in boxes:
                current = np.reshape(glyph['strokes'], (-1, 2))
                fitted = np.flatnonzero(np.any(current != original, axis=1))
                center_stroke_axes(glyph, commands[c], trace, locked=fitted, character=c, groups=groups[c])
                if components and adapt:
                    fit_car_bamboo(glyph, outline.contours, commands[c], types[c], boxes[c], trace, ink)
                elif review:
                    calibrated_component_points(c, glyph, ink, trace)
                elif components:
                    members = {i for _, ids in components for i in ids}
                    calibrated_component_points(c, glyph, ink, trace, members=members)
                issues = review_fit(c, builder.outlines[c], commands[c], types[c], boxes[c],
                                    glyph, trace, ink, fitted)
            record = font_reviews.get(c)
            if record and (record['points'] or record.get('adjustedRadius')):
                apply_calibrated_points(record, glyph, ink, trace if c in boxes else None,
                                        expected_radius=record['radius'])
            if c in boxes:
                rei_changed = align_rei(glyph, groups[c], builder.outlines[c].contours, ink, trace)
                if rei_changed or (record and (record['points'] or record.get('adjustedRadius'))):
                    roofs = [ids for name, ids in boxes[c] if name == '冖']
                    issues = check_character(commands[c], glyph['strokes'], roofs,
                                             check_spacing=True, check_direction=True)
            if record and record.get('verifiedWarnings'):
                issues = remaining_findings(issues, record['verifiedWarnings'], glyph, commands[c])
            if issues:
                glyph['reviewWarnings'] = [{'kind': kind, 'strokes': list(ids)} for kind, ids in issues]
            radii = glyph.get('radii', [[RADIUS, RADIUS]] * len(commands[c]))
            for i, (stroke, pair) in enumerate(zip(glyph['strokes'], radii), 1):
                for xy, radius in zip(np.reshape(stroke, (2, 2)), pair):
                    if radius <= 0 or not disk_fits(ink, xy, radius, margin=0):
                        raise ValueError(f'第{i}画の点が輪郭に収まりません')
            glyphs[c] = glyph
        except (ValueError, RuntimeError, IndexError) as exc:
            raise ValueError(f'「{c}」の推定に失敗しました: {exc.__cause__ or exc}') from exc
    return {'viewBox': FRAME, 'radius': RADIUS, 'text': text, 'glyphs': glyphs,
            'source': {'name': 'KanjiVG', 'commit': commit, 'author': 'Ulrich Apel and contributors',
                       'license': 'CC BY-SA 3.0', 'url': 'https://kanjivg.tagaini.net/'}}


def image_metadata(data):
    return json.dumps({k: data[k] for k in ('font', 'source')}, ensure_ascii=False)


def markers(glyph, dots, dot_size):
    """Keep fitted radii and stroke numbering independent of export settings."""
    for i, row in enumerate(glyph['strokes']):
        radii = glyph['radii'][i] if 'radii' in glyph else (RADIUS, RADIUS)
        for side, name in enumerate(('start', 'end')):
            if dots in ('both', name):
                x, y = row[2*side:2*side+2]
                radius = radii[side]
                yield i, x, y, radius if dot_size == 100 else radius * dot_size / 100


def to_svg(data, *, dots='both', dot_size=100, dot_color='#df1422',
           background='transparent', glyph_opacity=None):
    canvas = ET.Element('svg', xmlns='http://www.w3.org/2000/svg',
                        viewBox=f'0 0 {FRAME * len(data["text"])} {FRAME}')
    ET.SubElement(canvas, 'metadata').text = image_metadata(data)
    if background == 'white':
        ET.SubElement(canvas, 'rect', width='100%', height='100%', fill='#fff')
    ink = {'fill': '#c4c4c4'} if glyph_opacity is None else {
        'fill': '#17191b', 'fill-opacity': str(glyph_opacity / 100)}
    for idx, c in enumerate(data['text']):
        glyph = data['glyphs'][c]
        group = ET.SubElement(canvas, 'g', transform=f'translate({FRAME * idx} 0)')
        ET.SubElement(group, 'title').text = c
        ET.SubElement(group, 'path', d=glyph['outline'], **ink)
        previous = None
        for i, x, y, r in markers(glyph, dots, dot_size):
            if previous != i:
                stroke = ET.SubElement(group, 'g')
                ET.SubElement(stroke, 'title').text = f'第{i+1}画'
                previous = i
            ET.SubElement(stroke, 'circle', cx=str(x), cy=str(y), r=str(r), fill=dot_color)
    return ET.tostring(canvas, encoding='unicode')


def _circle(mask, cx, cy, radius):
    x0, x1 = max(0, int(cx-radius)), min(mask.shape[1], int(cx+radius)+1)
    y0, y1 = max(0, int(cy-radius)), min(mask.shape[0], int(cy+radius)+1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    distance = np.hypot(xx + .5 - cx, yy + .5 - cy)
    coverage = np.clip(radius + .5 - distance, 0, 1)
    patch = mask[y0:y1, x0:x1]
    np.maximum(patch, np.rint(255 * coverage).astype(np.uint8), out=patch)


def save_png(data, output, *, dots='both', dot_size=100, dot_color='#e01823',
             background='white', glyph_opacity=25):
    # Match the HTML export scale. Supersample only one character at a time.
    scale = 5
    size = FRAME * scale
    samples = size * 2
    canvas = Image.new('RGBA', (size * len(data['text']), size),
                       'white' if background == 'white' else (0, 0, 0, 0))

    def paint(mask, color, offset):
        layer = Image.new('RGBA', mask.size, color)
        layer.putalpha(mask)
        canvas.alpha_composite(layer, dest=(offset, 0))

    for idx, c in enumerate(data['text']):
        glyph = data['glyphs'][c]
        if glyph_opacity:
            pen = SamplingPen()
            parse_path(glyph['outline'], pen)
            inside = winding_mask(pen.paths, samples, scale * 2)
            mask = Image.fromarray(inside.astype(np.uint8) * 255)
            mask = mask.resize((size, size), Image.Resampling.LANCZOS)
            paint(mask.point(lambda a: a * glyph_opacity / 100), '#17191b', idx * size)
        if dots != 'none':
            mask = np.zeros((size, size), dtype=np.uint8)
            for _, x, y, r in markers(glyph, dots, dot_size):
                # Only the outermost pixel blends. Use a union for overlapping dots.
                cx, cy, radius = x * scale, y * scale, r * scale
                _circle(mask, cx, cy, radius)
            paint(Image.fromarray(mask), dot_color, idx * size)
    info = PngInfo()
    info.add_itxt('Description', image_metadata(data))
    canvas.save(output, format='PNG', pnginfo=info)


def parse_color(value):
    if not re.fullmatch(r'#?[0-9a-fA-F]{6}', value):
        raise argparse.ArgumentTypeError('色は #RRGGBB 形式で指定してください')
    return '#' + value.lstrip('#')


def _plot_image(path, text, output, *, dots='both', dot_size=100, dot_color='#e01823',
                background=None, glyph_opacity=None):
    from image_plot import map_text
    with Image.open(path, formats=['PNG']) as original:
        if original.is_animated:
            raise ValueError('静止PNGを指定してください')
        image = original.convert('RGBA')
    data = map_text(image, text)
    if output.suffix.lower() == '.json':
        output.write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
        return
    if background is not None or glyph_opacity is not None:
        from image_plot import glyph_alpha
        opacity = 100 if glyph_opacity is None else glyph_opacity
        canvas = Image.new('RGBA', image.size,
                           (0, 0, 0, 0) if background == 'transparent' else 'white')
        if opacity:
            alpha = glyph_alpha(image, opacity)
            ink = Image.new('RGBA', image.size, '#17191b')
            ink.putalpha(Image.fromarray(alpha))
            canvas.alpha_composite(ink)
        image = canvas
    mask = np.zeros((image.height, image.width), dtype=np.uint8)
    for glyph in data['characters']:
        for stroke in glyph['strokes']:
            for side, which in enumerate(('start', 'end')):
                if dots in ('both', which):
                    x, y = stroke[2*side:2*side+2]
                    _circle(mask, x, y, glyph['radius'] * dot_size / 100)
    layer = Image.new('RGBA', image.size, dot_color)
    layer.putalpha(Image.fromarray(mask))
    image.alpha_composite(layer)
    info = PngInfo()
    info.add_itxt('Description', json.dumps(data['source'], ensure_ascii=False))
    image.save(output, format='PNG', pnginfo=info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--font', type=Path)
    inputs.add_argument('--image', type=Path, help='背景と文字色を区別しやすい横書きPNG。--text に同じ改行で文字列を指定')
    parser.add_argument('--face', type=int, default=0, help='TTC/OTC 内の書体番号（0から）')
    parser.add_argument('--weight', type=float, help='可変フォントの wght 軸')
    parser.add_argument('--text', help='出力文字列（--fontでの既定は「人心永口が」、--imageでは必須）')
    parser.add_argument('--output', type=Path, required=True, help='出力先の .png、.svg または .json')
    image = parser.add_argument_group('PNG・SVGの表示設定')
    image.add_argument('--dots', choices=('both', 'start', 'end', 'none'),
                       help='始点と終点、始点のみ、終点のみ、点なし（既定は両方）')
    image.add_argument('--dot-size', type=int, metavar='PERCENT', help='点の大きさ（25〜200、既定100）')
    image.add_argument('--dot-color', type=parse_color, metavar='RRGGBB',
                       help='点の色（PNGの既定は #e01823、SVGは #df1422）')
    image.add_argument('--background', choices=('white', 'transparent'),
                       help='白または透明（PNGの既定は白、SVGは透明）')
    image.add_argument('--glyph-opacity', type=int, metavar='PERCENT',
                       help='文字の濃さ（0〜100、0で文字なし、PNGの既定は25）')
    args = parser.parse_args()
    if args.text is None and args.font:
        args.text = '人心永口が'
    suffix = args.output.suffix.lower()
    if not args.text or args.face < 0 or suffix not in ('.json', '.svg', '.png'):
        parser.error('文字列、0以上の書体番号、出力拡張子（.json、.svg、.png）を確認してください')
    settings = {k: v for k, v in vars(args).items() if v is not None and
                k in ('dots', 'dot_size', 'dot_color', 'background', 'glyph_opacity')}
    if suffix == '.json' and settings:
        parser.error('表示設定はPNG・SVG出力時のみ指定できます')
    if args.dot_size is not None and not 25 <= args.dot_size <= 200:
        parser.error('--dot-size は25〜200の整数で指定してください')
    if args.glyph_opacity is not None and not 0 <= args.glyph_opacity <= 100:
        parser.error('--glyph-opacity は0〜100の整数で指定してください')
    if args.image is not None:
        if args.weight is not None or args.face or suffix == '.svg':
            parser.error('--imageでは書体設定とSVG出力を指定できません')
        if not args.image.is_file():
            parser.error('入力PNGが見つかりません')
        if args.image.resolve() == args.output.resolve() or (
                args.output.exists() and args.image.samefile(args.output)):
            parser.error('画像と出力先は別々に指定してください')
        try:
            _plot_image(args.image, normalize_kana_input(args.text), args.output, **settings)
        except (OSError, ValueError) as exc:
            parser.exit(1, f'{parser.prog}: {exc}\n')
        return
    if args.font.resolve() == args.output.resolve():
        parser.error('フォントと出力先は別々に指定してください')
    try:
        with args.font.open('rb') as source:
            if source.read(4) != b'ttcf' and args.face:
                raise ValueError('--face に1以上を指定できるのはコレクション形式のみです')
        with TTFont(args.font, fontNumber=args.face) as font:
            weight = font_weight(font, args.weight)
            result = generate(font, args.text, weight)
            recorded_weight = font['OS/2'].usWeightClass if 'OS/2' in font else None
            result['font'] = {'name': font['name'].getBestFullName(), 'face': args.face,
                              'weight': weight if weight is not None else recorded_weight,
                              'sha256': hashlib.sha256(args.font.read_bytes()).hexdigest()}
        if suffix == '.png':
            save_png(result, args.output, **settings)
        elif suffix == '.svg':
            args.output.write_text(to_svg(result, **settings), encoding='utf8')
        else:
            args.output.write_text(json.dumps(result, ensure_ascii=False), encoding='utf8')
        for character, glyph in result['glyphs'].items():
            for issue in glyph.get('reviewWarnings', []):
                numbers = '・'.join(str(n) for n in issue['strokes'])
                print(f"要確認 {character} 第{numbers}画 ({issue['kind']})", file=sys.stderr)
    except (OSError, TTLibError, ValueError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')


if __name__ == '__main__':
    main()
