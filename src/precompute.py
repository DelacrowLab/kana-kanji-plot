"""Build the fixed Noto Sans JP endpoint table used by the offline app."""

import argparse
import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.reverseContourPen import ReverseContourPen
from fontTools.svgLib.path import parse_path
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from containment import InkBoundary, RADIUS
from marker_size import enlarge_markers
from component_junctions import align_radical
from kana_alignment import RULES, align_reviewed_kana
from stroke_axis import center_stroke_axes
from joins import stroke_faces
from geometry import (FRAME, SamplingPen, bounds, center_on_ink,
                      fit_outline, fit_reference, mask_for, polygon_area, split_diacritic)


HERE = Path(__file__).resolve().parent
WEIGHT, EM_SIZE = 400, 166
HIRAGANA = ''.join(map(chr, range(0x3041, 0x3097))) + 'ゝゞ'
KATAKANA = ''.join(map(chr, range(0x30A1, 0x30FB))) + 'ーヽヾ'


@dataclass
class Outline:
    path: str
    contours: list


def svg_number(number):
    return f'{number:.3f}'.rstrip('0').rstrip('.') or '0'


def draw_outline(glyphs, glyph_name, scale, *, normalize=False):
    glyph = glyphs[glyph_name]
    frame = BoundsPen(glyphs)
    glyph.draw(frame)
    if frame.bounds is None:
        raise ValueError(f'No outline for {glyph_name}')
    left, bottom, right, top = frame.bounds
    if normalize:
        scale = min(scale, (FRAME - 4) / max(right-left, top-bottom, 1))
    matrix = (scale, 0, 0, -scale, FRAME/2 - scale*(left+right)/2, FRAME/2 + scale*(bottom+top)/2)
    contour = SamplingPen(glyphs)
    svg = SVGPathPen(glyphs, ntos=svg_number)
    glyph.draw(TransformPen(contour, matrix))
    glyph.draw(TransformPen(svg, matrix))
    paths = [np.asarray(path) for path in contour.paths]
    commands = svg.getCommands()
    if normalize and polygon_area(max(paths, key=lambda p: abs(polygon_area(p)))) < 0:
        # The matcher expects positive exterior area in its y-down coordinate system.
        # Keep the serialized outline in the same orientation for later alignment.
        reverse = SVGPathPen(glyphs, ntos=svg_number)
        parse_path(commands, ReverseContourPen(reverse))
        commands = reverse.getCommands()
        paths = [path[::-1] for path in paths]
    return Outline(commands, paths)


def transfer(points, from_contours, to_contours):
    f_min, f_max = bounds(from_contours)
    t_min, t_max = bounds(to_contours)
    scale = (t_max-t_min)/(f_max-f_min)
    transformed = t_min + (points-f_min)*scale
    mask = mask_for(to_contours)
    predicted = mask_for([t_min+(p-f_min)*scale for p in from_contours])
    def expanded(m):
        return np.logical_or.reduce([np.roll(m, (dy,dx), axis=(0,1))
                                     for dy in range(-2,3) for dx in range(-2,3)])
    # In some voiced letters the designer redrew individual strokes to make space
    # for the mark. Align their handwriting reference with that actual outline.
    if ((np.count_nonzero(mask ^ predicted) > .025*np.count_nonzero(mask | predicted))
            or np.any(mask & ~expanded(predicted)) or np.any(predicted & ~expanded(mask))):
        return None
    return np.asarray([center_on_ink(mask, point, 2.25) for point in transformed])


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


class Builder:
    def __init__(self, font, characters, reference, *, weight=WEIGHT, normalize=False):
        glyphs = font.getGlyphSet(location={'wght': weight} if weight is not None else None)
        charmap = font.getBestCmap()
        scale = EM_SIZE / font['head'].unitsPerEm
        self.outlines = {c: draw_outline(glyphs, charmap[ord(c)], scale, normalize=normalize) for c in characters}
        self.reference = reference
        self.points = {}
        self.methods = {}
        self.audit = {}

    def prepare(self, character):
        if character in self.points:
            return self.points[character]
        paths = self.reference[character]
        outline = self.outlines[character].contours
        decomposed = unicodedata.normalize('NFD', character)
        result = None
        if len(decomposed) == 2 and decomposed[1] in ('\u3099', '\u309a') and decomposed[0] in self.outlines:
            base = decomposed[0]
            base_outline = self.outlines[base].contours
            mark_count = 2 if decomposed[1] == '\u3099' else 1
            partition = split_diacritic(base_outline, outline)
            if partition is not None and len(paths) == len(self.reference[base]) + mark_count:
                main, mark = partition
                base_endpoints = transfer(self.prepare(base), base_outline, main)
                main_audit = self.audit[base]
                if base_endpoints is None:
                    base_endpoints, main_audit = fit_outline(self.reference[base], main)
                mark_endpoints, mark_audit = fit_outline(paths[-mark_count:], mark)
                result = np.concatenate((base_endpoints, mark_endpoints))
                self.methods[character] = 'separate diacritic'
                self.audit[character] = main_audit + mark_audit
        if result is None:
            result, self.audit[character] = fit_outline(paths, outline)
            self.methods[character] = 'whole outline'
        self.points[character] = result
        return result


def render_review(builder, chars, directory, label_font):
    directory.mkdir(parents=True, exist_ok=True)
    headings = ImageFont.truetype(str(label_font), 21)
    labels = ImageFont.load_default(12)
    columns, rows = 5, 3
    width, height, panel = 280, 166, 137
    for start in range(0, len(chars), columns*rows):
        sheet = Image.new('RGB', (columns*width, rows*height), 'white')
        draw = ImageDraw.Draw(sheet)
        for tile, c in enumerate(chars[start:start+columns*rows]):
            x, y = (tile % columns)*width, (tile // columns)*height
            contour = builder.outlines[c].contours
            bg = Image.fromarray(np.where(mask_for(contour), 34, 255).astype(np.uint8)).convert('RGB')
            sheet.paste(bg.resize((panel,panel), Image.Resampling.LANCZOS), (x,y+25))
            draw.text((x+8,y+2), c, font=headings, fill='#1b1b1b')
            draw.text((x+38,y+8), f'{len(builder.points[c])//2} strokes', font=labels, fill='#555555')
            draw.rectangle((x,y,x+width-1,y+height-1), outline='#dadada')
            factor = panel / FRAME
            for i, path in enumerate(fit_reference(builder.reference[c], contour)):
                view = path*factor + [x+panel,y+25]
                draw.line(list(map(tuple,view)), fill='#444444', width=2)
                for number, point in enumerate((view[0],view[-1])):
                    draw_review_dot(draw, labels, point, i*2+number, radius=2.3)
            for i, p in enumerate(builder.points[c]):
                draw_review_dot(draw, labels, p*factor + [x,y+25], i)
        sheet.save(directory / f'review-{start//(columns*rows)+1:02}.png')


def draw_review_dot(draw, labels, point, index, radius=2.7):
    x,y = point
    color = '#154fbd' if index % 2 == 0 else '#d31827'
    draw.ellipse((x-radius,y-radius,x+radius,y+radius), fill=color)
    dx = -7 if index % 2 == 0 else 6
    draw.text((x+dx,y-5), str(index//2+1), font=labels, anchor='mm', fill=color, stroke_width=1, stroke_fill='white')


def fit_kana(builder, character, *, reviewed):
    points = builder.prepare(character)
    assert len(points) == 2*len(builder.reference[character])
    contours = builder.outlines[character].contours
    boundary = InkBoundary(contours)
    references = fit_reference(builder.reference[character],contours)
    joins, tips = stroke_faces(contours, references, points)
    points = points.copy()
    for i, p in tips.items():
        points[i] = p
    points, radii = boundary.fit_strokes(points, joins)
    # Base and voiced variants may share earlier audit rows. Attach
    # evidence to the character owning the exact contours used here.
    builder.audit[character] = [dict(row) for row in builder.audit[character]]
    for stroke, row in enumerate(builder.audit[character]):
        for side, key in [(0,'start_face'), (1,'end_face')]:
            row.pop(key, None)
            if 2*stroke+side in joins:
                row[key] = np.round(joins[2*stroke+side][0],2).tolist()
    glyph = {'outline': builder.outlines[character].path,
             'strokes': np.round(points.reshape(-1,4), 2).tolist()}
    if np.any(radii < RADIUS):
        glyph['radii'] = radii.reshape(-1,2).tolist()
        enlarge_markers(glyph)
    if reviewed:
        align_reviewed_kana(character, glyph, builder.audit[character])
    locked = set()
    if reviewed and character in RULES:
        stroke, side, _ = RULES[character]
        locked.add(2*(stroke-1) + (side == 'end'))
    center_stroke_axes(glyph, builder.reference[character], locked=locked,
                       reviewed_character=character if reviewed else None, character=character, kana=True)
    if character in ('ヒ', 'ビ', 'ピ'):
        align_radical(glyph, '匕', [0, 1])
    return glyph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font', required=True, type=Path)
    parser.add_argument('--source', type=Path, default=HERE/'stroke-source.json')
    parser.add_argument('--output', type=Path, default=HERE/'glyphs.json')
    parser.add_argument('--review', type=Path)
    args = parser.parse_args()
    raw = read_json(args.source)
    characters = HIRAGANA + KATAKANA
    if set(characters) != set(raw['characters']):
        raise ValueError('Stroke source does not exactly cover the expected kana set')
    font = TTFont(args.font)
    if font['name'].getDebugName(1) != 'Noto Sans JP':
        raise ValueError('The supplied file is not Noto Sans JP')
    font_hash = hashlib.sha256(args.font.read_bytes()).hexdigest()
    builder = Builder(font, characters, raw['characters'])
    entries = {}
    display_points = {}
    reduced = 0
    for character in characters:
        entries[character] = fit_kana(builder, character, reviewed=True)
        reduced += np.count_nonzero(np.asarray(entries[character].get('radii', [])) < RADIUS)
        if args.review:
            display_points[character] = np.asarray(entries[character]['strokes']).reshape(-1, 2)
    result = {'schema': 1, 'viewBox': FRAME, 'radius': RADIUS,
              'font': {'family': 'Noto Sans JP', 'weight': WEIGHT, 'version': font['name'].getDebugName(5),
                       'sha256': font_hash},
              'source': {'name': 'KanjiVG', 'author': 'Ulrich Apel and contributors',
                         'license': 'CC BY-SA 3.0', 'url': 'https://kanjivg.tagaini.net/', 'commit': raw['commit']},
              'groups': {'hiragana': HIRAGANA, 'katakana': KATAKANA}, 'glyphs': entries}
    args.output.write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    circles = sum(2*len(record['strokes']) for record in entries.values())
    print(f'{len(entries)} glyphs, {circles} contained circles, {reduced} markers below nominal radius')
    if args.review:
        builder.points = display_points
        render_review(builder, list(characters), args.review, args.font)
        (args.review / 'audit.json').write_text(json.dumps(builder.audit, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
