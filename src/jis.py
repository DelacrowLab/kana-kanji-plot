"""Fit the JIS X 0208 kanji not already represented by their own glyph."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from fontTools.svgLib.path import parse_path
from fontTools.ttLib import TTFont
from alignment import disk_fits
from stroke_axis import center_stroke_axes
from containment import InkBoundary
from geometry import SamplingPen
from marker_size import MARGIN
from jis_catalog import level_one, level_two
from joyo import COMPONENTS, SOURCES, read_character
from kanji import character_records
from plot_groups import load_groups
from precompute import Builder, HERE, read_json
from position_audit import write_position_report
from marker_counts import inspect_markers
from stroke_checks import check_character, check_deer


def source_records(level=1):
    repertoire = level_one() if level == 1 else level_two()
    common = {r['character'] for r in read_json(SOURCES / 'joyo-catalog.json')['entries']}
    covered = common if level == 1 else common | set(level_one())
    new = [c for c in repertoire if c not in covered]
    expected = (2965, 863) if level == 1 else (3390, 3360)
    if (len(set(repertoire)), len(new)) != expected:
        raise ValueError('Unexpected JIS membership')
    commit = read_json(HERE / 'grade1-source.json')['commit']
    paths, parts = {}, {}
    with ZipFile(SOURCES / 'kanjivg.zip') as archive:
        for c in new:
            paths[c], parts[c] = read_character(archive, commit, c, COMPONENTS | {'冖', '鹿'})
    return paths, parts


def apply_reviewed_centers(glyph, trace, review):
    """Apply font-specific tip centers when the general fit picks a neighboring stroke."""
    if not review.get('centers'):
        return
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    ink = InkBoundary([np.asarray(path) for path in pen.paths], find_faces=False)
    if 'radius' in review:
        radius = review['radius']
        if not 0 < radius <= min(min(pair) for pair in glyph['radii']):
            raise ValueError('Invalid reviewed marker radius')
        glyph['radii'] = [[radius, radius] for _ in glyph['strokes']]
    for number, pair in review['centers'].items():
        row = int(number) - 1
        for side, point in enumerate(pair):
            if point is None:
                continue
            if not disk_fits(ink, np.asarray(point), glyph['radii'][row][side], margin=MARGIN):
                raise ValueError(f'Reviewed tip outside ink: {number}, {point}')
            glyph['strokes'][row][2*side:2*side+2] = point
            trace[row][side] = 'reviewed'
            original = glyph.get('originalPoints', {})
            index = 2*row + side
            original.pop(index, None)
            original.pop(str(index), None)
    if not glyph.get('originalPoints'):
        glyph.pop('originalPoints', None)


def validate_glyph(character, glyph, paths, parts, level=1, accepted=()):
    if inspect_markers(character, glyph)['points'] != 2 * len(paths):
        raise ValueError(f'Endpoint count differs from KanjiVG: {character}')
    strokes = glyph['strokes']
    roofs = [indices for name, indices in parts if name == '冖']
    issues = check_character(paths, strokes, roofs, check_spacing=True, check_direction=level == 2)
    # Independently compared with the contours of the pinned Noto font.
    # 羽 has slanted inner strokes in 翠. The diagonal in 噌 is short.
    exceptions = {'翠': ('horizontal-end', 5, [135.02, 63.71, 148.32, 71.93]),
                  '噌': ('shortened-stroke', 10, [163.99, 96.76, 160.11, 102.86])}
    if character in exceptions:
        kind, number, expected = exceptions[character]
        if strokes[number - 1] == expected:
            issues = [issue for issue in issues if issue != (kind, (number,))]
    for kind, numbers, coordinates in accepted:
        if [strokes[number - 1] for number in numbers] == coordinates:
            issues = [issue for issue in issues if issue != (kind, tuple(numbers))]
    deer_issues = check_deer(strokes, parts)
    if issues or deer_issues:
        raise ValueError(f'Review {character}: {issues}, 鹿: {deer_issues}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--level', type=int, choices=(1, 2), default=1)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, default=HERE)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('jobs must be positive')
    paths, parts = source_records(args.level)
    prefix = 'jis' if args.level == 1 else 'jis2'
    chars = ''.join(paths)
    path = HERE.parent / 'assets/NotoSansJP-VF.ttf'
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    if fingerprint != read_json(HERE / 'combined.json')['font']['sha256']:
        raise ValueError('Font fingerprint mismatch')
    reviews = read_json(SOURCES / f'{prefix}-reviewed.json')
    reviewed = {c: v.get('strokes', {}) for c, v in reviews.items()}
    glyphs, audit = {}, {}
    with TTFont(path) as font:
        builder = Builder(font, chars, paths)
        fitting_parts = {c: [(name, indices) for name, indices in groups if name != '鹿']
                         for c, groups in parts.items()}
        metadata = load_groups(chars, paths)
        for c, glyph, trace in character_records(chars, builder, paths, fitting_parts, args.jobs, reviewed, defer_axes=args.level == 2, metadata=metadata):
            review = reviews.get(c, {})
            if args.level == 2:
                apply_reviewed_centers(glyph, trace, review)
                center_stroke_axes(glyph, paths[c], trace, reviewed_character=c, groups=metadata[c])
            validate_glyph(c, glyph, paths[c], parts[c], args.level, review.get('accepted', ()))
            glyphs[c], audit[c] = glyph, trace
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_position_report(glyphs, args.output_dir / f'{prefix}-position-audit.json', args.jobs)
    for name,data in [(prefix+'-glyphs', {'font':fingerprint,'characters':chars,'glyphs':glyphs}),
                      (prefix+'-audit', audit)]:
        (args.output_dir / (name+'.json')).write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')), 'utf8')


if __name__ == '__main__':
    main()
