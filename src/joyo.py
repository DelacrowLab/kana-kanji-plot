"""Build the supplementary layer from the official catalog and pinned KanjiVG archive."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

from fontTools.ttLib import TTFont
from kanji import character_records, winding_parts, axial_features, fit_roof_turns
from containment import InkBoundary
from alignment import disk_fits
from geometry import SamplingPen
from fontTools.svgLib.path import parse_path
import numpy as np
from precompute import Builder, HERE, read_json
from position_audit import write_position_report

SOURCES = HERE.parent / 'sources'
sys.path.insert(0, str(SOURCES))
from kanjivg_source import COMPONENTS, read_character


def source_records():
    base = read_json(HERE / 'combined.json')
    entries = read_json(SOURCES / 'joyo-catalog.json')['entries']
    grades = {c: group for group, chars in base['groups'].items()
              if group.startswith('grade') for c in chars}
    chars = [row['character'] for row in entries]
    if (len(entries) != 2136 or len(set(chars)) != 2136 or not grades.keys() <= set(chars)
            or any(row['group'] != grades.get(row['character'], 'joyo') or row['index'] != i
                   for i, row in enumerate(entries, 1))):
        raise ValueError('Catalog does not match the standard list and educational grades')
    extra = [row for row in entries if row['group'] == 'joyo']
    commit = read_json(HERE / 'grade1-source.json')['commit']
    paths, components = {}, {}
    with ZipFile(SOURCES / 'kanjivg.zip') as archive:
        for row in extra:
            c = row['character']
            paths[c], components[c] = read_character(archive, commit, c, COMPONENTS | {'冖'})
    if len(extra) != 1110 or sum(map(len, paths.values())) != 12704:
        raise ValueError('Supplementary character or stroke count mismatch')
    return paths, components, {row['character']: row['reading'] for row in extra}


def base_repairs():
    """Keep published glyphs intact except for independently identified roof endpoints."""
    base = read_json(HERE / 'combined.json')['glyphs']
    reference = read_json(HERE / 'education-source.json')
    repairs = {}
    with ZipFile(SOURCES / 'kanjivg.zip') as archive:
        for c in reference['characters']:
            _, elements = read_character(archive, reference['commit'], c, {'冖'})
            if not elements:
                continue
            glyph = base[c]
            pen = SamplingPen()
            parse_path(glyph['outline'], pen)
            contours = [np.asarray(path) for path in pen.paths]
            tips = [tip for i, part in enumerate(winding_parts(contours))
                    for tip in axial_features(part, i)[0]]
            points = np.array(glyph['strokes']).reshape(-1, 2).tolist()
            original = list(points)
            radii = np.ravel(glyph['radii']).tolist()
            audit = [[None, None] for _ in glyph['strokes']]
            fit_roof_turns(elements, tips, InkBoundary(contours), points, radii, audit)
            for i, (before, after) in enumerate(zip(original, points)):
                if before == after:
                    continue
                if (radii[i] < glyph['radii'][i//2][i%2]
                        or str(i) in glyph.get('originalPoints', {})):
                    raise ValueError(f'Roof repair needs radius or contact review: {c}')
                repairs.setdefault(c, []).append([i//2 + 1, 'end', before, after])
    for c, record in read_json(SOURCES / 'education-reviewed.json').items():
        glyph = base[c]
        i = record['stroke'] - 1
        before = glyph['strokes'][i]
        if before != record['original']:
            raise ValueError(f'Reviewed base stroke changed: {c}')
        pen = SamplingPen()
        parse_path(glyph['outline'], pen)
        boundary = InkBoundary([np.asarray(path) for path in pen.paths])
        for side, anchor in enumerate(record['anchors']):
            after, _ = boundary.fit(np.asarray(anchor, dtype=float))
            if not disk_fits(boundary, after, glyph['radii'][i][side]) or str(2*i + side) in glyph.get('originalPoints', {}):
                raise ValueError(f'Recheck reviewed base radius or contact: {c}')
            repairs.setdefault(c, []).append([i+1, ('start','end')[side], before[2*side:2*side+2], after.tolist()])
    return repairs


def reviewed_strokes():
    records = read_json(SOURCES / 'joyo-reviewed.json')['characters']
    return {character: entry['strokes'] for character, entry in records.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, default=HERE)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('jobs must be positive')
    path = HERE.parent / 'assets/NotoSansJP-VF.ttf'
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    if fingerprint != read_json(HERE / 'combined.json')['font']['sha256']:
        raise ValueError('Font fingerprint mismatch')
    paths, components, readings = source_records()
    chars = ''.join(readings)
    glyphs, audit = {}, {}
    with TTFont(path) as font:
        builder = Builder(font, chars, paths)
        for c, glyph, trace in character_records(chars, builder, paths, components, args.jobs, reviewed_strokes()):
            glyphs[c], audit[c] = glyph, trace
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_position_report(glyphs, args.output_dir / 'joyo-position-audit.json', args.jobs)
    for filename, data in [('joyo-glyphs.json', dict(font=fingerprint, characters=chars, readings=readings, glyphs=glyphs, baseRepairs=base_repairs())),
                           ('joyo-audit.json', audit)]:
        (args.output_dir / filename).write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')), 'utf8')


if __name__ == '__main__':
    main()
