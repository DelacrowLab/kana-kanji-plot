"""Prepare public endpoint tables locally. No outlines or font programs leave the machine."""
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def validate_table(rows, glyphs):
    if rows.keys() != glyphs.keys():
        raise ValueError('Device font catalog mismatch')
    for ch, record in rows.items():
        dx, dy, radius, area, strokes = record
        if (not all(type(v) in (int, float) and math.isfinite(v) for v in (dx, dy, radius, area))
                or max(abs(dx), abs(dy)) > 120 or not 0 < radius <= 4 or not 0 < area < 240**2
                or len(strokes) != len(glyphs[ch]['strokes'])
                or any(len(row) != 4 or not all(type(n) in (int, float) and 0 <= n <= 240
                                                for n in row) for row in strokes)):
            raise ValueError(f'Invalid device font record for {ch}')


def extract(folder, key, glyphs):
    from fontTools.pens.areaPen import AreaPen
    from fontTools.svgLib.path import parse_path

    table = {}
    for ch in glyphs:
        source = (folder / key / f'{ord(ch):x}.js').read_text(encoding='utf8').strip()
        prefix = 'window.registerFontPlot('
        if not (source.startswith(prefix) and source.endswith(');')):
            raise ValueError(f'Invalid record for {key} {ch}')
        family, letter, glyph, (advance, dx, dy) = json.loads('[' + source[len(prefix):-2] + ']')
        radii = {r for pair in glyph.get('radii', [[4, 4]]) for r in pair}
        if family != key or letter != ch or advance != 166 or len(radii) != 1:
            raise ValueError(f'Unexpected glyph or geometry for {key} {ch}')
        pen = AreaPen()
        parse_path(glyph['outline'], pen)
        # One scalar (ink area) for detecting weight substitutions, never the paths.
        table[ch] = [dx, dy, radii.pop(), round(abs(pen.value)), glyph['strokes']]
    validate_table(table, glyphs)
    return table


if __name__ == '__main__':
    from catalog_data import load_catalog

    catalog = load_catalog(ROOT/'src/combined.json')['glyphs']
    for face in ('yu', 'hira'):
        records = extract(ROOT/'font-plots', face, catalog)
        output = ROOT/'sources'/f'device-{face}.json'
        with output.open('w', encoding='utf8', newline='\n') as f:
            lines = [json.dumps(ch, ensure_ascii=False) + ':' + json.dumps(row, separators=(',', ':'))
                     for ch, row in records.items()]
            f.write('{\n' + ',\n'.join(lines) + '\n}\n')
        print(face, len(records), output.stat().st_size)
