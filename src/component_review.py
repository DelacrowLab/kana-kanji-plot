"""Apply font-specific endpoint corrections after all repertoire layers are assembled."""
import hashlib
import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parent.parent / 'sources' / 'component-reviewed.json'


def apply_glyph_review(character, glyph, record):
    if hashlib.sha256(glyph['outline'].encode()).hexdigest() != record['outline']:
        raise ValueError(f'Recheck component outline: {character}')
    if 'expectedRadius' in record and any(
            r != record['expectedRadius'] for pair in glyph['radii'] for r in pair):
        raise ValueError(f'Recheck reviewed marker radius: {character}')
    if 'radius' in record:
        before, after = record['radius']
        radii = {r for pair in glyph['radii'] for r in pair}
        if not (0 < after <= before and radii in ({before}, {after})):
            raise ValueError(f'Recheck component marker radius: {character}')
        glyph['radii'] = [[after, after] for _ in glyph['strokes']]
    for stroke, side, before, after in record['points']:
        row = glyph['strokes'][stroke - 1]
        segment = slice(2 * side, 2 * side + 2)
        if row[segment] not in (before, after):
            raise ValueError(f'Recheck component endpoint: {character} stroke {stroke}, side {side}')
        row[segment] = after.copy()
        original = glyph.get('originalPoints')
        if original:
            original.pop(str(2 * (stroke - 1) + side), None)
            if not original:
                del glyph['originalPoints']


def apply_component_review(glyphs):
    for source in (SOURCE, SOURCE.with_name('hook-tips.json'), SOURCE.with_name('branch-reviewed.json'),
                   SOURCE.with_name('exposed-cap-reviewed.json'), SOURCE.with_name('child-joins.json'),
                   SOURCE.with_name('koromo-reviewed.json'), SOURCE.with_name('hoko-reviewed.json'),
                   SOURCE.with_name('component-joins-reviewed.json'), SOURCE.with_name('related-component-joins.json')):
        for character, record in json.loads(source.read_text('utf8')).items():
            apply_glyph_review(character, glyphs[character], record)
