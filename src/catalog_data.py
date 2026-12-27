"""Assemble the offline catalog from the kana, educational, common-use and JIS layers."""
import json
from pathlib import Path

from component_review import apply_component_review
from jis_catalog import level_one, level_two

HERE = Path(__file__).resolve().parent


def load_catalog(base_path, supplement=None):
    packaged = supplement is None and base_path.resolve() == HERE / 'combined.json'
    base = json.loads(base_path.read_text('utf8'))
    if supplement is None:
        if base_path.resolve() != HERE / 'combined.json':
            return base
        supplement = HERE / 'joyo-glyphs.json'
    extra = json.loads(supplement.read_text('utf8'))
    chars = extra['characters']
    if (extra['font'] != base['font']['sha256'] or len(chars) != len(set(chars))
            or set(chars) != set(extra['glyphs']) or set(chars) != set(extra['readings'])
            or set(chars).intersection(base['glyphs']) or 'joyo' in base['groups']):
        raise ValueError('Supplementary glyphs do not match their catalog or base font')
    for c, changes in extra.get('baseRepairs', {}).items():
        for stroke, side, original, corrected in changes:
            pair = slice(0, 2) if side == 'start' else slice(2, 4)
            endpoints = base['glyphs'][c]['strokes'][stroke-1]
            if endpoints[pair] not in (original, corrected):
                raise ValueError(f'Recheck changed base glyph: {c} stroke {stroke}')
            endpoints[pair] = corrected
    base['groups']['joyo'] = chars
    base['glyphs'].update(extra['glyphs'])
    base['readings'] = dict(extra['readings'])
    # Aggregate catalogs may overlap the disjoint educational/source groups.
    catalog = json.loads((HERE.parent / 'sources/joyo-catalog.json').read_text('utf8'))
    entries = catalog['entries']
    common = ''.join(entry['character'] for entry in entries)
    if set(common) <= base['glyphs'].keys():
        base.setdefault('collections', {})['common'] = {'label': '常用漢字', 'characters': common, 'readable': True}
        base['readings'].update({entry['character']: entry['reading'] for entry in entries})
    if packaged:
        for key, table, group, label, repertoire in (
                ('jis1', 'jis-glyphs', 'jis-extra', 'JIS第1水準', level_one()),
                ('jis2', 'jis2-glyphs', 'jis2-extra', 'JIS第2水準', level_two())):
            layer = json.loads((HERE / (table + '.json')).read_text('utf8'))
            new_chars = ''.join(c for c in repertoire if c not in base['glyphs'])
            if (layer['font'] != base['font']['sha256'] or layer['characters'] != new_chars
                    or set(layer['glyphs']) != set(new_chars)):
                raise ValueError(f'{label} supplement does not match the repertoire or font')
            base['groups'][group] = new_chars
            base['glyphs'].update(layer['glyphs'])
            base['collections'][key] = {'label': label, 'characters': repertoire}
        apply_component_review(base['glyphs'])
    return base


def bundled(ch, face, folder):
    path = folder / face / f'{ord(ch):x}.js'
    if not path.exists():
        return None
    raw = path.read_text(encoding='utf8').strip()
    prefix = 'window.registerFontPlot('
    if not raw.startswith(prefix) or not raw.endswith(');'):
        raise ValueError('登録データの形式が違います')
    font, character, glyph, _ = json.loads('['+raw[len(prefix):-2]+']')
    if (font, character) != (face, ch):
        raise ValueError('登録データの文字または書体が違います')
    return glyph
