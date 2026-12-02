"""Count logical endpoints separately from distinct plotted positions."""
from collections import defaultdict
from math import isfinite


def inspect_markers(character, glyph):
    positions = defaultdict(list)
    missing = []
    count = 0
    for n, row in enumerate(glyph['strokes'], 1):
        if len(row) > 4:
            raise ValueError(f'{character} 第{n}画: unexpected extra coordinates')
        for side, role in enumerate(('始点', '終点')):
            pair = row[2*side:2*side+2]
            if len(pair) != 2 or not all(isinstance(v, (int,float)) and isfinite(v) for v in pair):
                missing.append(f'{n}画{role}')
                continue
            count += 1
            positions[tuple(pair)].append(f'{n}画{role}')
    if missing:
        parity = '奇数' if count % 2 else '偶数'
        raise ValueError(f'{character}: 完全な点は{count}点（{parity}）。欠損: {", ".join(missing)}')
    if not count:
        raise ValueError(f'{character}: empty glyph')
    shared = [{'xy': xy, 'endpoints': roles} for xy,roles in positions.items() if len(roles)>1]
    return {'points': count, 'positions': len(positions), 'shared': shared}


def check_catalog(glyphs):
    odd_positions = {}
    total = 0
    for ch, glyph in glyphs.items():
        result = inspect_markers(ch, glyph)
        total += result['points']
        if result['positions'] % 2:
            odd_positions[ch] = result
    return {'totalPoints': total, 'oddPositionCount': len(odd_positions), 'oddPositions': odd_positions}
