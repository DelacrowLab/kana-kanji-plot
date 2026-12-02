"""Recover horizontal font placement for the centered outlines in combined.json."""
from catalog_data import load_catalog

import argparse
import hashlib
import json
from pathlib import Path

from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont
from precompute import EM_SIZE, FRAME, HERE, WEIGHT, draw_outline


def ideographic_top(font):
    axis = font['BASE'].table.HorizAxis if 'BASE' in font else None
    if axis:
        tags = axis.BaseTagList.BaselineTag
        for record in axis.BaseScriptList.BaseScriptRecord:
            values = record.BaseScript.BaseValues
            if record.BaseScriptTag == 'hani' and values and 'ideo' in tags:
                if 'idtp' in tags:
                    return values.BaseCoord[tags.index('idtp')].Coordinate
                return values.BaseCoord[tags.index('ideo')].Coordinate + font['head'].unitsPerEm
    return font['OS/2'].sTypoDescender + font['head'].unitsPerEm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font', type=Path, required=True)
    parser.add_argument('--supplement', type=Path, help='supplementary glyph table for a custom base')
    parser.add_argument('--data', type=Path, default=HERE / 'combined.json')
    parser.add_argument('--output', type=Path, default=HERE / 'type-metrics.json')
    args = parser.parse_args()
    data = load_catalog(args.data, args.supplement)
    fingerprint = hashlib.sha256(args.font.read_bytes()).hexdigest()
    if fingerprint != data['font']['sha256']:
        raise ValueError('Use the font from the outline dataset')
    metrics = {}
    with TTFont(args.font) as font:
        glyphs = font.getGlyphSet(location={'wght': WEIGHT})
        cmap = font.getBestCmap()
        scale = EM_SIZE / font['head'].unitsPerEm
        top = ideographic_top(font)
        padding = (FRAME - EM_SIZE) / 2
        for character, record in data['glyphs'].items():
            name = cmap[ord(character)]
            glyph = glyphs[name]
            bounds = BoundsPen(glyphs)
            glyph.draw(bounds)
            left, bottom, right, upper = bounds.bounds
            if draw_outline(glyphs, name, scale).path != record['outline']:
                raise ValueError(f'Outline mismatch for {character}')
            advance = scale * glyph.width
            dx = padding + scale * (left + right) / 2 - FRAME / 2
            dy = padding + scale * (top - (bottom + upper) / 2) - FRAME / 2
            # Enforce enough canvas margin even at twice the nominal marker size.
            margin = 2 * data['radius']
            if (padding + scale * left < margin or padding + advance - scale * right < margin
                    or padding + scale * (top - upper) < margin
                    or FRAME - padding - scale * (top - bottom) < margin):
                raise ValueError(f'Insufficient frame margin for {character}')
            metrics[character] = [round(x, 6) for x in (advance, dx, dy)]
    table = {'font': fingerprint, 'padding': padding, 'glyphs': metrics}
    args.output.write_text(json.dumps(table, ensure_ascii=False, separators=(',', ':')), 'utf8')


if __name__ == '__main__':
    main()
