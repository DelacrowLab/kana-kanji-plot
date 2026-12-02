"""Render a kana sheet from the same glyph and marker data as the browser."""
import argparse
import json
from pathlib import Path

import numpy as np
from fontTools.svgLib.path import parse_path
from PIL import Image, ImageDraw, ImageFont

from geometry import SamplingPen
from winding_mask import winding_mask


ROWS = [
    ('五十音', 287, 446, ['んわらやまはなたさかあ', '  り みひにちしきい',
                       '  るゆむふぬつすくう', '  れ めへねてせけえ', 'を ろよもほのとそこお']),
    ('濁音・半濁音', 1433, 1590, ['ぞぜずじざ ごげぐぎが', 'ぼべぶびば どでづぢだ',
                               '    ゔ ぽぺぷぴぱ']),
    ('小書き・旧仮名・記号', 2168, 2325, ['ゎょゅゃっ ぉぇぅぃぁ', ' ゞゝゑゐ    ゖゕ']),
]


def to_katakana(row):
    return ''.join(chr(ord(c) + 0x60) if c != ' ' else c for c in row)


def tile(glyph, nominal):
    scale = 3
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    mask = winding_mask(pen.paths, 240 * scale, scale)
    pixels = np.full((*mask.shape, 3), 255, dtype='uint8')
    pixels[mask] = [104, 105, 106]
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    for i, points in enumerate(glyph['strokes']):
        radii = glyph['radii'][i] if 'radii' in glyph else (nominal, nominal)
        for (x, y), r in zip(np.reshape(points, (2, 2)), radii):
            draw.ellipse(tuple(n * scale for n in (x-r, y-r, x+r, y+r)), fill='#e01823')
    # Only the frame padding is cropped. Match the scale of the original kana sheet.
    return image.crop((60, 60, 660, 660)).resize((204, 204), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).with_name('combined.json'))
    parser.add_argument('--font', required=True)
    parser.add_argument('--script', choices=['hiragana', 'katakana'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding='utf8'))
    letters = data['groups'][args.script]
    kana = 'ひらがな' if args.script == 'hiragana' else 'カタカナ'
    page = Image.new('RGB', (2740, 2764), 'white')
    draw = ImageDraw.Draw(page)

    def text(xy, caption, size, weight=400, anchor='lm'):
        font = ImageFont.truetype(args.font, size)
        font.set_variation_by_axes([weight])
        draw.text(xy, caption, font=font, fill='#383a3b', anchor=anchor)

    text((98, 124), kana, 72, 600)
    text((2642, 124), f'{len(letters)}字  ／  Noto Sans JP Regular', 32, anchor='rm')
    seen = []
    for title, baseline, first_y, rows in ROWS:
        draw.line((98, baseline-55, 2642, baseline-55), fill='#d3d4d3', width=2)
        text((98, baseline), title, 32, 550)
        for j, row in enumerate(rows):
            if args.script == 'katakana':
                row = to_katakana(row)
                if row.startswith('    ヴ'):
                    row = 'ヺヹヸヷ' + row[4:]
                if row.startswith(' ヾヽ'):
                    row = 'ー' + row[1:]
            for i, c in enumerate(row):
                if c == ' ':
                    continue
                seen.append(c)
                page.paste(tile(data['glyphs'][c], data['radius']),
                           (214 + 232*i - 102, first_y + 204*j - 102))
    if sorted(seen) != sorted(letters):
        raise ValueError('The sheet grid does not match the kana catalog')
    draw.line((98, 2665, 2642, 2665), fill='#d3d4d3', width=2)
    text((98, 2710), '筆順資料  KanjiVG  /  Ulrich Apel and contributors  /  CC BY-SA 3.0', 24)
    text((2642, 2710), '赤い点は各画の始点・終点', 24, anchor='rm')
    page.save(args.output, dpi=(192, 192))


if __name__ == '__main__':
    main()
