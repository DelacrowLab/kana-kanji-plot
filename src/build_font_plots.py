"""Build optional offline glyph files from a locally installed font collection."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

from catalog_data import HERE, load_catalog
from plot_font import generate
from precompute import EM_SIZE
from type_metrics import ideographic_top


@lru_cache(maxsize=1)
def open_face(path, index):
    font = TTFont(path, fontNumber=index)
    return font, font.getGlyphSet(), ideographic_top(font)


def build_batch(task):
    path, index, key, folder, text = task
    font, glyph_set, top = open_face(path, index)
    try:
        records = generate(font, text, None)['glyphs']
    except ValueError as exc:
        if len(text) == 1:
            return [(text, str(exc))]
        mid = len(text) // 2
        return build_batch((*task[:-1], text[:mid])) + build_batch((*task[:-1], text[mid:]))
    scale = EM_SIZE / font['head'].unitsPerEm
    for ch, glyph in records.items():
        shape = glyph_set[font.getBestCmap()[ord(ch)]]
        bounds = BoundsPen(glyph_set)
        shape.draw(bounds)
        left, bottom, right, upper = bounds.bounds
        metrics = [scale * shape.width, scale * (left + right) / 2 - EM_SIZE / 2,
                   scale * (top - (bottom + upper) / 2) - EM_SIZE / 2]
        args = [key, ch, glyph, [round(v, 6) for v in metrics]]
        payload = json.dumps(args, ensure_ascii=False, separators=(',', ':'))
        dest = folder / f'{ord(ch):x}.js'
        temp = dest.with_suffix('.tmp')
        temp.write_text('window.registerFontPlot(' + payload[1:-1] + ');\n', encoding='utf8')
        temp.replace(dest)
    return []


def build_font_label(path, index, key, folder):
    from fontTools import subset

    label = {'yu': '游ゴシック Regular', 'hira': 'ヒラギノ角ゴ ProN W3'}[key]
    with TTFont(path, fontNumber=index) as font:
        subsetter = subset.Subsetter()
        subsetter.populate(text=label)
        subsetter.subset(font)
        font.flavor = 'woff'
        font.save(folder / 'label.woff')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('key', choices=['yu', 'hira'])
    parser.add_argument('font', type=Path)
    parser.add_argument('--face', type=int, default=0)
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--output', type=Path, default=HERE.parent/'font-plots')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    expected = {'yu': 'YuGothic-Regular', 'hira': 'HiraKakuProN-W3'}[args.key]
    with TTFont(args.font, fontNumber=args.face, lazy=True) as font:
        actual = font['name'].getDebugName(6)
        if actual != expected:
            parser.error(f'Expected {expected}, selected {actual}. Check --face.')
    target = args.output / args.key
    target.mkdir(parents=True, exist_ok=True)
    build_font_label(args.font, args.face, args.key, target)
    chars = ''.join(load_catalog(HERE/'combined.json')['glyphs'])
    tasks = [(args.font, args.face, args.key, target, chars[i:i+24]) for i in range(0, len(chars), 24)]
    failures = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for failed in pool.map(build_batch, tasks):
            for ch, reason in failed:
                (target / f'{ord(ch):x}.js').unlink(missing_ok=True)
                print(ch, reason, flush=True)
            failures.extend(failed)
    print(f'{args.key}: {len(chars)-len(failures)}/{len(chars)}')


if __name__ == '__main__':
    main()
