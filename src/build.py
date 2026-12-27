"""Embed the precomputed table in a single, offline HTML file."""

from catalog_data import load_catalog
from marker_counts import check_catalog
from device_data import validate_table

import argparse
import base64
import json
import re
import shutil
from pathlib import Path


HERE = Path(__file__).resolve().parent


def select_fonts(template, public, glyphs):
    # Keep the offline HTML byte-identical, including embedded label fonts.
    for name, keep in [('local', not public), ('web', public)]:
        for start, end in [(f'<!--{name}-->', f'<!--/{name}-->'), (f'/*{name}*/', f'/*/{name}*/')]:
            if template.count(start) != template.count(end):
                raise ValueError('Unbalanced font markers')
            template = re.sub(re.escape(start) + '(.*?)' + re.escape(end),
                              r'\1' if keep else '', template, flags=re.S)
    if public:
        scripts = []
        for key in ('yu', 'hira'):
            rows = json.loads((HERE.parent/'sources'/f'device-{key}.json').read_text(encoding='utf-8'))
            validate_table(rows, glyphs)
            payload = json.dumps(rows, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
            scripts.append(f'<script type="application/json" id="device-{key}">{payload}</script>')
        template = template.replace('__DEVICE_TABLES__', '\n  '.join(scripts))
        template = template.replace('__DEVICE_JS__', (HERE/'device_fonts.js').read_text(encoding='utf-8'))
        if any(token in template for token in ('font-plots/', 'data:font/', 'registerFontPlot', '__DEVICE_')):
            raise ValueError('Public pages must not contain offline font resources')
        return template.replace('<title>', '<meta name="robots" content="noindex, nofollow">\n  <title>', 1)
    for key in ('yu', 'hira'):
        relative = f'font-plots/{key}/label.woff'
        sample = HERE.parent / relative
        if sample.exists():
            encoded = base64.b64encode(sample.read_bytes()).decode('ascii')
            template = template.replace(f'url("{relative}")', f'url("data:font/woff;base64,{encoded}")')
    return template


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--supplement', type=Path, help='supplementary glyph table for a custom base')
    parser.add_argument('--data', type=Path, default=HERE/'combined.json')
    parser.add_argument('--metrics', type=Path, default=HERE/'type-metrics.json')
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--output', type=Path, help='offline HTML file')
    target.add_argument('--pages', type=Path, help='public build with local-device font support')
    parser.add_argument('--marker-report', type=Path, help='write distinct-position parity and shared endpoints as JSON')
    parser.add_argument('--position-report', type=Path, help='check fitted kanji endpoints against the printed strokes')
    args = parser.parse_args()
    if args.pages:
        if args.supplement or args.data != HERE/'combined.json' or args.metrics != HERE/'type-metrics.json' or args.marker_report or args.position_report:
            parser.error('--pages only supports the bundled catalog without reports')
        args.pages.mkdir(parents=True, exist_ok=True)
        allowed = {'index.html', '_headers', 'OFL-Noto-Sans-JP.txt'}
        if any(p.name not in allowed or p.is_symlink() or not p.is_file() for p in args.pages.iterdir()):
            parser.error('unexpected files in Pages output directory')
    data = load_catalog(args.data, args.supplement)
    groups = ''.join(data['groups'].values())
    if data['schema'] != 1 or len(groups) != len(data['glyphs']) or set(groups) != set(data['glyphs']):
        raise ValueError('The generated dataset does not match the character catalog')
    metrics = json.loads(args.metrics.read_text(encoding='utf-8'))
    if metrics['font'] != data['font']['sha256'] or not set(groups) <= metrics['glyphs'].keys():
        raise ValueError('Typesetting metrics must cover the catalog and match the font')
    report = check_catalog(data['glyphs'])
    if args.marker_report:
        args.marker_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), 'utf8')
    if args.position_report:
        from position_audit import write_position_report
        kanji = {c: data['glyphs'][c] for group, chars in data['groups'].items()
                 if group not in ('hiragana', 'katakana') for c in chars}
        write_position_report(kanji, args.position_report)
    data['typesetting'] = metrics
    template = (HERE/'app.html').read_text(encoding='utf-8')
    template = select_fonts(template, bool(args.pages), data['glyphs'])
    if template.count('__GLYPH_DATA__') != 1:
        raise ValueError('The HTML template has no unique slot for the data')
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    html = template.replace('__GLYPH_DATA__', payload)
    if args.pages:
        if data['font']['family'] != 'Noto Sans JP' or len(html.encode('utf-8')) > 25 * 1024 * 1024:
            raise ValueError('Unexpected font or oversized Pages asset')
        (args.pages/'_headers').write_text('/*\n  X-Robots-Tag: noindex, nofollow\n', encoding='utf-8')
        shutil.copyfile(HERE.parent/'assets/OFL-Noto-Sans-JP.txt', args.pages/'OFL-Noto-Sans-JP.txt')
        (args.pages/'index.html').write_bytes(html.encode('utf-8'))
    else:
        args.output.write_text(html, encoding='utf-8')


if __name__ == '__main__':
    main()
