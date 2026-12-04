"""Embed the precomputed table in a single, offline HTML file."""

from catalog_data import load_catalog
from marker_counts import check_catalog

import argparse
import base64
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--supplement', type=Path, help='supplementary glyph table for a custom base')
    parser.add_argument('--data', type=Path, default=HERE/'combined.json')
    parser.add_argument('--metrics', type=Path, default=HERE/'type-metrics.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--marker-report', type=Path, help='write distinct-position parity and shared endpoints as JSON')
    parser.add_argument('--position-report', type=Path, help='check fitted kanji endpoints against the printed strokes')
    args = parser.parse_args()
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
    for key in ('yu', 'hira'):
        relative = f'font-plots/{key}/label.woff'
        sample = HERE.parent / relative
        if sample.exists():
            encoded = base64.b64encode(sample.read_bytes()).decode('ascii')
            template = template.replace(f'url("{relative}")', f'url("data:font/woff;base64,{encoded}")')
    if template.count('__GLYPH_DATA__') != 1:
        raise ValueError('The HTML template has no unique slot for the data')
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    args.output.write_text(template.replace('__GLYPH_DATA__', payload), encoding='utf-8')


if __name__ == '__main__':
    main()
