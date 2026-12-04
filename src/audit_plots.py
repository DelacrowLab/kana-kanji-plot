"""Audit generated endpoint data without opening a font or rerunning the fitter."""
import argparse
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import ZipFile

import fontTools
import numpy as np
import scipy
from fontTools.svgLib.path import parse_path

from alignment import disk_fits
from branch_audit import branch_findings
from cap_audit import roof_cap_findings, short_dot_findings
from catalog_data import HERE, load_catalog
from component_audit import component_findings, examples, hook_centers, enclosure_findings
from containment import InkBoundary, RADIUS
from geometry import SamplingPen
from marker_counts import inspect_markers
from native_contour import LIBRARY
from plot_font import normalize_kana_input, remaining_findings
from plot_groups import read_groups
from roof_alignment import align_roofs
from stroke_axis import center_stroke_axes
from terminal_contacts import align_terminals
from position_audit import AXIS_COMPONENTS, SOURCES, SUPPORTED, check_record, read_stroke_record
from stroke_checks import check_character, check_deer


ROOT = HERE.parent
FACES = {'yu': 'YuGothic-Regular', 'hira': 'HiraKakuProN-W3'}
HTML = ROOT / 'かなの筆順プロット.html'


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def references():
    return load_catalog(HERE/'combined.json')['glyphs'], read_json(SOURCES/'gothic-reviewed.json')


@lru_cache(maxsize=1)
def pen_sources():
    return read_json(HERE/'stroke-source.json'), ZipFile(SOURCES/'kanjivg.zip')


@lru_cache(maxsize=512)
def pen_record(ch):
    kana, archive = pen_sources()
    if ch in kana['characters']:
        paths = kana['characters'][ch]
        return paths, [''] * len(paths), []
    return read_stroke_record(archive, kana['commit'], ch, SUPPORTED | AXIS_COMPONENTS | {'鹿', '欠', '亠', '馬', '鳥', '魚', '⺍', 'ツ', '⺤'} | {key.split(':')[0] for key in examples()})


def issue(level, kind, **data):
    return {'level': level, 'kind': kind, **data}


def approved(ch, face, glyph, radii):
    catalog, gothic = references()
    outline = glyph['outline']
    published = catalog.get(ch)
    findings = []
    review = None
    wanted = []
    if face in ('noto', 'input') and published and published['outline'] == outline:
        golden = published['strokes']
        if len(golden) == len(glyph['strokes']):
            for i, row in enumerate(golden, 1):
                for side in (0, 1):
                    wanted.append((i, side, row[2*side:2*side+2]))
            expected = published.get('radii', [[RADIUS, RADIUS]] * len(golden))
            if not np.allclose(radii, expected, atol=.005, rtol=0):
                findings.append(issue('error', 'published-radius'))
    elif face == 'noto' and published:
        findings.append(issue('error', 'catalog-outline'))
    else:
        signature = digest(outline.encode())
        for key, name in FACES.items():
            if face not in (key, 'input'):
                continue
            record = gothic[name].get(ch)
            if not record:
                continue
            if signature != record['outline']:
                if face == key:
                    findings.append(issue('error', 'catalog-outline'))
                continue
            wanted = [(n, s, after) for n, s, _, after in record['points']]
            expected = record.get('adjustedRadius', record['radius'])
            if not np.allclose(radii, expected, atol=.005, rtol=0):
                findings.append(issue('error', 'reviewed-radius', expected=expected))
            review = record.get('verifiedWarnings')
            break
    for n, side, target in wanted:
        actual = glyph['strokes'][n-1][2*side:2*side+2]
        if actual != target:
            findings.append(issue('error', 'calibrated-endpoint', stroke=n, side=side,
                                  actual=actual, expected=target))
    return findings, review


def section(ink, axis, at, near, tolerance, low=1, high=18):
    """Nearest isolated ink band crossing the scan line, in glyph coordinates."""
    start, end = ink.a[:,axis], ink.b[:,axis]
    cut = (start > at) != (end > at)
    hits = np.sort(ink.a[cut,1-axis] + (at-start[cut])*ink.v[cut,1-axis]/ink.v[cut,axis])
    choices = [(a+b)/2 for a,b in zip(hits[::2],hits[1::2])
               if low <= b-a <= high and abs((a+b)/2-near) <= tolerance]
    return min(choices, key=lambda v: abs(v-near)) if choices else None


def left_hook_findings(rows, types, radii, ink):
    """Trace a left-facing exposed tip from the last part of its upright."""
    for n, (row, kind) in enumerate(zip(rows, types)):
        if not kind.startswith(('㇚', '㇆', '㇉')):
            continue
        x, y = row[2:]
        hint = row[0] if kind.startswith('㇚') and 0 <= row[0]-x <= 35 else x
        shaft = [section(ink, 1, y-d, hint, 7, 3) for d in (9,12,15)]
        if None in shaft or np.ptp(shaft) > 3 or abs(np.median(shaft)-hint) > 5:
            continue
        trace = []
        last = y
        for col in np.arange(np.median(shaft)-5, x-40, -.65):
            center = section(ink, 0, col, last, 2 if trace else 5, high=16)
            if center is None:
                break
            last = center
            trace.append((col, center))
        if len(trace) < 10 or abs(last-y) > 9:
            continue
        coords = np.asarray(trace)
        radius = radii[n,1]
        fit = coords[ink.room(coords) >= radius+.07]
        if not len(fit):
            continue
        tip = fit[-1]
        probes = np.tile(tip,(10,1))
        probes[:,0] -= radius + np.arange(10)*.3
        if (x-tip[0] > (2.5 if kind.startswith('㇚') else 6) and np.min(ink.room(probes)) < 0
                and np.min(ink.room(np.linspace(row[2:],tip,12))) > 1):
            kind_code = 'left-hook-at-bend' if abs(x-np.median(shaft)) < 5 else 'recessed-hook'
            yield issue('review',kind_code,stroke=n+1,side=1,
                        actual=row[2:], measured=tip.round(2).tolist())


def stem_contacts(rows, types, groups, ink, radii):
    # The top of 欠 can be a bent stroke. Other hosts here are straight horizontals.
    hosts = [(i, row) for i,row in enumerate(rows)
             if types[i].startswith('㇐') and abs(row[3]-row[1]) < 2 and row[2]-row[0] > 17]
    entrances = {ids[2]: ids[1] for name, ids in groups if name=='欠' and len(ids)==4}
    for i, row in enumerate(rows):
        if i not in entrances and not types[i].startswith(('㇑','㇚')):
            continue
        x,y = row[:2]
        levels = [h[1] for j,h in hosts if j != i and h[0]+5 < x < h[2]-5]
        if i in entrances:
            levels.append(rows[entrances[i]][1])
        for level in levels:
            if not 1.5 < y-level <= 17 or row[3]-level < 15:
                continue
            left = [section(ink,0,x-d,level,4,2) for d in (7,9,12)]
            right = [section(ink,0,x+d,level,4,2) for d in (7,9,12)]
            left = [v for v in left if v is not None]
            right = [v for v in right if v is not None]
            if not left or not right or abs(np.median(left)-np.median(right)) > 2:
                continue
            yy = np.median(left+right)
            stem = [section(ink,1,yy+d,x,6,2) for d in (9,13,17)]
            if None in stem or np.ptp(stem)>4:
                continue
            xx = stem[0] - 9*(stem[-1]-stem[0])/8
            tip = np.array([xx, yy])
            if abs(xx-x)>5 or y-yy<1.5 or not disk_fits(ink,tip,radii[i,0],margin=0):
                continue
            # A joined outline can have a buried edge with zero clearance.
            # Sample ink membership along the stem to distinguish a real white gap.
            if np.min(ink.room(np.linspace(tip,[stem[-1],yy+17],85))) >= 0:
                yield issue('review','stem-below-contact',stroke=i+1,side=0,
                            actual=row[:2],measured=tip.round(2).tolist())
                break


def detailed_findings(ch, glyph, commands):
    kana, archive = pen_sources()
    groups = read_groups(archive, kana['commit'], ch, commands)
    original = np.array(glyph['strokes']).reshape(-1, 2, 2)
    for rule in ('roof-center', 'terminal-contact', 'axis-or-cap'):
        trial = deepcopy(glyph)
        trace = [['tip', 'tip'] for _ in commands]
        if rule == 'roof-center':
            align_roofs(trial, commands, groups, trace)
        elif rule == 'terminal-contact':
            align_terminals(trial, commands, trace)
        else:
            center_stroke_axes(trial, commands, trace, groups=groups, kana=ch in kana['characters'])
        proposed = np.array(trial['strokes']).reshape(-1, 2, 2)
        for stroke, side in zip(*np.where(np.linalg.norm(proposed-original, axis=2) > 1.0)):
            yield issue('review', rule, stroke=int(stroke)+1, side=int(side),
                        actual=original[stroke,side].tolist(), measured=proposed[stroke,side].tolist())


def component_dot_indices(types, groups):
    indices = set()
    for name, members in groups:
        if name in ('馬', '魚', '鳥'):
            indices.update(i for i in members if types[i].startswith('㇔'))
        elif name in ('⺍', 'ツ', '⺤'):
            indices.update(i for i in members[-3:] if types[i].startswith(('㇒', '㇔')))
    return indices


def inspect(ch, face, glyph, default_radius, deep=False, *, calibrated=True):
    if not isinstance(glyph, dict):
        return [issue('error', 'missing-glyph')]
    if not isinstance(glyph.get('outline'), str) or not glyph['outline'].strip():
        return [issue('error', 'empty-outline')]
    inspect_markers(ch, glyph)
    rows = glyph['strokes']
    commands, types, groups = pen_record(ch)
    if len(commands) != len(rows):
        return [issue('error', 'stroke-count', actual=len(rows), expected=len(commands))]
    radii = np.asarray(glyph.get('radii', [[default_radius]*2] * len(rows)), dtype=float)
    if radii.shape != (len(rows), 2) or not np.isfinite(radii).all() or np.any(radii <= 0):
        return [issue('error', 'invalid-radii')]
    findings, review = approved(ch, face, glyph, radii) if calibrated else ([], None)
    if np.ptp(radii) > .005:
        findings.append(issue('error', 'unequal-radii'))
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    contours = [np.asarray(path, dtype=float) for path in pen.paths if len(path) >= 3]
    if not contours:
        return findings + [issue('error', 'empty-outline')]
    ink = InkBoundary(contours, find_faces=False)
    points = np.asarray(rows, dtype=float).reshape(-1, 2)
    room = ink.room(points)
    for i in np.flatnonzero(room < radii.ravel() - 1e-7):
        # Overlapping strokes can have interior contour edges.
        if not disk_fits(ink, points[i], radii.ravel()[i], margin=-1e-7):
            findings.append(issue('error', 'circle-outside', stroke=int(i)//2+1, side=int(i)%2))
    roofs = [indices for name, indices in groups if name == '冖']
    checks = check_character(commands, rows, roofs, check_spacing=True, check_direction=True)
    checks.extend(('deer-hook', (n,)) for n in check_deer(rows, groups))
    for kind, strokes in sorted(set(remaining_findings(checks, review, glyph, commands))):
        findings.append(issue('review', kind, strokes=strokes))
    for name, ids in groups:
        if (name, len(ids)) in (('日',4), ('目',5)):
            starts = points[2*np.array(ids[:3])]
            if np.linalg.norm(starts[:2]-starts[2], axis=1).max() < 4:
                findings.append(issue('review', 'collapsed-box-rows', strokes=[i+1 for i in ids[:3]]))
    findings.extend(left_hook_findings(rows, types, radii, ink))
    findings.extend(branch_findings(rows, commands, contours, radii, ink, check_caps=deep))
    findings.extend(stem_contacts(rows, types, groups, ink, radii))
    findings.extend(enclosure_findings(rows, types, groups, ink, radii))
    findings.extend(hook_centers(rows, types, groups, ink, radii))
    findings.extend(component_findings(ch, rows, types, groups, ink, radii))
    _, _, measured = check_record((ch, dict(glyph, radii=radii.tolist()), commands, types, groups))
    findings.extend(issue('review', 'outline-landmark', **row) for row in measured)
    if deep:
        known_caps = {(v['stroke'], v['side']) for v in findings if v['kind'] == 'recessed-exposed-cap'}
        findings.extend(v for v in roof_cap_findings(rows, roofs, radii, ink)
                        if (v['stroke'], v['side']) not in known_caps)
        compact = component_dot_indices(types, groups)
        findings.extend(v for v in short_dot_findings(rows, types, contours, radii, ink, component_dots=compact)
                        if (v['stroke'], v['side']) not in known_caps)
        findings.extend(detailed_findings(ch, dict(glyph, radii=radii.tolist()), commands))
    for row in findings:
        if row['level'] == 'review' and 'actual' not in row:
            indices = row.get('strokes') or [row['stroke']]
            row['actual'] = [rows[i-1] for i in indices]
    return findings


def worker(task):
    ch, face, glyph, radius, *options = task
    try:
        return inspect(ch, face, glyph, radius, *options)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        return [issue('error', 'invalid-input-or-reference', detail=str(exc))]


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


def read_html(path):
    tag = '<script type="application/json" id="glyph-data">'
    text = path.read_text(encoding='utf8')
    start = text.index(tag) + len(tag)
    return json.loads(text[start:text.index('</script>', start)])


def revision():
    h = hashlib.sha256(repr((sys.version_info[:3], np.__version__, scipy.__version__,
                             fontTools.__version__, bool(LIBRARY))).encode())
    # Changes to the checker, reference paths or calibration invalidate cached verdicts.
    for path in sorted([*HERE.glob('*.py'), *HERE.glob('*.json'), *SOURCES.glob('*.py'),
                        *SOURCES.glob('*.json'), SOURCES/'kanjivg.zip']):
        if path.name.startswith('test_'):
            continue
        h.update(path.name.encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', dir=path.parent, encoding='utf8', delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, separators=(',', ':'))
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def new_findings(current, previous):
    """Errors always stay visible. Match advisory findings including measured coordinates."""
    changes = {}
    for key, rows in current.items():
        old = {json.dumps(r, sort_keys=True) for r in previous.get(key, [])}
        added = [r for r in rows if r['level'] == 'error' or json.dumps(r, sort_keys=True) not in old]
        if added:
            changes[key] = added
    return changes


def priority(rows):
    if any(row['level']=='error' for row in rows):
        return 0
    measured = {'recessed-exposed-cap', 'displaced-bar', 'displaced-branch', 'enclosure-row', 'hook-tip-center', 'component-analogue', 'left-hook-at-bend', 'recessed-hook', 'stem-below-contact', 'outline-landmark',
                'collapsed-box-rows', 'axis-or-cap', 'terminal-contact', 'roof-center'}
    return 1 if any(row['kind'] in measured for row in rows) else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='plot_font.py の出力JSON')
    parser.add_argument('--html', type=Path, help='検査する配布HTML')
    parser.add_argument('--face', choices=['noto', *FACES], action='append')
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--kanji', action='store_true', help='収録漢字の全水準を検査（かなを除く）')
    scope.add_argument('--joyo', action='store_true', help='常用漢字2,136字を検査')
    scope.add_argument('--text', help='指定文字だけを検査')
    parser.add_argument('--baseline', type=Path, help='前回のレポートと比較し、新しい要確認だけを表示')
    parser.add_argument('--report', type=Path, help='全指摘のJSON')
    parser.add_argument('--deep', action='store_true', help='払い・点・冠・直角の接合も輪郭から再測定')
    parser.add_argument('--cache', type=Path, default=ROOT/'.plot-audit-cache.json')
    parser.add_argument('--no-cache', action='store_true')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args(argv)
    if args.jobs < 1 or (args.input and (args.html or args.face)):
        parser.error('単独JSONには --face / --html を併用できません。--jobs は1以上です')
    paths = [p.resolve() for p in [args.input, args.html or (None if args.input else HTML),
                                     args.baseline, args.report, None if args.no_cache else args.cache] if p]
    if len(set(paths)) != len(paths):
        parser.error('入力・出力・キャッシュには別々のパスを指定してください')
    start = perf_counter()
    baseline, _ = references()
    html = args.html or HTML
    folder = html.parent/'font-plots'
    faces = list(dict.fromkeys(args.face or ['noto', *(k for k in FACES if (folder/k).is_dir())]))
    if args.input:
        data = read_json(args.input)
        faces = ['input']
    elif 'noto' in faces and (args.html or html.exists()):
        data = read_html(html)
    else:
        data = {'glyphs': baseline}
    glyphs = data['glyphs']
    if not isinstance(glyphs, dict):
        parser.error('glyphs は文字をキーとするオブジェクトで指定してください')
    expected = data.get('text', '') if args.input else baseline
    chars = list(dict.fromkeys(normalize_kana_input(args.text) if args.text is not None else [*expected, *glyphs]))
    if args.kanji:
        kana, _ = pen_sources()
        chars = [ch for ch in chars if ch not in kana['characters']]
    if args.joyo:
        chars = [entry['character'] for entry in read_json(SOURCES/'joyo-catalog.json')['entries']]
    if not chars or any(len(ch) != 1 for ch in chars):
        parser.error('検査対象の文字を確認してください')
    if not args.no_cache:
        version = revision()
        try:
            cache = read_json(args.cache)
            if cache['version'] != version or not isinstance(cache.get('entries'), dict):
                cache = {}
        except (OSError, ValueError, KeyError, TypeError):
            cache = {}
        cache = cache.get('entries', {})
    else:
        cache = {}
    tasks, pending, results = [], [], {}
    hits = 0
    for face in faces:
        for ch in chars:
            key = face+'/'+ch
            try:
                glyph = bundled(ch, face, folder) if face in FACES else glyphs.get(ch)
            except (ValueError, OSError) as exc:
                results[key] = [issue('error', 'invalid-file', detail=str(exc))]
                continue
            radius = data.get('radius', RADIUS) if face not in FACES else RADIUS
            signature = digest(json.dumps([glyph,radius], ensure_ascii=False, separators=(',', ':')).encode())
            cache_key = ('deep/' if args.deep else 'fast/') + key
            entry = cache.get(cache_key)
            if entry and entry[0] == signature:
                results[key] = entry[1]
                hits += 1
            else:
                tasks.append((ch, face, glyph, radius, args.deep))
                pending.append((key, cache_key, signature))
    def collect(answers):
        for (key, cache_key, signature), rows in zip(pending, answers):
            results[key] = rows
            cache[cache_key] = [signature, rows]
    if len(tasks) > 1 and args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as pool:
            collect(pool.map(worker, tasks, chunksize=24))
    else:
        collect(map(worker, tasks))
    if not args.no_cache and pending:
        write_json(args.cache, {'version': version, 'entries': cache})
    findings = {key: results[key] for key in sorted(results) if results[key]}
    counts = Counter(row['level'] for rows in findings.values() for row in rows)
    report = dict(mode='deep' if args.deep else 'fast', faces=faces, checked=len(results), cached=hits, seconds=round(perf_counter()-start, 3),
                  errors=counts['error'], review=counts['review'], findings=findings)
    visible = findings
    if args.baseline:
        previous = read_json(args.baseline)
        visible = new_findings(findings, previous['findings'])
        report['newReview'] = sum(row['level'] == 'review' for rows in visible.values() for row in rows)
        report['changes'] = visible
    if args.report:
        write_json(args.report, report)
    print(f"{', '.join(faces)}　{len(results):,}字形　エラー {report['errors']}件　要確認 {report['review']}件"
          f"　{report['seconds']}秒（キャッシュ {hits:,}字形）")
    if args.baseline:
        print(f"今回増えた要確認 {report['newReview']}件")
    ordered = sorted(visible, key=lambda key: (priority(visible[key]), key))
    for key in ordered[:10]:
        row = min(visible[key], key=lambda r: priority([r]))
        strokes = row.get('strokes') or ([row['stroke']] if 'stroke' in row else [])
        location = '・'.join(map(str, strokes))
        if location:
            location = f'第{location}画'
        print(key, location, row['kind'])
    return 2 if counts['error'] else int(bool(visible))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as exc:
        print(f'検査できませんでした: {exc}', file=sys.stderr)
        sys.exit(2)
