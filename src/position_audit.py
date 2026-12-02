"""Report candidate endpoints on neighboring ink before publishing a kanji layer."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from fontTools.svgLib.path import parse_path

from component_axes import COMPONENTS as AXIS_COMPONENTS, features as axis_features, measurements
from geometry import FRAME, SamplingPen, fit_reference
from position_checks import PositionCheck, SUPPORTED
from winding_mask import winding_mask
from upward_hooks import HOOK_TYPES, MIN_MOVE, measure_hooks

HERE = Path(__file__).resolve().parent
SOURCES = HERE.parent / 'sources'
sys.path.insert(0, str(SOURCES))
from kanjivg_source import read_stroke_record


def check_record(record):
    character, glyph, commands, types, components = record
    if len(commands) != len(glyph['strokes']):
        raise ValueError(f'{character}: fitted stroke count differs from KanjiVG')
    hooks = [i for i, kind in enumerate(types) if kind.startswith(HOOK_TYPES)]
    axes = axis_features(components, types)
    components = [group for group in components if group[0] in SUPPORTED]
    if not components and not hooks and not axes:
        return character, False, []
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    contours = [np.asarray(path) for path in pen.paths]
    rows = []
    measured = False
    if components:
        reference = np.asarray([p[[0, -1]] for p in fit_reference(commands, contours)])
        checker = PositionCheck(glyph, reference, types, winding_mask(contours, FRAME, 1))
        rows = checker.inspect(components)
        measured = checker.measured
    terminals = measure_hooks(glyph, hooks, contours)
    for n, (target, _) in terminals.items():
        actual = glyph['strokes'][n][2:]
        if np.linalg.norm(target - actual) >= MIN_MOVE:
            rows.append(dict(stroke=n+1, side='end', component=types[n], feature='upward-hook',
                             actual=actual, measured=target.tolist()))
    landmarks = measurements(glyph, axes, contours)
    for (n,side),(feature, target) in landmarks.items():
        actual = glyph['strokes'][n][side*2:side*2+2]
        if actual != target.tolist():
            rows.append(dict(stroke=n+1, side=('start','end')[side], component=feature.split('-')[0],
                             feature=feature, actual=actual, measured=target.tolist()))
    return character, measured or bool(terminals) or bool(landmarks), rows


def audit_positions(glyphs, jobs=1):
    commit = json.loads((HERE / 'grade1-source.json').read_text('utf8'))['commit']
    with ZipFile(SOURCES / 'kanjivg.zip') as archive:
        records = ((c, g, *read_stroke_record(archive, commit, c, SUPPORTED | AXIS_COMPONENTS)) for c, g in glyphs.items())
        if jobs == 1:
            results = list(map(check_record, records))
        else:
            with ProcessPoolExecutor(jobs) as pool:
                results = list(pool.map(check_record, records, chunksize=24))
    findings = {c: rows for c, _, rows in results if rows}
    return {
        'charactersChecked': len(glyphs),
        'charactersMeasured': sum(measured for _, measured, _ in results),
        'charactersFlagged': len(findings),
        'findings': findings,
    }


def write_position_report(glyphs, path, jobs=1):
    report = audit_positions(glyphs, jobs)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), 'utf8')
    print(
        f"端点の位置検査：{report['charactersChecked']}字を走査、{report['charactersMeasured']}字で輪郭を実測、"
        f"{report['charactersFlagged']}字が確認候補。{path}"
    )
