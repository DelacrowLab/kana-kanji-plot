"""Replay historical repairs on held-out characters, with all same-glyph calibration disabled."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

from audit_plots import ROOT, SOURCES, FACES, bundled, inspect, read_json, references, write_json
from build_audit_examples import reserved

NEW_RULES = {'enclosure-row', 'hook-tip-center', 'component-analogue'}


def at_endpoint(findings, number, side):
    role = ('start', 'end')[side]
    return {(r['kind'], r.get('feature'), r.get('stroke'), r.get('side'), tuple(r.get('strokes', ())))
            for r in findings if (r.get('stroke') == number and r.get('side') in (side, role))
            or number in r.get('strokes', ())}


def replay(job):
    face, ch, record = job
    glyph = (deepcopy(references()[0][ch]) if face=='noto'
             else bundled(ch, face, ROOT/'font-plots'))
    if not glyph:
        raise ValueError(f'{face}/{ch} の配布データが必要です')
    clean = inspect(ch, face, glyph, 4, calibrated=False)
    counts = Counter()
    for number, side, original, corrected in record['points']:
        row = glyph['strokes'][number-1]
        selection = slice(2*side, 2*side+2)
        if row[selection] != corrected:
            raise ValueError(f'校正後の座標が一致しません: {face}/{ch}/{number}')
        row[selection] = original
        damaged = inspect(ch, face, glyph, 4, calibrated=False)
        row[selection] = corrected
        before = at_endpoint(clean, number, side)
        gained = at_endpoint(damaged, number, side) - before
        counts['points'] += 1
        counts['previouslyDetected'] += any(f[0] not in NEW_RULES for f in gained)
        counts['detected'] += bool(gained)
        counts['newRuleOnCorrectedPoint'] += any(f[0] in NEW_RULES for f in before)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    jobs = []
    for face in ('noto', *FACES):
        records = (read_json(SOURCES/'component-reviewed.json') if face=='noto'
                   else references()[1][FACES[face]])
        jobs.extend((face,ch,r) for ch,r in records.items() if reserved(ch) and r['points'])
    counts = Counter()
    with ProcessPoolExecutor(4) as pool:
        for result in pool.map(replay, jobs, chunksize=8):
            counts.update(result)
    summary = dict(characters=len({ch for _,ch,_ in jobs}), **counts)
    if args.report:
        write_json(args.report, summary)
    print(summary)


if __name__ == '__main__':
    main()
