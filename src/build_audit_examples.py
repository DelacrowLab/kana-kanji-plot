"""Build compact, outline-checked component examples from reviewed endpoints."""
from collections import defaultdict
import hashlib
import json

import numpy as np
from fontTools.svgLib.path import parse_path

from audit_plots import ROOT, FACES, SOURCES, bundled, pen_sources, read_json, references
from component_audit import SOURCE, local_profile, pattern
from containment import InkBoundary
from geometry import SamplingPen
from position_audit import read_stroke_record


def reserved(ch):
    # Reserve whole characters, including every face, for out-of-sample evaluation.
    return hashlib.sha256(ch.encode()).digest()[0] % 3 == 0


def build():
    catalog, gothic = references()
    kana, archive = pen_sources()
    index = defaultdict(lambda: defaultdict(list))
    for face in ('noto', *FACES):
        records = (read_json(SOURCES/'component-reviewed.json') if face=='noto'
                   else gothic[FACES[face]])
        for ch, record in sorted(records.items()):
            if reserved(ch) or not record['points'] or ch in kana['characters']:
                continue
            glyph = catalog[ch] if face=='noto' else bundled(ch,face,ROOT/'font-plots')
            if not glyph or hashlib.sha256(glyph['outline'].encode()).hexdigest()!=record['outline']:
                raise ValueError(f'校正時の配布字形が必要です: {face}/{ch}')
            _, types, groups = read_stroke_record(archive,kana['commit'],ch,None)
            pen = SamplingPen()
            parse_path(glyph['outline'],pen)
            ink = InkBoundary([np.asarray(p) for p in pen.paths],find_faces=False)
            for name, ids in groups:
                if not 3 <= len(ids) <= 10:
                    continue
                key = pattern(name,types,ids)
                rows = np.array([glyph['strokes'][i] for i in ids]).reshape(-1,2)
                for n, s, _, final in record['points']:
                    if n-1 not in ids:
                        continue
                    role = ids.index(n-1)*2+s
                    if list(rows[role]) != final:
                        raise ValueError(f'校正点の不一致: {face}/{ch}/{n}')
                    profile = local_profile(ink,rows[role:role+1])[0]
                    index[key][role].append([ch,rows.tolist(),profile.round(2).tolist()])
    result = {}
    for key,roles in sorted(index.items()):
        kept = {n:v for n,v in roles.items() if len({r[0] for r in v}) >= 2}
        if kept:
            result[key] = kept
    lines = [json.dumps(key, ensure_ascii=False) + ': ' + json.dumps(roles, ensure_ascii=False,
             separators=(',', ':')) for key, roles in result.items()]
    SOURCE.write_text('{\n' + ',\n'.join(lines) + '\n}\n', 'utf8')


if __name__ == '__main__':
    build()
