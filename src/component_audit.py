"""Compare reviewed landmarks in *other* characters to the local ink of a shared component."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from alignment import disk_fits

SOURCE = Path(__file__).resolve().parent.parent / 'sources' / 'component-examples.json'
# Local signed distances distinguish a tip, a bend, a rail and a crossing.
OFFSETS = np.array([(x, y) for y in (-7, 0, 7) for x in (-7, 0, 7)]
                   + [(0, -3), (-3, 0), (3, 0), (0, 3)], dtype=float)
SEARCH = np.array([(x, y) for x in (-2, 0, 2) for y in (-2, 0, 2)], dtype=float)


def pattern(name, types, ids):
    return name + ':' + ''.join(types[i].split('/')[0].rstrip('abc') for i in ids)


def local_profile(ink, positions):
    samples = positions[:, None, :] + OFFSETS
    return ink.room(samples.reshape(-1, 2)).reshape(len(positions), -1).clip(-9, 9)


@lru_cache(maxsize=1)
def examples():
    index = {}
    for group, roles in json.loads(SOURCE.read_text('utf8')).items():
        index[group] = {}
        for role, entries in roles.items():
            donors, anchors, profiles = zip(*entries)
            index[group][int(role)] = np.array(donors), np.array(anchors), np.array(profiles)
    return index


def predictions(points, role, entries, character):
    donors, templates, profiles = entries
    # Exclude the tested point from both the transformation and its residual.
    keep = np.arange(len(points)) != role
    anchors = templates[:, keep]
    center = anchors.mean(axis=1, keepdims=True)
    source = anchors-center
    observed = points[keep]
    target_center = observed.mean(axis=0)
    variance = np.sum(source**2, axis=1)
    scale = (source * (observed-target_center)).sum(axis=1) / np.maximum(variance, 1)
    error = np.linalg.norm(source*scale[:, None]+target_center-observed, axis=2)
    eligible = ((donors != character) & (variance.min(axis=1) > 50)
                & (scale.min(axis=1) >= .72) & (scale.max(axis=1) <= 1.39)
                & (error.max(axis=1) <= 4) & (error.mean(axis=1) <= 1.65))
    for i in np.flatnonzero(eligible):
        projected = (templates[i,role]-center[i,0])*scale[i]+target_center
        yield donors[i], projected, profiles[i], error[i].mean()


def component_findings(ch, rows, types, groups, ink, radii):
    library = examples()
    emitted = set()
    for name, ids in groups:
        roles = library.get(pattern(name, types, ids))
        if not roles:
            continue
        points = np.asarray([rows[i] for i in ids]).reshape(-1, 2)
        for role, entries in roles.items():
            stroke, side = ids[role//2], role%2
            if (stroke,side) in emitted:
                continue
            actual = points[role]
            candidates = list(predictions(points, role, entries, ch))
            if not candidates:
                continue
            actual_profile = local_profile(ink,actual[None])[0]
            votes = []
            for donor, predicted, profile, residual in candidates:
                # If a comparable example supports the current location, abstain.
                old_error = np.mean(abs(actual_profile-profile))
                if np.linalg.norm(predicted-actual) <= 2 and old_error < 1:
                    votes = []
                    break
                if np.linalg.norm(predicted-actual) < 1.5:
                    continue
                locations = predicted+SEARCH
                costs = np.mean(abs(local_profile(ink,locations)-profile),axis=1)
                best = np.argmin(costs + .05*np.linalg.norm(SEARCH,axis=1))
                q = locations[best]
                if (costs[best] <= 1.15 and old_error-costs[best] > .8
                        and np.linalg.norm(q-actual) > 2.2
                        and disk_fits(ink,q,radii[stroke,side],margin=0)):
                    votes.append((str(donor),q,costs[best]+.2*residual))
            if not votes:
                continue
            donor, q, score = min(votes,key=lambda item:item[2])
            support = {c for c,p,_ in votes if np.linalg.norm(p-q)<2.5}
            if len(support) < 2 and score > .55:
                continue
            if any(np.linalg.norm(p-q)>4 for _,p,_ in votes):
                continue
            row = rows[stroke]
            if types[stroke].startswith('㇐') and abs(row[1]-row[3]) < 1.2 and abs(q[1]-actual[1]) > 2:
                # A donor's upright may protrude farther beyond the rail. Keep the
                # recipient's horizontal endpoint if it is already on that rail's axis.
                toward = np.sign(row[0]-row[2]) if side else np.sign(row[2]-row[0])
                probe = actual[0]+toward*min(10, abs(row[2]-row[0])*.35)
                if any(2<b-a<18 and abs((a+b)/2-actual[1])<1.2 for a,b in ink_bands(ink,0,probe)):
                    continue
            emitted.add((stroke,side))
            yield dict(level='review',kind='component-analogue',component=name,stroke=stroke+1,
                       side=side,actual=actual.tolist(),measured=q.round(2).tolist(),examples=sorted(support))


def ink_bands(ink, axis, at):
    """Nonzero winding intervals, including overlapping contours at a junction."""
    start, end = ink.a[:,axis], ink.b[:,axis]
    cut = (start > at) != (end > at)
    hits = ink.a[cut,1-axis] + (at-start[cut])*ink.v[cut,1-axis]/ink.v[cut,axis]
    if not len(hits):
        return ()
    order = np.argsort(hits)
    winding = np.cumsum(np.sign((end-start)[cut][order]))
    exterior = np.r_[True, winding[:-1] == 0]
    return zip(hits[order][exterior & (winding != 0)], hits[order][(~exterior) & (winding == 0)])


def hook_centers(rows, types, groups, ink, radii):
    # Some components use the upright stroke label even when the printed tip turns left.
    vertical_hooks = {ids[-1] for name,ids in groups if name=='可' and len(ids)==5}
    for n, row in enumerate(rows):
        if n not in vertical_hooks and not types[n].startswith('㇚'):
            continue
        x,y = row[2:]
        if row[3]-row[1]<14 or abs(x-row[0])>53:
            continue
        shaft = []
        for dy in (10,14,18):
            bands = [(a+b)/2 for a,b in ink_bands(ink,1,y-dy)
                     if 2<=b-a<=19 and abs((a+b)/2-row[0])<10]
            if len(bands)==1:
                shaft.append(bands[0])
        if len(shaft)<2 or np.ptp(shaft)>2.5:
            continue
        last = y
        trail = []
        for xx in np.arange(np.median(shaft)-4, np.median(shaft)-55, -.35):
            bands = [(a+b)/2 for a,b in ink_bands(ink,0,xx)
                     if 1<=b-a<=18 and abs((a+b)/2-last)<(1.8 if trail else 8)]
            if len(bands)!=1:
                if trail:
                    break
                continue
            last = bands[0]
            trail.append((xx,last))
        if len(trail)<15:
            continue
        positions = np.array(trail)
        radius = radii[n,1]
        fit = positions[ink.room(positions)>=radius+.075]
        if not len(fit):
            continue
        q = fit[-1]
        probes = np.tile(q,(12,1))
        probes[:,0] -= radius+np.arange(12)*.25
        if (np.min(ink.room(probes)) >= 0 or np.linalg.norm(q-row[2:]) <= 1.65
                or abs(q[1]-y)>8 or np.min(ink.room(np.linspace(q,row[2:],15))) <= 0):
            continue
        yield dict(level='review',kind='hook-tip-center',stroke=n+1,side=1,
                   actual=row[2:],measured=q.round(2).tolist())


def enclosure_findings(rows, types, groups, ink, radii):
    """Read the levels of a closed 日/目-like enclosure at three interior sections."""
    checked = set()
    for _, ids in groups:
        if not 3 <= len(ids) <= 8 or tuple(ids) in checked:
            continue
        kinds = [types[i][:1] for i in ids]
        if (kinds[:2] != ['㇑','㇕'] or kinds[-1]!='㇐'
                or any(kind not in ('㇐','㇑') for kind in kinds[2:])):
            continue
        checked.add(tuple(ids))
        bars = [i for i in ids[2:] if types[i].startswith('㇐')]
        if len(bars)<2:
            continue
        left, bottom, right, end_y = rows[bars[-1]]
        width = right-left
        if width<13 or abs(bottom-end_y)>3:
            continue
        top = np.array([rows[i][:2] for i in ids[:2]])
        levels = np.array([rows[i][:2] for i in bars])
        if (np.linalg.norm(top[0]-top[1])<3 and np.min(np.diff(
                np.r_[top[:,1].mean(),levels[:,1]]))>4
                and all(abs(rows[i][1]-rows[i][3])<3 for i in bars)):
            continue
        probes = []
        count = len(bars)+1
        for fraction in (.22,.34,.48,.62,.78):
            x = left+width*fraction
            centers = [(a+b)/2 for a,b in ink_bands(ink,0,x) if 1.5<b-a<19 and b<bottom+14]
            if len(centers)<count or abs(centers[-1]-bottom)>3:
                continue
            band = np.array(centers[-count:])
            gaps = np.diff(band)
            if min(gaps)>=6 and max(gaps)<=min(gaps)*2:
                probes.append(band)
        if len(probes)<3:
            continue
        levels = np.median(probes,axis=0)
        if sum(max(abs(probe-levels))<1.6 for probe in probes)<3:
            continue
        # Reject an adjacent box above the real one: both sidewalls must extend
        # through each interval and the selected rails must share those walls.
        left_wall = []
        for y in (levels[:-1]+levels[1:])/2:
            spans = [(a+b)/2 for a,b in ink_bands(ink,1,y) if 2<=b-a<=18]
            if not spans or min(abs(x-right) for x in spans)>4:
                break
            x = min(spans,key=lambda v:abs(v-left))
            if abs(x-left)>4:
                break
            left_wall.append(x)
        if len(left_wall)!=len(bars) or np.ptp(left_wall)>2.5:
            continue
        for n,level in [(ids[0],0),(ids[1],0)]+[(i,j+1) for j,i in enumerate(bars)]:
            for side in ((0,) if level==0 else (0,1)):
                actual = np.array(rows[n][2*side:2*side+2])
                y = levels[level]
                if abs(actual[1]-y)<5 or min(abs(actual[1]-levels))>3:
                    continue
                q = np.array([right if side else np.median(left_wall),y])
                if abs(actual[0]-q[0])<5 and disk_fits(ink,q,radii[n,side],margin=0):
                    yield dict(level='review',kind='enclosure-row',stroke=n+1,side=side,
                               actual=actual.tolist(),measured=q.round(2).tolist())
