"""Match KanjiVG strokes to oriented features of a font outline."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fontTools.svgLib.path import parse_path
from fontTools.ttLib import TTFont

from containment import InkBoundary
from marker_size import enlarge_markers
from enclosed_dots import fit_enclosed_dots
from font_components import folded_arm
from alignment import align_contacts, disk_fits
from stroke_axis import center_stroke_axes
from terminal_contacts import align_terminals
from component_junctions import align_radical
from square_contacts import align_enclosure_base, align_see_base, align_square_contacts, align_ten_top
from falling_geometry import fit_automatic_falls, fit_wood_left_tip
from component_axes import align_component_axes
from upward_hooks import align_upward_hooks
from plot_groups import load_groups
from roof_alignment import align_roofs
from geometry import (FRAME, SamplingPen, adjacent, caps, connections, column_points, fit_reference, mask_for, polygon_area,
                      resample, thin, unit)
from winding_mask import winding_mask
from precompute import Builder, HERE, read_json
from position_audit import write_position_report

@dataclass
class Tip:
    point: np.ndarray
    direction: np.ndarray
    kind: str
    owner: int


def winding_parts(contours):
    # Counters inside a merged enclosure belong to its enclosing contour.
    outer = [p for p in contours if polygon_area(p) > 0]
    holes = [p for p in contours if polygon_area(p) < 0]
    groups = [[p] for p in outer]
    for hole in holes:
        pt = hole[0]
        eligible = [i for i,p in enumerate(outer) if mask_for([p])[round(pt[1]),round(pt[0])]]
        if not eligible:
            raise ValueError('Unowned counter')
        groups[min(eligible,key=lambda i:abs(polygon_area(outer[i])))].append(hole)
    return groups


def axial_features(parts, owner, boundary=None):
    # Around a square counter the inner corners and the outside corners jointly
    # locate the axes of the strokes, even when the font stores them as one shape.
    mask = mask_for(parts)
    # Thinning only reads the eight neighbors. A one-pixel background border
    # preserves the result while skipping empty space around each contour.
    ys,xs = np.nonzero(mask)
    left,top = max(0,xs.min()-1),max(0,ys.min()-1)
    medial = thin(mask[top:ys.max()+2, left:xs.max()+2])
    origin = np.array([left,top])
    spine = (column_points(medial)+origin).astype(float)
    points = []
    if boundary is None:
        boundary = InkBoundary(parts)
    for mid,n,_,_ in boundary.faces:
        points.append(Tip(mid, n, 'face', owner))
    for p,n in caps(medial):
        p = p+origin
        if not any(np.linalg.norm(p-q.point)<15 and n@q.direction>.6 for q in points):
            points.append(Tip(p.astype(float),n,'tip',owner))
    # Locate row and column runs from the two opposite edges of straight ink.
    line_axes = []
    for vertical in (False,True):
        occupied = mask.T if vertical else mask
        rows = np.pad(occupied.T, ((0,0),(1,1)))
        along, edges = np.nonzero(rows[:,:-1] != rows[:,1:])
        start, end = edges[::2], edges[1::2]
        valid = (end-start >= 4) & (end-start <= 20)
        centers = np.column_stack((along[::2][valid], (start[valid]+end[valid]-1)/2))
        lines = []
        if len(centers):
            for center in np.unique(centers[:,1].round()):
                near = centers[np.abs(centers[:,1]-center)<=1]
                u = np.unique(near[:,0])
                for run in np.split(u,np.flatnonzero(np.diff(u)>15)+1):
                    if len(run)<10 or (run[-1]-run[0])<11:
                        continue
                    inside = near[(near[:,0]>=run[0]) & (near[:,0]<=run[-1])]
                    lines.append((np.median(inside[:,1]),run[0]-8,run[-1]+8,len(run)))
        line_axes.append(sorted(lines,key=lambda x:-x[3]))
    for y,x0,x1,hlen in line_axes[0]:
        for x,y0,y1,vlen in line_axes[1]:
            if not (x0<=x<=x1 and y0<=y<=y1 and mask[round(y),round(x)]):
                continue
            p = np.array([x,y])
            if any(q.kind=='joint' and np.linalg.norm(q.point-p)<4 for q in points):
                continue
            points.append(Tip(p,np.zeros(2),'joint',owner))
    # Short vertical walls of a shallow box can disappear in skeletonization.
    # Measure the two walls bordering each rectangular counter directly.
    for hole in parts[1:]:
        low = hole.min(axis=0)
        high = hole.max(axis=0)
        size = high-low
        if min(size)<2 or abs(polygon_area(hole))<.94*np.prod(size):
            continue
        cx,cy=np.rint((low+high)/2).astype(int)
        walls=[]
        for line,mid in ((mask[cy,:],cx),(mask[:,cx],cy)):
            runs=np.flatnonzero(np.diff(np.r_[False,line,False]))
            runs=runs.reshape(-1,2)
            before=runs[runs[:,1]<=mid]
            after=runs[runs[:,0]>mid]
            if not len(before) or not len(after):
                break
            edges=np.array([before[-1],after[0]])
            if np.max(edges[:,1]-edges[:,0])>20:
                break
            walls.append((edges.sum(axis=1)-1)/2)
        if len(walls)==2:
            for x in walls[0]:
                for y in walls[1]:
                    p=np.array([x,y])
                    if mask[round(y),round(x)] and not any(t.kind=='joint' and np.linalg.norm(t.point-p)<4 for t in points):
                        points.append(Tip(p,np.zeros(2),'joint',owner))
    return points,spine


def dist_to_cloud(points, cloud):
    dx = points[:, 0, None] - cloud[:, 0]
    dy = points[:, 1, None] - cloud[:, 1]
    return np.sqrt((dx * dx + dy * dy).min(axis=1))


def rank_end(path, tips, clouds):
    length = np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
    distances = np.minimum(np.array([4,8,13,20,29,38]), np.linspace(.16,.85,6)*length)
    probe = resample(path, distances/max(length,.01))-path[0]
    trend = unit(probe[2])
    whole = resample(path,np.linspace(.05,.95,13))
    affinity = [np.mean(np.minimum(22,dist_to_cloud(whole,cloud))) for cloud in clouds]
    options=[]
    for k,t in enumerate(tips):
        gap=np.linalg.norm(t.point-path[0])
        if gap>88:
            continue
        local = np.minimum(14,dist_to_cloud(t.point+probe,clouds[t.owner]))
        heading = t.direction@trend
        prior = {'face':0,'tip':3,'joint':5}[t.kind]
        if t.kind!='joint':
            prior+=11.5*(1-heading)
        # The nib on the handwriting reference often tilts the first few pixels.
        # Longer samples disambiguate it from a parallel neighboring stroke.
        # Fonts may extend a bar well beyond the handwritten model. Error
        # across a stroke is more significant than error along its own axis.
        delta=t.point-path[0]
        transverse=np.linalg.norm(delta-(delta@trend)*trend)
        cost=.27*gap+.34*transverse+.85*local.mean()+.42*affinity[t.owner]+prior
        options.append((cost,k))
    for owner,cloud in enumerate(clouds):
        delta = np.linalg.norm(cloud-path[0],axis=1)
        node=int(np.argmin(delta))
        if delta[node]>29:
            continue
        p=cloud[node]
        cost=26+.55*delta[node]+dist_to_cloud(p+probe,cloud).clip(max=14).mean()+.42*affinity[owner]
        options.append((cost,Tip(p,np.zeros(2),'projected',owner)))
    options.sort(key=lambda v:v[0])
    return options[:10]


def ink_components(groups):
    masks = [mask_for(group) for group in groups]
    labels = list(range(len(groups)))
    for i, mask in enumerate(masks):
        for j in range(i):
            if labels[j] != labels[i] and np.any(mask & masks[j]):
                old, new = labels[j], labels[i]
                labels = [new if label == old else label for label in labels]
    return labels


def medial_distance(clouds):
    # Chamfer distance to the union of typeface centerlines, capped at 16 units.
    grid = np.full((FRAME, FRAME), 16., dtype=np.float32)
    x, y = np.concatenate(clouds).astype(int).T
    grid[y,x] = 0
    for _ in range(16):
        p = np.pad(grid,1,constant_values=16)
        grid = np.minimum.reduce((grid, 1+np.minimum.reduce((p[:-2,1:-1],p[2:,1:-1],p[1:-1,:-2],p[1:-1,2:])),
                                  1.414+np.minimum.reduce((p[:-2,:-2],p[:-2,2:],p[2:,:-2],p[2:,2:]))))
    return grid


def ordered_bars(indices, candidates):
    """Choose a distinct native bar for each reference row, from top to bottom."""
    states = [(float('-inf'), 0, [])]
    for i in indices:
        following = []
        for pair in candidates[i]:
            cost, _, left, right = pair
            top = min(left.point[1], right.point[1])
            options = [state for state in states if state[0] + 3 < top]
            if options:
                _, previous, rows = min(options, key=lambda state: state[1])
                following.append((max(left.point[1], right.point[1]), previous + cost, rows + [pair]))
        if not following:
            return []
        states = following
    return min(states, key=lambda state: state[1])[2]


def match(paths, tips, clouds, groups, elements=()):
    def resolve(k):
        return tips[k] if isinstance(k,int) else k
    # A bounded search keeps 12-stroke characters tractable. Only native
    # directional ends are exclusive; two strokes may share a junction.
    variants=[]
    components = ink_components(groups)
    distance = medial_distance(clouds)
    fractions = np.linspace(0, 1, 19)
    stacks = []
    for element, indices in elements:
        if element == '隹':
            bars = []
            for i in indices:
                dx, dy = paths[i][-1] - paths[i][0]
                if dx > 10 and abs(dy) < .2 * dx and np.ptp(paths[i][:,1]) < .25 * dx:
                    bars.append(i)
            if len(bars) == 4:
                stacks.append(sorted(bars, key=lambda i: paths[i][:,1].mean()))
    bar_candidates = {i: [] for stack in stacks for i in stack}
    for i, path in enumerate(paths):
        starts,ends=rank_end(path,tips,clouds),rank_end(path[::-1],tips,clouds)
        pairs=[]
        expected = path[-1] - path[0]
        expected_length = np.linalg.norm(expected)
        heading = expected / expected_length if expected_length > 12 else None
        for a,first in starts:
            for b,last in ends:
                f,l=resolve(first),resolve(last)
                actual = l.point - f.point
                length = np.linalg.norm(actual)
                if length < 3:
                    continue
                err=np.linalg.norm(actual - expected)
                score=a+b+.1*err + (3 if f.owner!=l.owner else 0)
                if components[f.owner] != components[l.owner]:
                    score += 85
                direction = actual / length
                if heading is not None:
                    score += 14*(1 - direction @ heading)
                if f.owner==l.owner and f.kind in ('face','tip') and l.kind in ('face','tip'):
                    span = np.ptp(clouds[f.owner] @ direction)
                    if length > .74*span:
                        score-=9
                bits=sum(1<<i for i in (first,last) if isinstance(i,int) and tips[i].kind in ('face','tip'))
                pairs.append((score,bits,f,l))
        if not pairs:
            raise ValueError('No candidate pair for a stroke')
        # Test the interior of each candidate stroke too. Interpolate the
        # endpoint displacements along the handwriting path, then compare it
        # with the nearest font centerline. This disambiguates nested boxes.
        begin = np.asarray([item[2].point for item in pairs])
        end = np.asarray([item[3].point for item in pairs])
        sample = resample(path, fractions)
        trace = (sample[None,:,:] + (begin-path[0])[:,None,:]*(1-fractions[:,None])
                 + (end-path[-1])[:,None,:]*fractions[:,None])
        x,y = np.moveaxis(np.clip(np.rint(trace),0,FRAME-1).astype(int),-1,0)
        penalty = distance[y,x].mean(axis=1)*1.6
        pairs = [(s+p, bits, f, l) for (s,bits,f,l),p in zip(pairs,penalty)]
        pairs.sort(key=lambda x:x[0])
        if i in bar_candidates:
            for item in pairs:
                _, _, left, right = item
                dx, dy = right.point - left.point
                if (left.owner == right.owner and left.kind in ('face','tip') and
                        right.kind in ('face','tip') and left.direction[0] > .75 and
                        right.direction[0] < -.75 and dx > 10 and abs(dy) < .15 * dx):
                    bar_candidates[i].append(item)
        variants.append(pairs[:22])
    beam={0:(0,[])}
    for pairs in variants:
        next_beam={}
        for used,(cost,history) in beam.items():
            for score,bits,f,l in pairs:
                total=cost+score+19*(used&bits).bit_count()
                key=used|bits
                if key not in next_beam or total<next_beam[key][0]:
                    next_beam[key]=(total,history+[(f,l,score)])
        beam=dict(sorted(next_beam.items(),key=lambda v:v[1][0])[:160])
    initial=min(beam.values(),key=lambda v:v[0])[1]
    chosen=[next(p for p in pairs if p[2] is f and p[3] is l)
            for pairs,(f,l,_) in zip(variants,initial)]
    # Nearby ends in the pen model usually meet in the font. Compare candidate
    # pairs with the other strokes so a closing bar reaches its own corner.
    joins=[[] for _ in paths]
    for i,path in enumerate(paths):
        for j,other in enumerate(paths[:i]):
            for k,pt in enumerate(path[[0,-1]]):
                for h,peer in enumerate(other[[0,-1]]):
                    d=np.linalg.norm(pt-peer)
                    if d<8:
                        weight=1.55*(1-d/12)
                        joins[i].append((k,j,h,weight))
                        joins[j].append((h,i,k,weight))
    for _ in range(5):
        changed=False
        for i,pairs in enumerate(variants):
            if not joins[i]:
                continue
            used=0
            for j,(_,bits,_,_) in enumerate(chosen):
                if j!=i: used |= bits
            def local_score(item):
                score,bits,*ends=item
                for k,j,h,weight in joins[i]:
                    gap=np.linalg.norm(ends[k].point-chosen[j][2+h].point)
                    score+=weight*min(32,max(0,gap-4))
                return score+19*(bits&used).bit_count()
            best=min(pairs,key=local_score)
            changed |= best is not chosen[i]
            chosen[i]=best
        if not changed: break
    for stack in stacks:
        heights = [np.mean([tip.point[1] for tip in chosen[i][2:]]) for i in stack]
        if min(np.diff(heights)) <= 0:
            for i, pair in zip(stack, ordered_bars(stack, bar_candidates)):
                chosen[i] = pair
    return [(f,l,cost) for cost,_,f,l in chosen]


def fit_enclosures(paths, boxes, clouds):
    """Register rectangular KanjiVG components to complete three-sided font frames."""
    paths=list(paths)
    for element,indices in boxes:
        if element not in ('口','日','目','田','罒'): continue
        model=np.concatenate([paths[i] for i in indices])
        lo,hi=model.min(axis=0),model.max(axis=0)
        span=hi-lo
        if min(span)<7: continue
        candidates=[]
        for cloud in clouds:
            low,high=cloud.min(axis=0),cloud.max(axis=0)
            size=high-low
            if min(size)<8 or np.any(size/span<.55) or np.any(size/span>2.4): continue
            center_error=np.abs((high+low-hi-lo)/2)
            if np.any(center_error>np.minimum(24,.38*span+7)): continue
            # Sample the top and both sides. Some fonts keep the closing bar
            # in a second outline and extend the upright slightly below it.
            f=np.linspace(.07,.93,11)
            samples=np.vstack([np.column_stack([f,f*0]),np.column_stack([f*0,f]),np.column_stack([f*0+1,f])])
            distances=dist_to_cloud(low+samples*size,cloud)
            if distances.max()>5.5 or distances.mean()>2.4: continue
            score=np.linalg.norm(center_error)+.22*np.linalg.norm(size-span)+1.5*distances.mean()
            candidates.append((score,low,size))
        candidates.sort(key=lambda item:item[0])
        if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0]<5): continue
        _,low,size=candidates[0]
        for i in indices:
            paths[i]=low+(paths[i]-lo)*size/span
    return paths


def split_curved_sides(paths, elements, selected, clouds, mask=None):
    # The two strokes of the side radical meet at the inward bend of its
    # curved outline. Locate the reversal of its centerline along the y axis.
    for element,indices in elements:
        if element not in ('⻖','⻏') or len(indices)!=3: continue
        a,b=indices[:2]
        target=(paths[a][-1]+paths[b][0])/2
        if np.linalg.norm(paths[a][-1]-paths[b][0])>10: continue
        owner=selected[b][1].owner
        if mask is not None:
            stem = [tip.point for tip in selected[indices[2]][:2]]
            turn = folded_arm(mask, target, stem)
            if turn is not None:
                bend = Tip(turn, np.zeros(2), 'bend', owner)
                first, _, cost = selected[a]
                selected[a] = (first, bend, cost)
                _, last, cost = selected[b]
                selected[b] = (bend, last, cost)
                continue
        cloud=clouds[owner]
        y0,y1=int(cloud[:,1].min()),int(cloud[:,1].max())
        if y1-y0<34: continue
        rows=[cloud[cloud[:,1]==y,0] for y in range(y0,y1+1)]
        if any(not len(row) for row in rows): continue
        xs=np.array([np.median(row) for row in rows])
        span=max(6,min(15,(y1-y0)//6))
        options=[]
        for k in range(span,len(xs)-span):
            if xs[k]>xs[k-span:k+span+1].min()+0.01: continue
            rise=min(xs[k-span]-xs[k],xs[k+span]-xs[k])
            p=np.array([xs[k],float(k+y0)])
            if rise<2 or np.linalg.norm(p-target)>26: continue
            options.append((rise-.06*np.linalg.norm(p-target),p))
        if options:
            bend=Tip(max(options,key=lambda item:item[0])[1],np.zeros(2),'bend',owner)
            first,_,cost=selected[a];selected[a]=(first,bend,cost)
            _,last,cost=selected[b];selected[b]=(bend,last,cost)


def fit_roof_turns(elements, tips, boundary, points, radii, audit):
    """Follow a flat roof across its corner to the exposed cap on the right."""
    for name, members in elements:
        if name != '冖' or len(members) != 2:
            continue
        left, right = members
        first, last = np.asarray(points[2*right:2*right+2])
        depth = points[2*left+1][1] - points[2*left][1]
        if depth < 12 or last[0]-first[0] < 25 or abs(last[1]-first[1]) >= .24*depth:
            continue
        candidates = []
        for tip in tips:
            dx, dy = tip.point - last
            if (tip.kind != 'face' or tip.direction[1] > -.9 or abs(dx) > 6
                    or not .55*depth <= dy <= 1.8*depth + 3):
                continue
            # Only follow a continuous leg to a cap exposed in the whole glyph.
            if boundary.room(np.array([tip.point-tip.direction]))[0] >= 0:
                continue
            if min(boundary.room(np.linspace(last, tip.point+tip.direction, 12))) <= 0:
                continue
            candidates.append((abs(dx) + abs(dy-depth), tip))
        if candidates:
            tip = min(candidates, key=lambda pair: pair[0])[1]
            center, radius = boundary.fit_join(tip.point, tip.direction)
            points[2*right+1] = center.tolist()
            radii[2*right+1] = radius
            audit[right][1] = 'roof-cap'


def calculate(contours, commands, boxes=(), reviewed=None, *, measure_fold=False):
    groups=winding_parts(contours)
    tips,clouds=[],[]
    boundaries = [InkBoundary(group) for group in groups]
    for i,group in enumerate(groups):
        extra,cloud=axial_features(group, i, boundaries[i])
        tips.extend(extra)
        clouds.append(cloud)
    paths=fit_reference(commands,contours)
    paths=fit_enclosures(paths,boxes,clouds)
    selected=match(paths,tips,clouds,groups,boxes)
    split_curved_sides(paths,boxes,selected,clouds, winding_mask(contours, FRAME, 1) if measure_fold else None)
    boundary=InkBoundary(contours)
    used={tip.owner for f,l,_ in selected for tip in (f,l)}
    # A short unclaimed contour may be the horizontal lead-in of a long
    # descending stroke, as in 入 or 八. Trace it back to its exposed end.
    leads=[]
    for owner in set(range(len(groups)))-used:
        faces=[t for t in tips if t.owner==owner and t.kind=='face']
        if len(faces)!=2 or faces[0].direction @ faces[1].direction>-.82:
            continue
        for free,seam in (faces,faces[::-1]):
            if (boundary.room(np.array([free.point-free.direction]))[0]<0 and
                    boundary.room(np.array([seam.point-seam.direction]))[0]>0):
                leads.append((free,seam))
    points,radii,audit=[],[],[]
    for path,(first,last,cost) in zip(paths,selected):
        kinds=[]
        for tip,source in ((first,path),(last,path[::-1])):
            trend=unit(resample(source,np.array([.12]))[0]-source[0])
            if tip.kind in ('projected','tip'):
                endcaps=[]
                for t in tips:
                    if t.kind!='face' or t.owner!=tip.owner or trend@t.direction<.45:
                        continue
                    v=tip.point-t.point
                    axial=v@t.direction
                    if 1<axial<20 and np.linalg.norm(v-axial*t.direction)<6:
                        endcaps.append((np.linalg.norm(v),t))
                if endcaps:
                    tip=min(endcaps,key=lambda pair:pair[0])[1]
            for free,seam in leads:
                span=np.linalg.norm(free.point-seam.point)
                if (np.linalg.norm(tip.point-seam.point)<13 and
                    (source[0]-seam.point)@unit(free.point-seam.point)>.23*span and
                    free.direction@trend>.25):
                    tip=free
                    break
            if tip.kind=='face':
                p,r=boundary.fit_join(tip.point,tip.direction)
            else:
                p,r=boundary.fit(tip.point)
            points.append(p.tolist())
            radii.append(r)
            kinds.append(tip.kind)
        audit.append([*kinds,round(float(cost),1)])
    fit_roof_turns(boxes, tips, boundary, points, radii, audit)
    # Ambiguous components can have reviewed landmarks in this fixed font.
    # Refit each landmark to the actual ink before alignment and radius selection.
    for stroke, anchors in (reviewed or {}).items():
        row = int(stroke) - 1
        if not 0 <= row < len(paths) or len(anchors) != 2:
            raise ValueError(f'Invalid reviewed stroke: {stroke}')
        for side, anchor in enumerate(anchors):
            if anchor is not None:
                center, radius = boundary.fit(np.asarray(anchor, dtype=float))
                points[2*row + side] = center.tolist()
                radii[2*row + side] = radius
                audit[row][side] = 'reviewed'
    aligned = align_contacts(groups, boundary, points, radii, boundaries=boundaries)
    original = {i: points[i] for i in aligned}
    for i, center in aligned.items():
        points[i] = center
    return np.array(points).reshape(-1,4).tolist(),np.array(radii).reshape(-1,2).tolist(),audit,original


# The hints locate the handwritten branch or entrance on the printed stroke.
# A right fall may share its upper outline with the left fall well above the
# actual fork (人). Fitting against the union of all strokes can pick the left one.
FALLING_STARTS = read_json(HERE.parent / 'sources/falling-starts.json')


def cap_center(ink, full, hint, radius):
    # A bevel at a vertical-stroke junction can be too oblique for the general
    # face detector. Match its two actual vertices against the reviewed midpoint.
    midpoints = (ink.a + ink.b) / 2
    ids = np.flatnonzero((ink.length >= 3.5) & (np.linalg.norm(midpoints - hint, axis=1) < .08))
    if len(ids) != 1:
        return None
    j = ids[0]
    face = midpoints[j]
    dx, dy = ink.direction[j]
    inward = np.array([-dy, dx])
    if ink.room((face + inward)[None])[0] < 0:
        inward = -inward
    # Preserve the actual contact with a crossbar or stem whenever the union
    # already contains the whole marker. Move inside only enough to fit it.
    for depth in np.arange(0, 2 * radius + .26, .25):
        point = np.round(face + depth * inward, 2)
        if ink.room(point[None])[0] >= -.02 and disk_fits(full, point, radius):
            return point
    return None


def falling_center(mode, part, ink, full, hint, radius):
    if mode == 'cap':
        return cap_center(ink, full, hint, radius)
    if mode == 'fork':
        skeleton = thin(winding_mask(part, FRAME, 1))
        forks = column_points(skeleton[1:-1, 1:-1] & (connections(adjacent(skeleton)) == 3)) + 1
        nearby = forks[np.linalg.norm(forks - hint, axis=1) < 1.5]
        if len(nearby):
            pixel = min(nearby, key=lambda p: np.linalg.norm(p - hint)) + .5
            offsets = np.arange(-1.5, 1.51, .25)
            grid = pixel + np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
            valid = grid[ink.room(grid) >= radius + .18]
            if len(valid):
                return min(valid, key=lambda p: np.linalg.norm(p - pixel))
        return None
    if mode != 'branch':
        raise ValueError(f'Unknown falling start mode: {mode}')
    for point in (np.round(ink.width_center(hint), 2), hint):
        if ink.room(point[None])[0] >= radius + .16:
            return point
    return None


def fit_falling_start(character, glyph, trace):
    if character not in FALLING_STARTS:
        return
    pen = SamplingPen()
    parse_path(glyph['outline'], pen)
    contours = [np.asarray(path) for path in pen.paths]
    full = InkBoundary(contours, find_faces=False)
    parts = [(p, InkBoundary(p, find_faces=False)) for p in winding_parts(contours)]
    for number, mode, x, y in FALLING_STARTS[character]:
        i = number - 1
        hint = np.array([x, y], dtype=float)
        end = np.array(glyph['strokes'][i][2:])
        radius = glyph['radii'][i][0]
        centers = []
        for part, ink in parts:
            at_hint, at_end = ink.room(np.array([hint, end]))
            if at_hint < -.08 or at_end < -.2:
                continue
            point = falling_center(mode, part, ink, full, hint, radius)
            if point is not None and disk_fits(full, point, radius):
                centers.append(point)
        if len(centers) != 1:
            raise ValueError(f'Recheck right-fall outline: {character} stroke {number}')
        glyph['strokes'][i][:2] = centers[0].tolist()
        trace[i][0] = 'reviewed-falling-start'


def finish_plot(c, glyph, commands, groups, audit, *, use_reviewed_falls=True):
    align_terminals(glyph, commands, audit)
    fit_automatic_falls(glyph, commands, groups, audit)
    if use_reviewed_falls:
        fit_falling_start(c, glyph, audit)
    align_roofs(glyph, commands, groups, audit)
    align_square_contacts(glyph, commands, audit)
    for name, strokes in groups:
        if name == 'upward-hook':
            align_upward_hooks(glyph, strokes, audit)
    align_component_axes(glyph, groups, audit)
    for name, strokes in groups:
        if name in ('匕', '礻', '衤'):
            align_radical(glyph, name, strokes, audit, commands)
        elif name in ('囗', '口'):
            align_enclosure_base(glyph, strokes, audit)
        elif name == '天':
            align_ten_top(glyph, strokes, audit)
        elif name == '木':
            fit_wood_left_tip(glyph, strokes, audit)
        elif name == '見':
            align_see_base(glyph, strokes, audit)


def compute_character(c, outline, commands, boxes=(), reviewed=None, plot_groups=None, *, use_reviewed_falls=True, defer_axes=False, measure_fold=False):
    try:
        strokes,radii,audit,original = calculate(outline.contours, commands, boxes, reviewed, measure_fold=measure_fold)
    except Exception as exc:
        raise RuntimeError(f'Failed to match {c}') from exc
    glyph = {'outline':outline.path, 'strokes':strokes, 'radii':radii}
    if original:
        glyph['originalPoints'] = original
    enlarge_markers(glyph)
    for component, members in boxes:
        if component == '鬯':
            fit_enclosed_dots(glyph, commands, members, winding_parts(outline.contours), audit)
    if plot_groups is None:
        plot_groups = [*boxes, *load_groups([c], {c: commands})[c]]
    finish_plot(c, glyph, commands, plot_groups, audit, use_reviewed_falls=use_reviewed_falls)
    if not defer_axes:
        center_stroke_axes(glyph, commands, audit, reviewed_character=c if use_reviewed_falls else None, groups=plot_groups)
    return c, glyph, audit


def character_records(chars, builder, commands, boxes, jobs, reviewed=None, *, defer_axes=False, metadata=None):
    outlines = [builder.outlines[c] for c in chars]
    references = [commands[c] for c in chars]
    elements = [boxes[c] for c in chars]
    landmarks = [(reviewed or {}).get(c) for c in chars]
    if metadata is None:
        metadata = load_groups(chars, commands)
    geometry = [[*boxes[c], *metadata[c]] for c in chars]
    compute = partial(compute_character, defer_axes=defer_axes)
    if jobs == 1:
        yield from map(compute, chars, outlines, references, elements, landmarks, geometry)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            yield from pool.map(compute, chars, outlines, references, elements, landmarks, geometry)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=HERE/'combined.json')
    parser.add_argument('--jobs',type=int,default=1,help='number of parallel character workers')
    parser.add_argument('--recompute-grade1',action='store_true',help='also refit the previously published first-grade coordinates')
    args=parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be at least one')
    ref=read_json(HERE/'education-source.json')
    data=read_json(HERE/'glyphs.json')
    font=TTFont(args.font)
    import hashlib
    if hashlib.sha256(args.font.read_bytes()).hexdigest()!=data['font']['sha256']:
        raise ValueError('Use the same font file as the kana table')
    chars=''.join(ref['groups'].values())
    assert len(chars)==len(set(chars))==1026 and set(chars)==set(ref['characters'])
    assert sum(map(len,ref['characters'].values()))==9662
    audit={}
    if not args.recompute_grade1:
        prior=read_json(HERE/'grade1-approved.json')
        metadata = load_groups(ref['groups']['grade1'], ref['characters'])
        for c in ref['groups']['grade1']:
            data['glyphs'][c]=prior['glyphs'][c]
            audit[c]=prior['audit'][c]
            finish_plot(c, data['glyphs'][c], ref['characters'][c], metadata[c], audit[c])
            center_stroke_axes(data['glyphs'][c], ref['characters'][c], audit[c], reviewed_character=c, groups=metadata[c])
        chars=''.join(ref['groups'][f'grade{i}'] for i in range(2,7))
    builder=Builder(font,chars,ref['characters'])
    for c,glyph,trace in character_records(chars,builder,ref['characters'],ref['components'],args.jobs):
        data['glyphs'][c] = glyph
        audit[c] = trace
    data['groups'].update(ref['groups'])
    write_position_report({c: data['glyphs'][c] for c in audit},
                          args.output.parent / 'education-position-audit.json', args.jobs)
    args.output.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    (args.output.parent/'education-audit.json').write_text(json.dumps(audit,ensure_ascii=False),encoding='utf8')
    print(f'{len(audit)} kanji, {sum(map(len,audit.values()))} strokes')

if __name__=='__main__':
    main()
