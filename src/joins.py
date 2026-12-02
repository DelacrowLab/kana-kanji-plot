"""Identify stroke ends hidden inside another filled contour of the same glyph."""

import numpy as np

from containment import InkBoundary
from geometry import polygon_area, resample, unit


def stroke_faces(contours, references, points):
    if len(contours) < 2:
        return {}, {}
    areas = np.array([polygon_area(c) for c in contours])
    outside_sign = np.sign(areas[np.argmax(abs(areas))])
    candidates, visible = [], []
    for index in np.flatnonzero(areas*outside_sign > 0):
        owner = InkBoundary([contours[index]])
        remaining = InkBoundary([p for i,p in enumerate(contours) if i != index])
        for mid, normal, _, width in owner.faces:
            # Immediately past the face there must be ink from a different
            # contour. Hole rims and ordinary exposed terminals do not qualify.
            if remaining.room(np.array([mid-.6*normal]))[0] > 0:
                candidates.append((mid, normal, owner))
            else:
                visible.append((mid, normal, owner, width))
    possible = []
    for i,anchor in enumerate(points):
        path = references[i//2]
        if np.linalg.norm(path[0]-path[-1]) < 1.5:
            continue
        head = path[::-1] if i%2 else path
        samples = resample(head, np.array([.04,.10,.18,.27]))
        dirs = [unit(p-head[0]) for p in samples[:3]]
        for k,(mid,normal,owner) in enumerate(candidates):
            distance = np.linalg.norm(mid-anchor)
            if distance > 25:
                continue
            agreement = max(normal @ d for d in dirs)
            if agreement < .55:
                continue
            early = samples-head[0]+mid
            misses = np.maximum(0.,-owner.room(early))
            if np.median(misses[:3]) > 6:
                continue
            discrepancy = np.linalg.norm(mid-head[0])
            score = distance + 7*(1-agreement) + .2*discrepancy + np.mean(misses)
            possible.append((score, i, k))
    found, used = {}, set()
    for _,i,k in sorted(possible):
        if i not in found and k not in used:
            found[i] = candidates[k][:2]
            used.add(k)
    # In コ and similar shapes one stroke stops on the other before its
    # protruding tip. A single merged skeleton can assign that tip to the
    # wrong stroke and leave the actual owner's end on the shared junction.
    tips = {}
    for i,anchor in enumerate(points):
        if i in found:
            continue
        path = references[i//2]
        head = path[::-1] if i%2 else path
        if np.linalg.norm(path[0]-path[-1]) < 1.5:
            continue
        direction = unit(resample(head,np.array([.12]))[0]-head[0])
        nearby = []
        for mid,normal,owner,width in visible:
            axial = (anchor-mid) @ normal
            lateral = np.linalg.norm(anchor-mid-axial*normal)
            if not (7 <= axial <= 25 and lateral <= width/2+.2 and normal @ direction > .78):
                continue
            for j,(contact,other_normal) in found.items():
                if j//2 == i//2 or abs(other_normal @ normal) > .7:
                    continue
                if np.linalg.norm(contact-anchor)>10 or owner.room(contact[None])[0] < -.1:
                    continue
                if np.min(owner.room(np.linspace(mid+normal,contact,8))) < -.1:
                    continue
                nearby.append((lateral+.2*axial,mid+4.45*normal))
        if nearby:
            tips[i] = min(nearby, key=lambda item:item[0])[1]
    return found, tips
