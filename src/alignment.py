"""Visual alignment at a shared, straight transverse stroke."""

import numpy as np

from containment import InkBoundary


def crossing(boundary, p, axis):
    """Interval of filled ink along a ray, at the other coordinate of p."""
    other=1-axis
    t=p[other]
    ids=np.flatnonzero((boundary.a[:,other]>t)!=(boundary.b[:,other]>t))
    hits=boundary.a[ids,axis]+(t-boundary.a[ids,other])*boundary.v[ids,axis]/boundary.v[ids,other]
    previous=None
    winding=0
    for k in np.argsort(hits):
        x=hits[k]
        if previous is not None and previous<=p[axis]<=x and winding:
            return previous,x
        winding+=int(np.sign(boundary.v[ids[k],other]))
        previous=x
    return None


def host_midpoint(b,p,axis):
    intervals=[]
    for along in (-6.,0.,6.):
        test=p.copy()
        test[1-axis]+=along
        span=crossing(b,test,axis)
        if span is None or not 6<=span[1]-span[0]<=19:
            return None
        intervals.append(span)
    walls=np.asarray(intervals)
    # Both sides of the supporting stroke must run straight through the join.
    if np.ptp(walls,axis=0).max()>.8:
        return None
    lo,hi=walls[1]
    return .5*(lo+hi),hi-lo


def disk_fits(full,p,r,*,margin=.16):
    if full.room(p[None])[0]<0:
        return False
    a,b=full.exposed_edges(p)
    if not len(a):return True
    v=b-a
    t=np.clip(np.sum((p-a)*v,axis=1)/np.sum(v*v,axis=1),0,1)
    return np.min(np.linalg.norm(p-a-t[:,None]*v,axis=1))>=r+margin


def align_contacts(groups, full, points, radii, *, boundaries=None):
    """Return aligned coordinates indexed by endpoint, using only local font geometry."""
    if boundaries is None:
        boundaries = [InkBoundary(group) for group in groups]
    pts = np.asarray(points).reshape(-1, 2)
    rs = np.asarray(radii).ravel()
    observations={}
    for i,p in enumerate(pts):
        options=[]
        for owner,b in enumerate(boundaries):
            for face,normal,_,_ in b.faces:
                axis=int(np.argmax(abs(normal)))
                if abs(normal[axis])<.985 or np.linalg.norm(face-p)>5.1:
                    continue
                if abs(p[1-axis]-face[1-axis])>1.25:
                    continue
                for h,host in enumerate(boundaries):
                    if h==owner:continue
                    midwidth=host_midpoint(host,p,axis)
                    if not midwidth:continue
                    mid,width=midwidth
                    if abs(mid-p[axis])>min(rs[i],.32*width,3.5):continue
                    pair=(h,axis)
                    options.append((pair,mid))
        unique={key:mid for key,mid in options}
        if len(unique)==1:
            observations[i]=next(iter(unique.items()))
    out={}
    for i,((h,axis),mid) in observations.items():
        p=pts[i]
        # At least two endpoints on different pen strokes share the same strip.
        if not any(j//2!=i//2 and (h,axis)==key and abs(mid-peer)<.7 and abs(p[1-axis]-pts[j,1-axis])>=8
                   for j,(key,peer) in observations.items()):continue
        q=p.copy();q[axis]=round(float(mid),2)
        if np.linalg.norm(p-q)<.12 or not disk_fits(full,q,rs[i]):continue
        out[i]=q.tolist()
    # Preserve deliberately coincident starts and ends.
    for i in tuple(out):
        peers=np.flatnonzero(np.linalg.norm(pts-pts[i],axis=1)<.1)
        if any(np.linalg.norm(np.array(out.get(j,pts[j]))-out[i])>.1 for j in peers):out.pop(i)
    return out


def preserves_contacts(before, after, radii):
    """Keep coincident endpoints together and avoid new overlaps between dots."""
    points = np.asarray(before).reshape(-1, 2)
    final = np.asarray(after).reshape(-1, 2)
    radii = np.asarray(radii).ravel()
    for i in np.flatnonzero(np.any(points != final, axis=1)):
        old_gap = np.linalg.norm(points - points[i], axis=1)
        new_gap = np.linalg.norm(final - final[i], axis=1)
        limit = radii + radii[i]
        if np.any(((old_gap >= limit) & (new_gap < limit)) | ((old_gap == 0) & (new_gap != 0))):
            return False
    return True
