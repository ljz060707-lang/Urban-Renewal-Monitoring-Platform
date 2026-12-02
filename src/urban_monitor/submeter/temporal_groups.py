"""Group overlap-related segmentation pieces before assigning interval states.

A group is an observed roof group, not a certified physical building ID. This
resolves split/merge fragmentation; image-based demolition review remains a
separate step. All source observations are conserved exactly once.
"""
from __future__ import annotations
from collections import defaultdict
from shapely.strtree import STRtree
from shapely.ops import unary_union


def interval_groups(before, after, overlap_fraction=.2, association_links=()):
    """Rows require id and metric geometry; return explicit three-state groups."""
    if not 0 < overlap_fraction <= 1:
        raise ValueError('Overlap fraction must be in (0, 1]')
    rows=list(before)+list(after);n0=len(before)
    keys=[('before' if i<n0 else 'after',r['id']) for i,r in enumerate(rows)]
    if len(set(keys))!=len(keys):raise ValueError('Duplicate observation ID within epoch')
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    if after:
        target=[r['geometry'] for r in after];tree=STRtree(target)
        for i,a in enumerate(before):
            ga=a['geometry']
            for j in tree.query(ga):
                gb=target[int(j)];minimum=min(ga.area,gb.area)
                if minimum>0 and ga.intersection(gb).area/minimum>overlap_fraction:
                    union(i,n0+int(j))
    before_lookup={r['id']:i for i,r in enumerate(before)}
    after_lookup={r['id']:n0+i for i,r in enumerate(after)}
    for a,b in association_links:
        if a not in before_lookup or b not in after_lookup:raise ValueError('Association link refers to missing observation')
        union(before_lookup[a],after_lookup[b])
    groups=defaultdict(list)
    for i in range(len(rows)):groups[find(i)].append(i)
    result=[]
    for indices in groups.values():
        aa=[rows[i] for i in indices if i<n0];bb=[rows[i] for i in indices if i>=n0]
        state='stable' if aa and bb else ('addition' if bb else 'demolition')
        ga=unary_union([r['geometry'] for r in aa]);gb=unary_union([r['geometry'] for r in bb])
        result.append(dict(state=state,before_ids=[r['id'] for r in aa],after_ids=[r['id'] for r in bb],
                           before_geometry=ga,after_geometry=gb,geometry=gb if bb else ga,
                           before_area_m2=ga.area,after_area_m2=gb.area,
                           segmentation_relation=f'{len(aa)}_TO_{len(bb)}',
                           identity_level='OBSERVED_ROOF_GROUP',event_truth_validated=False))
    assert sum(len(r['before_ids'])+len(r['after_ids']) for r in result)==len(rows)
    return result
