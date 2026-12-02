"""Geometry accounting for facade removal without creating new identities."""
import numpy as np
from rasterio.features import shapes
from shapely.geometry import shape
from shapely.validation import make_valid
from shapely.ops import unary_union


def polygonize_parent_labels(parent_labels, keep_mask):
    """Return every retained fragment under its original component ID.

    Pixel-edge coordinates are local to the supplied canvas. The caller owns
    global identity and affine mapping; no area filter is applied here.
    """
    parents=np.asarray(parent_labels)
    keep=np.asarray(keep_mask,dtype=bool)
    if parents.shape!=keep.shape or parents.ndim!=2:
        raise ValueError('Parent IDs and keep mask must share a two-dimensional canvas')
    if not np.issubdtype(parents.dtype,np.integer) or parents.min(initial=0)<0:
        raise ValueError('Parent IDs must be nonnegative integers')
    if parents.max(initial=0)>np.iinfo(np.int32).max:
        raise ValueError('Use local parent IDs within raster polygonizer int32 range')
    labels=np.where(keep,parents,0).astype('int32')
    pieces={}
    for gj,label in shapes(labels,mask=labels>0,connectivity=8):
        pieces.setdefault(int(label),[]).append(make_valid(shape(gj)))
    geometries={label:unary_union(parts) for label,parts in pieces.items()}
    if abs(sum(g.area for g in geometries.values())-int(np.count_nonzero(labels)))>1e-5:
        raise ValueError('Parent grouping lost or duplicated retained pixels')
    excluded=set(int(x) for x in np.unique(parents) if x)-set(geometries)
    return labels,geometries,excluded
