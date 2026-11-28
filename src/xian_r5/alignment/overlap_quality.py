"""Separate overlap geometry, radiometry and display quality evidence.

Vectors are moving-feature minus reference-feature coordinates; alignment
would use the negative. This module diagnoses candidates and never warps data.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class OverlapThresholds:
    minimum_points: int = 8
    coherent_residual_px: float = 1.0
    offset_review_px: float = 0.75
    parallax_review_px: float = 1.5


def diagnose_overlap(reference_points, moving_points, *, roles=None,
                     coordinate_space='analysis_pixels', thresholds=None,
                     reference_date=None, moving_date=None):
    """Report observed tie displacements, without asserting ground control.

    roles may contain independently verified 'stable_ground' or 'roof'.
    Unlabelled SIFT points are proxies, never ground control. Configurable
    thresholds are local review heuristics, not a statutory acceptance limit.
    """
    t=thresholds or OverlapThresholds()
    a=np.asarray(reference_points,dtype=float).reshape(-1,2)
    z=np.asarray(moving_points,dtype=float).reshape(-1,2)
    if a.shape!=z.shape:raise ValueError('Tie point arrays must match')
    if not np.isfinite(a).all() or not np.isfinite(z).all():raise ValueError('Nonfinite tie point')
    if roles is None:roles=['unverified']*len(a)
    if len(roles)!=len(a):raise ValueError('One role required for each tie')
    if t.minimum_points<1 or min(t.coherent_residual_px,t.offset_review_px,t.parallax_review_px)<=0:
        raise ValueError('Positive thresholds required')
    v=z-a
    def summary(values):
        if not len(values):return None
        center=np.median(values,axis=0);r=np.linalg.norm(values-center,axis=1)
        return dict(count=len(values),median_offset_px=center.tolist(),
                    median_residual_px=float(np.median(r)),p90_residual_px=float(np.percentile(r,90)),
                    raw_offset_p90_px=float(np.percentile(np.linalg.norm(values,axis=1),90)))
    overall=summary(v)
    ground=summary(v[np.array([r=='stable_ground' for r in roles],dtype=bool)])
    roof=summary(v[np.array([r=='roof' for r in roles],dtype=bool)])
    enough=len(v)>=t.minimum_points
    if not enough:pattern='INSUFFICIENT_TIES'
    elif overall['p90_residual_px']>t.coherent_residual_px:pattern='LOCAL_DEFORMATION_OR_BAD_MATCH_CANDIDATE'
    elif np.linalg.norm(overall['median_offset_px'])>t.offset_review_px:pattern='COHERENT_OFFSET_CANDIDATE'
    else:pattern='SMALL_OBSERVED_DISPLACEMENT'
    parallax=None
    if ground and roof and min(ground['count'],roof['count'])>=t.minimum_points:
        parallax=float(np.linalg.norm(np.array(roof['median_offset_px'])-ground['median_offset_px']))
    date_state='ACTUAL_DATES_UNCONFIRMED'
    if reference_date and moving_date:
        from datetime import date
        r,m=date.fromisoformat(reference_date),date.fromisoformat(moving_date)
        date_state='DUPLICATE_EPOCH' if r==m else 'ORDERED_ACTUAL_DATES' if r<m else 'REVERSED_ACTUAL_DATES'
    return dict(status='REVIEW_CANDIDATE_NOT_APPLIED',geometry_pattern=pattern,
        coordinate_space=coordinate_space,thresholds=asdict(t),threshold_policy='PROJECT_REVIEW_HEURISTICS_NOT_UNIVERSAL_STANDARD',
        displacement_convention='MOVING_MINUS_REFERENCE;CORRECTION_WOULD_BE_NEGATIVE',
        all_ties=overall,stable_ground_ties=ground,roof_ties=roof,
        roof_minus_ground_offset_px=parallax,parallax_risk=parallax is not None and parallax>t.parallax_review_px,
        geometry_evidence='LABELLED_GROUND_CANDIDATE' if ground and ground['count']>=t.minimum_points else 'UNVERIFIED_TEXTURE_PROXY',
        independent_accuracy='NOT_MEASURED_NO_INDEPENDENT_CONTROL',radiometry='NOT_ASSESSED',
        seamline_and_feathering='DISPLAY_ONLY_NOT_GEOMETRIC_ACCEPTANCE',
        source_geometry_preserved=True,geometry_applied=False,date_state=date_state,
        temporal_event_qualified=False,
        review_required=not enough or pattern!='SMALL_OBSERVED_DISPLACEMENT' or not ground or ground['count']<t.minimum_points,
        vectors=[dict(reference=p.tolist(),moving=q.tolist(),offset=d.tolist(),role=r) for p,q,d,r in zip(a,z,v,roles)])
