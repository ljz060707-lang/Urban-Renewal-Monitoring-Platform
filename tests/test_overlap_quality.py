import numpy as np
import pytest
from xian_r5.alignment.overlap_quality import diagnose_overlap,OverlapThresholds


def points():return np.array([(x,y) for x in range(4) for y in range(4)],dtype=float)


def test_translation_sign_and_source_preservation():
    a=points();original=a.copy();q=diagnose_overlap(a,a+[3,-2])
    assert q['geometry_pattern']=='COHERENT_OFFSET_CANDIDATE'
    assert q['all_ties']['median_offset_px']==[3,-2]
    assert np.array_equal(a,original) and not q['geometry_applied']
    assert q['geometry_evidence']=='UNVERIFIED_TEXTURE_PROXY'
    assert not q['temporal_event_qualified']


def test_roof_offsets_do_not_define_ground_correction():
    a=points();d=np.zeros_like(a);d[8:]=[5,0]
    q=diagnose_overlap(a,a+d,roles=['stable_ground']*8+['roof']*8)
    assert q['parallax_risk']
    assert q['stable_ground_ties']['median_offset_px']==[0,0]
    assert q['independent_accuracy'].startswith('NOT_MEASURED')


def test_local_deformation_and_duplicate_dates():
    a=points();z=a.copy();z[:,0]+=a[:,0]*3
    q=diagnose_overlap(a,z,reference_date='2020-01-01',moving_date='2020-01-01')
    assert q['geometry_pattern']=='LOCAL_DEFORMATION_OR_BAD_MATCH_CANDIDATE'
    assert q['date_state']=='DUPLICATE_EPOCH' and not q['temporal_event_qualified']


def test_small_shift_does_not_certify_radiometry_or_accuracy():
    a=points();q=diagnose_overlap(a,a)
    assert q['geometry_pattern']=='SMALL_OBSERVED_DISPLACEMENT'
    assert q['radiometry']=='NOT_ASSESSED' and q['review_required']


def test_missing_or_nonfinite_points_rejected():
    assert diagnose_overlap([],[])['geometry_pattern']=='INSUFFICIENT_TIES'
    with pytest.raises(ValueError):diagnose_overlap([[float('nan'),0]],[[0,0]])
    with pytest.raises(ValueError):diagnose_overlap(points(),points(),roles=[])
