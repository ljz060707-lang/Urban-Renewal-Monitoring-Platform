import sys
from pathlib import Path
import numpy as np
import pytest

def entrypoint():
    root=Path(__file__).resolve().parents[1]/'research/temporal_tracking/overnight_20261125'
    sys.path.insert(0,str(root))
    try:
        import predict_pair
        return predict_pair
    finally:sys.path.pop(0)

def test_actual_date_and_grid_conflicts_are_rejected():
    m=entrypoint()
    assert m.temporal_status(None,None)=='UNDATED_RESEARCH_PAIR'
    assert m.temporal_status('2018-01-01','2020-03-10')=='DATED_RESEARCH_PAIR'
    with pytest.raises(ValueError,match='DUPLICATE_EPOCH'):m.temporal_status('2018-01-01','2018-01-01')
    with pytest.raises(ValueError,match='later'):m.temporal_status('2020-01-01','2018-01-01')
    image=np.zeros((4,4,3),'uint8')
    with pytest.raises(ValueError,match='pixel grid'):m.validate_pair(image,image,{'crs':'A'},{'crs':'B'})
    with pytest.raises(ValueError,match='Mixed'):m.validate_pair(image,image,None,{'crs':'A'})
