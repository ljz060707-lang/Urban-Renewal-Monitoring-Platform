import importlib.util
from pathlib import Path
import pytest

s=importlib.util.spec_from_file_location('support_train',Path(__file__).resolve().parents[1]/'research/temporal_tracking/direction_adapter_20261127/support_train.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)


def rows():
    return [dict(dataset='sn7',id='invalid',target_counts={'new':10,'dem':4}),
            dict(dataset='sn7',id='new',target_counts={'new':10,'stable':10}),
            dict(dataset='sn7',id='dem',target_counts={'dem':10}),
            dict(dataset='second',id='new',target_counts={'new':10}),
            dict(dataset='second',id='dem',target_counts={'dem':10}),
            dict(dataset='bandon',id='context',target_counts={}),
            dict(dataset='s2looking',id='cd_only',target_counts={})]


def counts():
    return {('sn7','invalid'):{'new_valid':0,'dem_valid':0},('sn7','new'):{'new_valid':2,'dem_valid':0},
            ('sn7','dem'):{'new_valid':0,'dem_valid':2},('second','new'):{'new_valid':10,'dem_valid':0},
            ('second','dem'):{'new_valid':0,'dem_valid':10}}


def test_invalid_raw_event_rows_do_not_enter_positive_pools():
    pools=m.valid_pools(rows(),counts())
    assert pools[('sn7','new')]==[1] and pools[('sn7','dem')]==[2]


def test_each_batch_contains_valid_event_and_no_cd_only_source():
    r=rows();p=m.valid_pools(r,counts());plan=m.plan_for(p,128,2001)
    assert plan==m.plan_for(p,128,2001)
    for event,context in zip(plan[::2],plan[1::2]):
        i,target,_=event
        assert target in ('new','dem') and counts()[(r[i]['dataset'],r[i]['id'])][target+'_valid']>0
        assert r[context[0]]['dataset']!='s2looking'


def test_sampler_refuses_to_silently_drop_positive_constraint():
    with pytest.raises(ValueError):m.plan_for({},2,1)
    with pytest.raises(ValueError):m.plan_for({},3,1)
