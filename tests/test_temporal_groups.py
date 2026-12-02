from shapely.geometry import box
from urban_monitor.submeter.temporal_groups import interval_groups


def row(name,bounds):return dict(id=name,geometry=box(*bounds))


def test_segmentation_split_does_not_create_addition_or_demolition():
    a=[row('a',(0,0,10,10))]
    b=[row('b',(0,0,4,10)),row('c',(4,0,10,10))]
    r=interval_groups(a,b)
    assert len(r)==1 and r[0]['state']=='stable'
    assert r[0]['segmentation_relation']=='1_TO_2'
    assert r[0]['before_area_m2']==r[0]['after_area_m2']==100


def test_tiny_demolition_survives_with_independent_addition():
    a=[row('tiny',(0,0,.1,.1)),row('stable',(10,0,20,10))]
    b=[row('stable2',(10,0,20,10)),row('new',(30,0,40,10))]
    r=interval_groups(a,b)
    assert sorted(x['state'] for x in r)==['addition','demolition','stable']
    d=next(x for x in r if x['state']=='demolition')
    assert abs(d['before_area_m2']-.01)<1e-10


def test_boundary_contact_does_not_make_unrelated_objects_stable():
    r=interval_groups([row('a',(0,0,1,1))],[row('b',(1,0,2,1))])
    assert {x['state'] for x in r}=={'addition','demolition'}


def test_empty_epoch_keeps_all_objects_and_area():
    r=interval_groups([],[row('a',(0,0,1,1)),row('b',(2,0,3,1))])
    assert len(r)==2 and all(x['state']=='addition' for x in r)
    assert sum(x['after_area_m2'] for x in r)==2
def test_explicit_rule_link_can_join_shifted_observations_but_unknown_id_fails():
    import pytest
    from shapely.geometry import box
    from urban_monitor.submeter.temporal_groups import interval_groups
    a=[dict(id='a',geometry=box(0,0,2,2))];b=[dict(id='b',geometry=box(4,0,6,2))]
    rows=interval_groups(a,b,association_links=[('a','b')])
    assert len(rows)==1 and rows[0]['state']=='stable'
    with pytest.raises(ValueError,match='missing observation'):interval_groups(a,b,association_links=[('bad','b')])
