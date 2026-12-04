import json,sqlite3
import pytest
from shapely.geometry import box
from tools.prepare_recovery_pilots import select_centers


def candidates():
    db=sqlite3.connect(':memory:');db.row_factory=sqlite3.Row
    db.execute('CREATE TABLE objects(uid INTEGER PRIMARY KEY,origin TEXT,raw BLOB,meta TEXT)')
    # Every interior object qualifies for every stratum. The old first-match
    # selection would reuse the same geometry; the edge object must be skipped.
    for uid,(x,y) in enumerate([(20,20),(2000,2000),(5000,2000),(8000,2000),(2000,5000),(5000,5000),(8000,8000)],1):
        stats=dict(roof=.95,context=.1,removed_fraction=.2,pixels=100)
        db.execute('INSERT INTO objects VALUES(?,?,?,?)',(uid,'SUPPLEMENT' if uid==6 else 'B0',box(x,y,x+10,y+10).wkb,json.dumps(dict(stats=stats,raw_area_m2=800 if uid!=7 else 3))))
    return db


def test_strata_do_not_reuse_windows_or_select_edges():
    db=candidates();a=select_centers(db,12000,12000,512);b=select_centers(db,12000,12000,512)
    assert a==b and len(a)==5
    assert len({q[3] for q in a})==5
    assert all(x>=288 and y>=288 for _,x,y,_ in a)
    assert all(abs(p[1]-q[1])>=1024 or abs(p[2]-q[2])>=1024 for i,p in enumerate(a) for q in a[i+1:])


def test_insufficient_distinct_strata_fail_instead_of_reusing():
    db=candidates();db.execute('DELETE FROM objects WHERE uid>3')
    with pytest.raises(ValueError,match='separated interior'):select_centers(db,12000,12000,512)
