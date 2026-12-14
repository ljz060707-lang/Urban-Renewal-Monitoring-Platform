import json, sqlite3
from types import SimpleNamespace

from urban_monitor.submeter import auto_review as ar


def _job():
    db = sqlite3.connect(':memory:'); db.row_factory = sqlite3.Row
    db.executescript('''CREATE TABLE objects(uid INTEGER PRIMARY KEY,epoch TEXT,oid TEXT,origin TEXT,raw BLOB,clean BLOB,geom BLOB,meta TEXT,reviewed INTEGER DEFAULT 0,aligned INTEGER DEFAULT 0,retained INTEGER DEFAULT 1);
    CREATE TABLE events(eid INTEGER PRIMARY KEY,pair TEXT,state TEXT,before_ids TEXT,after_ids TEXT,geom BLOB,meta TEXT,reviewed INTEGER DEFAULT 0);''')
    def obj(uid, origin, roof, ctx, area, reviewed=0, repair=None):
        m = dict(stats=dict(roof=roof, context=ctx), raw_area_m2=area)
        if repair is not None: m['geometry_repair_required'] = repair
        db.execute('INSERT INTO objects(uid,epoch,oid,origin,meta,reviewed) VALUES(?,?,?,?,?,?)', (uid, '2019', 'o%d' % uid, origin, json.dumps(m), reviewed))
    obj(1, 'B0', .95, .9, 100)            # A
    obj(2, 'B0', .8, .6, 100)             # B
    obj(3, 'B0', .6, .1, 100)             # C
    obj(4, 'SUPPLEMENT', .4, .9, 30)      # S
    obj(5, 'B0', .95, .9, 10)             # area<20 -> falls to B
    obj(6, 'B0', .9, .9, 50, reviewed=1, repair=True)   # already reviewed, repair flagged
    return SimpleNamespace(db=db, progress=lambda *a, **k: None)


def tier(j, uid):
    return json.loads(j.db.execute('SELECT meta FROM objects WHERE uid=?', (uid,)).fetchone()[0])['auto_review']['tier']


def test_object_tiers_and_nothing_left_unreviewed():
    j = _job(); ar.object_review(j)
    assert [tier(j, u) for u in (1, 2, 3, 4, 5)] == ['A', 'B', 'C', 'S', 'B']
    assert j.db.execute('SELECT count(*) FROM objects WHERE reviewed=0').fetchone()[0] == 0
    assert j.db.execute("SELECT count(*) FROM sqlite_master WHERE name='recovery'").fetchone()[0] == 1
    m = json.loads(j.db.execute('SELECT meta FROM objects WHERE uid=1').fetchone()[0])
    assert m['auto_review']['mode'] == 'DETERMINISTIC_NO_VLM' and m['stats']['roof'] == .95   # evidence preserved


def test_geometry_repairs_are_waived_without_dropping_objects():
    j = _job(); ar.geometry_review(j)
    m = json.loads(j.db.execute('SELECT meta FROM objects WHERE uid=6').fetchone()[0])
    assert m['geometry_repair_required'] is False and 'KEEP_E3_CLEAN' in m['geometry_repair_waived']
    assert j.db.execute("SELECT count(*) FROM objects WHERE retained=1 AND json_extract(meta,'$.geometry_repair_required')=1").fetchone()[0] == 0
    assert j.db.execute('SELECT count(*) FROM objects').fetchone()[0] == 6


def test_event_tier_is_weakest_link_and_small_changes_downgraded():
    j = _job(); ar.object_review(j)
    def ev(state, b, a, area):
        j.db.execute('INSERT INTO events(pair,state,before_ids,after_ids,meta) VALUES(?,?,?,?,?)',
                     ('2018_2019', state, json.dumps(b), json.dumps(a), json.dumps(dict(before_area_m2=area, after_area_m2=area))))
    ev('stable', [1], [1], 100)       # A
    ev('stable', [1], [3], 100)       # weakest = C
    ev('addition', [], [2], 100)      # B
    ev('addition', [], [2], 5)        # small -> C
    ev('demolition', [4], [], 100)    # S
    ar.event_review(j)
    got = [json.loads(r[0])['auto_review']['tier'] for r in j.db.execute('SELECT meta FROM events ORDER BY eid')]
    assert got == ['A', 'C', 'B', 'C', 'S']
    assert j.db.execute('SELECT count(*) FROM events WHERE reviewed=0').fetchone()[0] == 0
    s = ar.tier_summary(j.db)
    assert s['objects']['S'] == 1 and sum(s['events'][t].get('addition', 0) for t in s['events']) == 2
