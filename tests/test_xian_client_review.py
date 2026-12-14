import json
import sqlite3
from pathlib import Path

import pytest
from PIL import Image

from test_full_delivery import fixture_job
from urban_monitor.submeter.full_delivery import Job, audit, events, export, objects, save, supplement


def test_reviewed_prior_addition_preserves_existing_early_events(monkeypatch):
    from shapely.geometry import box

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    from xian_client_change_patch import reviewed_prior_addition

    with sqlite3.connect(':memory:') as db:
        db.executescript('''
            CREATE TABLE events (eid INTEGER PRIMARY KEY, pair TEXT, geom BLOB);
            CREATE VIRTUAL TABLE event_index USING rtree(eid,x0,x1,y0,y1);
            INSERT INTO event_index VALUES (1,10,15,10,20);
        ''')
        existing = box(10, 10, 15, 20)
        db.execute('INSERT INTO events VALUES (1, ?, ?)', ('2018_2019', existing.wkb))
        years = ('2018', '2019', '2020')
        views = {year: dict(file=year, epoch=year, window=[0, 0, 100, 100], display=[100, 100]) for year in years}
        case = dict(eid=100, case=1, pair='2019_2020', state='addition', before_uids=[], after_uids=[101])
        review = dict(epoch_views={year: year for year in years}, note='Three matching acquisitions',
                      first_visible_roof=[[[10, 10], [20, 10], [20, 20], [10, 20]]])
        late = dict(stable=box(10, 10, 20, 20))
        record = reviewed_prior_addition(db, case, views, review, late)
        assert record['eid'] == -100 and record['source_eid'] == 100 and record['state'] == 'background'
        assert record['replacement']['addition'].equals(box(15, 10, 20, 20))
        with pytest.raises(ValueError, match='not supported'):
            reviewed_prior_addition(db, case, views, review, dict(stable=box(30, 30, 40, 40)))
        with pytest.raises(ValueError, match='native observations'):
            reviewed_prior_addition(db, case, {**views, '2018': dict(views['2018'], epoch='2019')}, review, late)


def test_blind_batch_rejection_expiry_and_separate_derivative(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    import xian_client_review as review
    import xian_client_review_export as derivative

    original = fixture_job(tmp_path)
    supplement(original)
    objects(original)
    original.db.execute('UPDATE objects SET reviewed=1,aligned=1')
    original.db.commit()
    events(original)
    original.db.execute('UPDATE events SET reviewed=1')
    original.db.commit()
    save(original.out / 'REPAIRED_MANIFEST.json', original.cfg)
    export(original)
    audit(original)
    original.close()
    db_digest = review.digest(original.out / 'governance.sqlite')

    out = tmp_path / 'client'
    for name, value in [('ROOT',tmp_path),('SOURCE',original.out),('OUT',out)]:
        monkeypatch.setattr(review,name,value)
    package = tmp_path / 'whu_presence_probe_v2'
    package.mkdir()
    candidates = []
    for i in range(24):
        path = package / f'negative_{i}.jpg'
        Image.new('RGB',(768,410),'green').save(path)
        mask = package / f'negative_{i}.png'
        Image.new('L',(64,64)).save(mask)
        candidates.append(dict(image=path.name,image_sha256=review.digest(path),gt_patch=mask.name,
                               gt_patch_sha256=review.digest(mask),gt_fraction=0,gt_building_present=False))
    save(package/'SELECTION.json',dict(label_codec='WHU_VISIBLE_WHITE_BINARY_PIL_V1',samples=candidates))

    def payload(db, batch, control_answer):
        answers = {}
        for row in db.execute('SELECT number,control,key FROM claim_items WHERE claim_id=?',(batch['claim_id'],)):
            verdict = 'building'
            if row['control']:
                verdict = control_answer
            elif row['key'].endswith('_20'):
                verdict = 'not_building'
            answers[str(row['number'])]=dict(verdict=verdict,forced=False)
        return dict(claim_id=batch['claim_id'],image_sha256=batch['image_sha256'],answers=answers)

    with review.ledger() as db:
        previous = review.claim(db)
        assert 20 <= previous['tiles'] <= 30 and Path(previous['sheet']).is_file()
        assert review.claim(db)['status']=='leased'
        db.execute('UPDATE claims SET lease_expires=0')
        db.commit()
        rejected = review.claim(db)
        with pytest.raises(ValueError,match='reassigned or reviewed'):
            review.submit(db,payload(db,previous,'not_building'))
        db.rollback()
        assert review.submit(db,payload(db,rejected,'partial_roof'))['status']=='rejected'
        assert db.execute('SELECT count(*) FROM verdicts').fetchone()[0]==0
        batch = review.claim(db)
        accepted = payload(db,batch,'not_building')
        db.execute('UPDATE claims SET lease_expires=0 WHERE claim_id=?',(batch['claim_id'],))
        db.commit()
        recovered = review.submit(db,accepted)
        assert recovered['status']=='accepted' and recovered['expired_lease_recovered']
        assert review.submit(db,accepted)['status']=='accepted'
        with pytest.raises(ValueError,match='reassigned or reviewed'):
            review.submit(db,payload(db,previous,'not_building'))
        db.rollback()
        with pytest.raises(ValueError,match='matching terminal claim'):
            review.archive_sheet(db,batch['claim_id'],'wrong-hash')
        db.rollback()
        assert Path(batch['sheet']).is_file()
        assert review.archive_sheet(db,batch['claim_id'],batch['image_sha256'])['status']=='archived'
        assert not Path(batch['sheet']).exists()
        assert review.archive_sheet(db,batch['claim_id'],batch['image_sha256'])['status']=='archived'
        screen = out / 'day_screen'
        screen.mkdir()
        with sqlite3.connect(screen / 'rank.sqlite') as rank:
            rank.executescript('''
                CREATE TABLE binding(digest TEXT PRIMARY KEY);
                CREATE TABLE risk(key TEXT PRIMARY KEY, score REAL);
                CREATE TABLE event_rank(eid INTEGER PRIMARY KEY, score REAL);
            ''')
            rank.execute('INSERT INTO binding VALUES (?)', (review.digest(original.out / 'DELIVERY.json'),))
            rank.executemany('INSERT INTO risk VALUES (?,?)', db.execute('SELECT key,priority FROM work'))
            rank.executemany('INSERT OR IGNORE INTO event_rank VALUES (?,1)', db.execute('SELECT eid FROM event_work'))
        save(screen / 'SCREEN.json', dict(status='complete',screened=db.execute('SELECT count(*) FROM work').fetchone()[0]))
        while (batch:=review.claim(db))['status']=='claimed':
            assert batch['raster_priority']
            review.submit(db,payload(db,batch,'not_building'))
        assert batch['status']=='queue_complete' and batch['events_reviewed']==2
        cfg = dict(original.cfg,output='client')
        manifest = out/'CLIENT_MANIFEST.json'
        save(manifest,cfg)
        target = Job(manifest)
        with review.readonly(original.out/'governance.sqlite') as source:
            result = derivative.derive(target,db,source,set())
        export(target)
        audit(target)
        target.close()
        assert result['events'].get('demolition',0)==0
        assert result['events'].get('addition',0)==0
    assert review.digest(original.out/'governance.sqlite')==db_digest
    assert json.loads((out/'DELIVERY.json').read_text())['final_delivery_ready']
