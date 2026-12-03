"""Three-epoch objects -> legacy corruption -> atomic migration -> resume."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest
import rasterio
from urban_monitor.submeter import full_delivery as fd
from test_full_delivery import fixture_job

spec=importlib.util.spec_from_file_location('migrate_supplement',Path(__file__).parents[1]/'tools/migrate_supplement_pixel_coords.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def populated(tmp_path):
    j=fixture_job(tmp_path)
    for e in j.epochs:
        folder=j.out/e['label'];folder.mkdir(parents=True,exist_ok=True)
        with rasterio.open(e['source']) as src:profile=src.profile
        profile.update(count=1,dtype='uint8')
        arr=np.zeros((32,32),'uint8');arr[12:15,12:15]=1;arr[28,28]=1
        with rasterio.open(folder/'supplement.tif','w',**profile) as dst:dst.write(arr,1)
    fd.objects(j)
    assert j.db.execute("SELECT count(*) FROM objects WHERE origin='SUPPLEMENT'").fetchone()[0]==6
    expected={r['uid']:bytes(r['raw']) for r in j.db.execute("SELECT * FROM objects WHERE origin='SUPPLEMENT'")}
    for r in list(j.db.execute("SELECT * FROM objects WHERE origin='SUPPLEMENT'")):
        legacy=fd.pixel_transform(fd.decode(r['raw']),j.aff);meta=json.loads(r['meta']);meta['stats']['pixels']=0
        j.db.execute('UPDATE objects SET raw=?,clean=?,geom=?,meta=? WHERE uid=?',(fd.encode(legacy),fd.encode(legacy),fd.encode(legacy),json.dumps(meta),r['uid']))
    j.db.commit();before=m.b0_fingerprint(j.db);path=j.path;j.close()
    return path,before,expected


def test_dry_run_unchanged_apply_ids_b0_and_resume(tmp_path):
    path,before,expected=populated(tmp_path);dbpath=tmp_path/'out/governance.sqlite'
    digest=fd.sha(dbpath)
    dry=m.migrate(path,profile_shapes=True)
    assert sum(c for _,c in dry['pending'])==6
    assert fd.sha(dbpath)==digest
    result=m.migrate(path,apply=True,backup=tmp_path/'backup.sqlite')
    assert result['changed']==6 and result['b0_sha256']==before
    j=fd.Job(path)
    assert m.b0_fingerprint(j.db)==before
    assert {r['uid']:bytes(r['raw']) for r in j.db.execute("SELECT * FROM objects WHERE origin='SUPPLEMENT'") }==expected
    assert j.db.execute("SELECT count(*) FROM objects WHERE origin='SUPPLEMENT' AND json_extract(meta,'$.stats.pixels')>0").fetchone()[0]==6
    fd.objects(j)
    assert j.db.execute('SELECT count(*) FROM objects').fetchone()[0]==11
    j.close()
    assert m.migrate(path,apply=True,backup=tmp_path/'backup.sqlite')['status']=='ALREADY_MIGRATED'


def test_failure_rolls_back_all_rows_and_verified_backup_resumes(tmp_path,monkeypatch):
    path,before,expected=populated(tmp_path)
    original=fd.build_object;calls=[]
    def broken(*args,**kwargs):
        calls.append(1)
        if len(calls)==3:raise RuntimeError('injected interruption')
        return original(*args,**kwargs)
    monkeypatch.setattr(fd,'build_object',broken)
    with pytest.raises(RuntimeError,match='interruption'):m.migrate(path,apply=True,backup=tmp_path/'backup.sqlite')
    with m.readonly(tmp_path/'out') as db:
        assert db.execute("SELECT count(*) FROM objects WHERE origin='SUPPLEMENT' AND json_extract(meta,'$.stats.pixels')=0").fetchone()[0]==6
        assert m.b0_fingerprint(db)==before
    monkeypatch.setattr(fd,'build_object',original)
    assert m.migrate(path,apply=True,backup=tmp_path/'backup.sqlite')['changed']==6


def test_wrong_polygon_id_mapping_is_rejected(tmp_path):
    path,_,_=populated(tmp_path);j=fd.Job(path)
    other=j.db.execute("SELECT raw FROM objects WHERE oid='18_S1'").fetchone()[0]
    j.db.execute("UPDATE objects SET raw=? WHERE oid='18_S0'",(other,))
    j.db.commit();j.close()
    with pytest.raises(ValueError,match='mismatch'):m.migrate(path,profile_shapes=True)


def test_same_writer_lock_blocks_migration(tmp_path):
    path,_,_=populated(tmp_path)
    with m.runner_lock(tmp_path/'out'):
        with pytest.raises((OSError,BlockingIOError)):m.migrate(path,apply=True,backup=tmp_path/'backup.sqlite')
