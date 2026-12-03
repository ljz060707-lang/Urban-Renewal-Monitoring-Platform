import hashlib
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from PIL import Image

from urban_monitor.submeter import visual_workers,visual_review_queue
from urban_monitor.submeter.visual_review import parse_review


def fixture_reviewer(tmp_path):
    db=sqlite3.connect(':memory:')
    db.execute('CREATE TABLE reviews(kind,target,response,image_sha,model_sha,created)')
    receipt=tmp_path/'validation.json'
    receipt.write_text(json.dumps(dict(approved=True,workers=2,model_sha='model',validation_count=1000,
        backend_sha256=hashlib.sha256(open(visual_workers.__file__,'rb').read()).hexdigest())))
    cfg=dict(visual_workers=2,visual_workers_validation=str(receipt),visual_workers_validation_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())
    r=SimpleNamespace(j=SimpleNamespace(out=tmp_path,db=db,cfg=cfg),identity='model',torch=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda:None)))
    return r


RAW=json.dumps(dict(candidate_class='roof_only',roof_coverage='complete',confidence=.9,reason='Visible roof edges'))


def test_order_evidence_and_resume_after_receipt_before_db_commit(tmp_path):
    r=fixture_reviewer(tmp_path);calls=[]
    r._single_image_workers=SimpleNamespace(map=lambda requests:calls.append(requests) or [RAW]*len(requests))
    requests=[(Image.new('RGB',(16,16),(i*40,20,30)),'inspect','object',i) for i in range(3)]
    answers=visual_review_queue.ask_many(r,requests)
    assert len(answers)==3 and all(x['geometry_sufficient'] for x in answers)
    assert r.j.db.execute('select target from reviews order by rowid').fetchall()==[('0',),('1',),('2',)]
    for p in (tmp_path/'visual_evidence/object').glob('*.json'):
        record=json.loads(p.read_text())
        assert record['image_sha']==hashlib.sha256(p.with_suffix('.jpg').read_bytes()).hexdigest()
    # Simulate interruption after the evidence JSON is durable but before DB insert.
    r.j.db.execute("delete from reviews where target='1'");r.j.db.commit()
    visual_review_queue.ask_many(r,requests)
    assert calls[-1]==[]
    assert r.j.db.execute('select count(*) from reviews').fetchone()[0]==3
    visual_review_queue.ask_many(r,requests)
    assert r.j.db.execute('select count(*) from reviews').fetchone()[0]==3


def test_bad_response_retries_only_failed_object_with_original_pixels(tmp_path):
    r=fixture_reviewer(tmp_path);images=[Image.new('RGB',(12,12),color) for color in ['red','blue','green']]
    r._single_image_workers=SimpleNamespace(map=lambda requests:[RAW,RuntimeError('GPU memory'),'{bad json}'])
    retries=[]
    def ask(image,prompt,kind,target):
        retries.append(target);assert image is images[target]
        return parse_review(RAW,kind,prompt)
    r.ask=ask
    answers=visual_review_queue.ask_many(r,[(im,'inspect','object',i) for i,im in enumerate(images)])
    assert retries==[1,2] and len(answers)==3
    assert r.j.db.execute('select target from reviews').fetchall()==[('0',)]
    assert len(list((tmp_path/'visual_evidence/object').glob('*.worker_failure.json')))==2


@pytest.mark.parametrize('field,value',[('approved',False),('workers',4),('model_sha','other'),('backend_sha256','changed'),('validation_count',32)])
def test_configuration_cannot_bypass_replay_selection(tmp_path,field,value):
    r=fixture_reviewer(tmp_path)
    p=tmp_path/'validation.json';v=json.loads(p.read_text());v[field]=value;p.write_text(json.dumps(v))
    r.j.cfg['visual_workers_validation_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    with pytest.raises(ValueError):visual_review_queue.configured_workers(r)


def test_changed_receipt_hash_rejected(tmp_path):
    r=fixture_reviewer(tmp_path);(tmp_path/'validation.json').write_text('{}')
    with pytest.raises(ValueError,match='receipt changed'):visual_review_queue.configured_workers(r)


def test_each_model_wrapper_is_exclusive_and_results_keep_input_order():
    pool=visual_workers.SingleImageWorkers.__new__(visual_workers.SingleImageWorkers)
    pool.workers=4;pool.executor=ThreadPoolExecutor(max_workers=4);active=set();lock=threading.Lock()
    def infer(worker,image,prompt):
        with lock:
            assert worker not in active
            active.add(worker)
        try:
            time.sleep(.001*(4-worker))
            if image==5:raise ValueError('one failure')
            return image
        finally:
            with lock:active.remove(worker)
    pool.infer=infer
    try:results=pool.map([(i,'prompt') for i in range(20)])
    finally:pool.close()
    assert len(results)==20 and isinstance(results[5],ValueError)
    assert all(results[i]==i for i in range(20) if i!=5)
    assert not active


def test_default_path_keeps_original_single_ask():
    calls=[];r=SimpleNamespace(j=SimpleNamespace(cfg={}),ask=lambda *a:calls.append(a) or a[-1])
    requests=[('image','prompt','object',1),('image2','prompt','object',2)]
    assert visual_review_queue.ask_many(r,requests)==[1,2]
    assert calls==requests
