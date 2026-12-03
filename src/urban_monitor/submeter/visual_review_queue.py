"""Main-thread evidence persistence around validated single-image workers."""
import hashlib
import gc
import json
import time
from pathlib import Path


def configured_workers(reviewer):
    cfg=reviewer.j.cfg;workers=int(cfg.get('visual_workers',1))
    if workers==1:return 1
    if workers not in (2,4,8):raise ValueError('Unsupported visual workers')
    receipt=Path(cfg['visual_workers_validation'])
    if hashlib.sha256(receipt.read_bytes()).hexdigest()!=cfg['visual_workers_validation_sha256']:
        raise ValueError('Visual worker receipt changed')
    result=json.loads(receipt.read_text())
    from . import visual_workers
    source_sha=hashlib.sha256(Path(visual_workers.__file__).read_bytes()).hexdigest()
    if not (result.get('approved') is True and result.get('workers')==workers and
            result.get('model_sha')==reviewer.identity and result.get('backend_sha256')==source_sha and
            result.get('validation_count',0)>=1000):
        raise ValueError('Visual worker configuration has not passed equivalence replay')
    return workers


def persist(reviewer,kind,target,record):
    db=reviewer.j.db
    if not db.execute('SELECT 1 FROM reviews WHERE kind=? AND target=? AND image_sha=? AND model_sha=? LIMIT 1',
                      (kind,str(target),record['image_sha'],reviewer.identity)).fetchone():
        db.execute('INSERT INTO reviews(kind,target,response,image_sha,model_sha,created) VALUES(?,?,?,?,?,?)',
                   (kind,str(target),json.dumps(record),record['image_sha'],reviewer.identity,record.get('at',time.time())))
        db.commit()


def ask_many(reviewer,requests):
    workers=configured_workers(reviewer)
    if workers==1:return [reviewer.ask(*request) for request in requests]
    from PIL import Image
    from .visual_review import parse_review
    from .full_delivery import save
    from .visual_workers import SingleImageWorkers
    if not getattr(reviewer,'_review_identity_index',False):
        reviewer.j.db.execute('CREATE INDEX IF NOT EXISTS reviews_identity ON reviews(kind,target,image_sha,model_sha)')
        reviewer.j.db.commit();reviewer._review_identity_index=True
    if not hasattr(reviewer,'_single_image_workers'):
        reviewer._single_image_workers=SingleImageWorkers(reviewer,workers)
    pending=[];answers=[None]*len(requests)
    for i,(image,prompt,kind,target) in enumerate(requests):
        folder=reviewer.j.out/'visual_evidence'/kind;folder.mkdir(parents=True,exist_ok=True)
        name=hashlib.sha256((str(target)+prompt+hashlib.sha256(image.tobytes()).hexdigest()).encode()).hexdigest()
        path=folder/(name+'.jpg');image.save(path,quality=95)
        digest=hashlib.sha256(path.read_bytes()).hexdigest();cached=folder/(name+'.json')
        if cached.exists():
            record=json.loads(cached.read_text())
            if record['model_sha']==reviewer.identity and record['image_sha']==digest:
                answers[i]=record['answer'];persist(reviewer,kind,target,record);continue
        pending.append((i,Image.open(path).convert('RGB'),prompt,kind,target,digest,cached))
    raws=reviewer._single_image_workers.map([(image,prompt) for _,image,prompt,*_ in pending])
    # All GPU workers have returned before any original-model serial retry.
    # Failed generation tracebacks can retain CUDA inputs/cache. Detach every
    # failure before retrying any item, so one OOM cannot pin all worker buffers.
    failed=False
    for raw in raws:
        if isinstance(raw,Exception):
            raw.__traceback__=None;raw.__context__=None;raw.__cause__=None;failed=True
    if failed:gc.collect();reviewer.torch.cuda.empty_cache()
    for item,raw in zip(pending,raws):
        i,image,prompt,kind,target,digest,cached=item
        try:
            if isinstance(raw,Exception):raise raw
            answer=parse_review(raw,kind,prompt)
        except Exception as exc:
            save(cached.with_suffix('.worker_failure.json'),dict(error=repr(exc),raw=str(raw),image_sha=digest))
            reviewer.torch.cuda.empty_cache()
            answers[i]=reviewer.ask(*requests[i])
            continue
        record=dict(answer=answer,raw_response=raw,prompt=prompt,image_sha=digest,model_sha=reviewer.identity,
                    at=time.time(),execution_backend='isolated_single_image_workers',workers=workers,
                    validation_sha256=reviewer.j.cfg['visual_workers_validation_sha256'])
        save(cached,record);persist(reviewer,kind,target,record);answers[i]=answer
    return answers
