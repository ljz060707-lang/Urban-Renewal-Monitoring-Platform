"""Stage sealed review images for verified local offload when cloud disk is low.

ack is called ONLY after the mirror verifies every extracted file. It removes
only matching files beneath this batch's visual_evidence, never input imagery.
"""
import argparse,hashlib,json,os,tarfile
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def save(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2),encoding='utf-8');os.replace(t,p)

def run(root,action,identity=None):
    root=Path(root).resolve();pending=root/'ARCHIVE_PENDING.json';ledger=root/'ARCHIVED_FILES.json'
    if action=='pack':
        if pending.exists():return json.loads(pending.read_text())
        records=[]
        for p in sorted((root/'visual_evidence').rglob('*.json')):
            jpg=p.with_suffix('.jpg')
            if not jpg.is_file():continue
            for file in (p,jpg):
                if file.is_symlink() or not file.resolve().is_relative_to(root/'visual_evidence'):raise ValueError('Unsafe review file')
                records.append(dict(path=file.relative_to(root).as_posix(),bytes=file.stat().st_size,sha256=sha(file)))
            if len(records)>=1000:break
        if not records:return dict(empty=True)
        ident=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest();target=root/('review_archive_'+ident+'.tar')
        with tarfile.open(target.with_suffix('.part'),'w') as tf:
            for r in records:tf.add(root/r['path'],arcname=r['path'],recursive=False)
        os.replace(target.with_suffix('.part'),target)
        record=dict(id=ident,path=target.name,sha256=sha(target),files=records);save(pending,record);return record
    record=json.loads(pending.read_text())
    if record['id']!=identity:raise ValueError('Archive ACK identity mismatch')
    old=json.loads(ledger.read_text()) if ledger.exists() else []
    union={r['path']:r for r in old}
    for r in record['files']:
        p=(root/r['path']).resolve()
        if not p.is_relative_to(root/'visual_evidence'):raise ValueError('Unsafe archive member')
        if p.exists() and sha(p)!=r['sha256']:raise ValueError('Evidence changed after packing')
        union[r['path']]=r
    # Journal acknowledgement before removing recoverable cloud duplicates.
    save(ledger,list(union.values()))
    for r in record['files']:(root/r['path']).unlink(missing_ok=True)
    (root/record['path']).unlink(missing_ok=True);pending.unlink()
    return dict(acknowledged=identity,files=len(record['files']))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--action',choices=['pack','ack'],required=True);p.add_argument('--id');a=p.parse_args();print(json.dumps(run(a.root,a.action,a.id)))
