# -*- coding: utf-8 -*-
"""Complete the same verified delivery with a per-member hashed archive capsule.

F: per-file metadata operations were measured at only43 files in several minutes.
Evaluation remains owned by55312; no training/evaluation is relaunched here.
"""
from pathlib import Path
import ctypes,hashlib,io,json,os,shutil,subprocess,sys,threading,time,zipfile
import numpy as np
from prearchive_labels import ARCHIVE,ROOT,WORK

HERE=Path(__file__).resolve().parent
REPORT=Path('F:/亚米遥感系统/06_验收与审阅/时序检测训练_20261126')
DEADLINE=1795651200

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def live(pid):
    h=ctypes.windll.kernel32.OpenProcess(0x1000,False,pid)
    if not h:return False
    code=ctypes.c_ulong();ctypes.windll.kernel32.GetExitCodeProcess(h,ctypes.byref(code));ctypes.windll.kernel32.CloseHandle(h)
    return code.value==259
def state(stage,**kw):
    save(WORK/'BUNDLE_DELIVERY_STATUS.json',dict(stage=stage,pid=os.getpid(),updated=time.time(),**kw))
def copy_verified(src,dst):
    dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dst)
    digest=sha(src);assert sha(dst)==digest,str(dst)
    return digest
def label_bundle():
    folder=WORK/'bandon_validation_correction';files=sorted((folder/'labels').glob('*.npz'));assert len(files)==3232
    hashes={}
    with zipfile.ZipFile(folder/'labels_bundle.zip','w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for p in files:
            b=p.read_bytes();hashes[p.name]=hashlib.sha256(b).hexdigest();z.writestr('labels/'+p.name,b)
    b=(folder/'labels_bundle.zip').read_bytes()
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        assert all(hashlib.sha256(z.read('labels/'+n)).hexdigest()==v for n,v in hashes.items())
    save(WORK/'PREARCHIVE_BANDON_LABELS.json',dict(status='corrected_label_bundle_verified',files=3232,
         files_sha256=hashes,bundle_sha256=hashlib.sha256(b).hexdigest(),
         scope='Complete canonical label ZIP; abandoned partial flat F copy is not the complete cache'))
def run(script,args=(),env=None):
    with (WORK/('bundle_'+Path(script).stem+'.log')).open('w',encoding='utf-8') as log:
        subprocess.run([sys.executable,str(HERE/script),*args],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
def keep_awake(stop):
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    stop.wait();ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

def main():
    stop=threading.Event();threading.Thread(target=keep_awake,args=(stop,),daemon=True).start()
    try:
        state('preparing_capsule')
        label_bundle()
        folders=[WORK/'runs'/n for n in ('baseline','factorized','factorized_scan')]+list((WORK/'extended/runs').iterdir())
        chosen=max(folders,key=lambda p:read(p/'RUN_STATUS.json')['best']);checkpoint=chosen/'best.pth'
        selected_sha=copy_verified(checkpoint,ARCHIVE/checkpoint.relative_to(WORK))
        state('waiting_for_existing_report',report_pid=55312,selected_checkpoint_sha256=selected_sha)
        while live(55312):time.sleep(2)
        status=read(WORK/'report/REPORT_STATUS.json');assert status['final'] and status['full_evaluations']==4
        handoff=read(WORK/'report/MODEL_HANDOFF.json');assert handoff['checkpoint_sha256']==selected_sha
        REPORT.mkdir(parents=True,exist_ok=True)
        for name in ('训练报告.html','MODEL_HANDOFF.json','metrics.csv','REPORT_STATUS.json'):
            copy_verified(WORK/'report'/name,REPORT/name)
        state('verifying_local_complete_delivery',report_generated=status['generated'])
        stage=WORK/'delivery_capsule_stage';stage.mkdir(exist_ok=True)
        env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'src');env['TEMPORAL_DELIVERY_STAGE']=str(stage)
        run('verify_delivery.py',env=env)
        verification=read(WORK/'DELIVERY_VERIFICATION.json');assert verification['full_gt_support_counts_verified']
        shutil.copytree(WORK/'runs',stage/'runs',dirs_exist_ok=True)
        shutil.copytree(HERE,stage/'scripts',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(WORK/'report',stage/'report',dirs_exist_ok=True)
        for p in WORK.iterdir():
            if p.is_file() and p.suffix in ('.json','.pth','.log'):shutil.copy2(p,stage/p.name)
        shutil.copytree(WORK/'BANDON_source/lists',stage/'BANDON_author_lists',dirs_exist_ok=True)
        state('packing_complete_archive')
        bundle=WORK/'TRAINING_ARCHIVE.zip';members={}
        with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
            for p in sorted(stage.rglob('*')):
                if not p.is_file():continue
                name=p.relative_to(stage).as_posix();h=hashlib.sha256()
                with p.open('rb') as src,z.open(name,'w',force_zip64=True) as dst:
                    for b in iter(lambda:src.read(8*1024*1024),b''):h.update(b);dst.write(b)
                members[name]=h.hexdigest()
            z.writestr('BUNDLE_MANIFEST.json',json.dumps(dict(files_sha256=members,complete_files=len(members)),indent=2))
        with zipfile.ZipFile(bundle) as z:
            for name,value in members.items():
                h=hashlib.sha256()
                with z.open(name) as f:
                    for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
                assert h.hexdigest()==value,name
        state('copying_verified_archive',files=len(members),bytes=bundle.stat().st_size)
        bundle_sha=copy_verified(bundle,ARCHIVE/'TRAINING_ARCHIVE.zip')
        # Whole-file SHA equality transfers every verified member guarantee to F.
        assert members['report/'+next((WORK/'report').glob('*.html')).name]==verification['report_sha256']
        for n,value in verification['final_delivery_sources_sha256'].items():assert members['scripts/'+n]==value
        for n,value in verification['final_project_source_snapshot_sha256'].items():assert members['source_snapshot/'+n]==value
        state('selected_archived_weight_cpu_inference')
        prior=read(WORK/'baseline_trained_inference_smoke/INFERENCE_RECEIPT.json')
        smoke=WORK/'selected_capsule_inference_smoke';assert not smoke.exists()
        run('predict_pair.py',['--checkpoint',handoff['archived_checkpoint'],'--t1',prior['t1'],'--t2',prior['t2'],
            '--device','cpu','--output',str(smoke)],env)
        inference=read(smoke/'INFERENCE_RECEIPT.json');assert inference['checkpoint_sha256']==selected_sha
        assert not inference['ground_truth_read_during_inference']
        assert inference['directional_temporal_order_status']=='unqualified_mixed_source_order'
        with np.load(smoke/'research_probabilities.npz') as z:
            v=z['valid'].astype(bool);assert v.any()
            for key in ('cd','new','dem','stable','presence1','presence2'):
                a=z[key][v];assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1
        receipt=dict(status='canonical_copy_and_selected_inference_verified',delivery_layout='complete_verified_zip_capsule',
            selected_run=handoff['selected_run'],checkpoint_sha256=selected_sha,archive_sha256=bundle_sha,
            archive=str(ARCHIVE/'TRAINING_ARCHIVE.zip'),archive_members=len(members),
            all_archive_members_sha256_verified=True,corrected_label_members=3232,
            report_generated=status['generated'],report_generated_before_deadline=status['generated']<=DEADLINE,
            directional_temporal_order_status='unqualified_mixed_source_order',
            inference_receipt=inference,ground_truth_read_during_inference=False,
            completed_at=time.time(),before_deadline=time.time()<=DEADLINE)
        for p in (WORK/'POST_DELIVERY_AUDIT.json',REPORT/'POST_DELIVERY_AUDIT.json',ARCHIVE/'POST_DELIVERY_AUDIT.json'):save(p,receipt)
        save(ARCHIVE/'ARCHIVE_LAYOUT.json',dict(layout='TRAINING_ARCHIVE.zip preserves complete original directory tree',
            selected_weight=handoff['archived_checkpoint'],source_snapshot='TRAINING_ARCHIVE.zip/source_snapshot',
            labels='TRAINING_ARCHIVE.zip/diagnostics/bandon_validation_correction/labels_bundle.zip',
            abandoned_partial_flat_labels='diagnostics/bandon_validation_correction/labels; not canonical',files=len(members)))
        save(ARCHIVE/'source_snapshot/SOURCE_BUNDLE.json',dict(archive='../TRAINING_ARCHIVE.zip',prefix='source_snapshot/',files=len(verification['final_project_source_snapshot_sha256'])))
        save(WORK/'SUPERVISOR_STATUS.json',dict(stage='delivered',status='complete',report=str(REPORT),weights=str(ARCHIVE),
            completed_at=time.time(),before_deadline=time.time()<=DEADLINE,deadline=DEADLINE,delivery_layout='complete_verified_zip_capsule'))
        state('complete',before_deadline=time.time()<=DEADLINE)
        print(json.dumps(receipt,ensure_ascii=False,indent=2),flush=True)
    finally:stop.set()

if __name__=='__main__':
    try:main()
    except Exception as e:
        state('failed',error=str(e));raise
