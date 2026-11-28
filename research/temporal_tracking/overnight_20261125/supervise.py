"""Single GPU owner: prepare -> matched-budget comparisons -> full evaluation -> report."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,os,subprocess,sys,time,traceback

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
WORK=ROOT/'work/temporal_20261125'
DEADLINE=datetime(2026,11,26,8,tzinfo=timezone(timedelta(hours=8))).timestamp()

def record(**values):
    p=WORK/'SUPERVISOR_STATUS.json';tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(dict(updated=time.time(),deadline=DEADLINE,**values),ensure_ascii=False,indent=2),encoding='utf-8')
    for attempt in range(50):
        try:tmp.replace(p);break
        except PermissionError:
            if attempt==49:raise
            time.sleep(.1)

def run(script,arguments,name):
    env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'src');env['PYTHONUNBUFFERED']='1'
    with (WORK/(name+'.log')).open('a',encoding='utf-8') as log:
        child=subprocess.Popen([sys.executable,'-u',str(HERE/script),*arguments],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        record(stage=name,status='running',pid=child.pid)
        print('START',name,child.pid,flush=True)
        while child.poll() is None:
            time.sleep(15)
        print('EXIT',name,child.returncode,flush=True)
        if child.returncode:
            record(stage=name,status='failed',exit_code=child.returncode,log=str(WORK/(name+'.log')))
            raise RuntimeError(f'{name} failed; inspect its log, no silent restart')

def main():
    WORK.mkdir(parents=True,exist_ok=True)
    import hashlib
    snapshot={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob('*.py'))}
    (WORK/'CODE_SNAPSHOT.json').write_text(json.dumps(snapshot,indent=2),encoding='utf-8')
    # Existing preparation has exactly one owner. Do not launch duplicate writers.
    while not(WORK/'PREPARED.json').exists():
        record(stage='waiting_for_preparation',status='running')
        if time.time()>DEADLINE-3600:raise RuntimeError('Preparation exceeded training budget')
        time.sleep(20)
    while (WORK/'WARMSTART_PROTOCOL.json').exists() and not (WORK/'SECOND_WARMSTART_DONE.json').exists():
        record(stage='waiting_for_common_warmstart',status='running')
        if time.time()>DEADLINE-3600:raise RuntimeError('Common warmstart did not finish')
        time.sleep(15)
    while not(WORK/'BANDON_READY.json').exists():
        record(stage='waiting_for_bandon',status='running')
        if time.time()>DEADLINE-3600:raise RuntimeError('BANDON preparation did not finish')
        time.sleep(15)
    while (WORK/'JOINT_WARMSTART_PROTOCOL.json').exists() and not(WORK/'JOINT_WARMSTART_DONE.json').exists():
        record(stage='waiting_for_joint_warmstart',status='running')
        if time.time()>DEADLINE-3600:raise RuntimeError('Joint warmstart did not finish')
        time.sleep(15)
    rows=json.loads((WORK/'manifest.json').read_text(encoding='utf-8'))
    if not any(r['dataset']=='bandon' for r in rows):
        rows+=json.loads((WORK/'bandon_records.json').read_text(encoding='utf-8'))
        (WORK/'manifest.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
        import hashlib
        prepared=json.loads((WORK/'PREPARED.json').read_text());prepared.update(records=len(rows),manifest_sha256=hashlib.sha256((WORK/'manifest.json').read_bytes()).hexdigest())
        (WORK/'PREPARED.json').write_text(json.dumps(prepared,indent=2))
    variants=['baseline','factorized','factorized_scan']
    for i,variant in enumerate(variants):
        remaining=DEADLINE-time.time()-2700 # reserve45min for complete evaluation and report
        if remaining<=0:break
        stop=time.time()+remaining/(len(variants)-i)
        run('train.py',['--variant',variant,'--epochs','30','--batch','4','--workers','2','--stop-at',str(stop)],'train_'+variant)
        run('report.py',[],'progress_report_'+variant)
    run('report.py',['--evaluate'],'full_evaluation')
    run('report.py',['--final'],'final_report')
    run('verify_delivery.py',[],'verify_delivery')
    # Canonical deliverable keeps weights with module assets and reports with review evidence.
    import shutil
    archive=Path('F:/亚米遥感系统/05_训练记录与模型/按模块管理/06_变化识别/TEMPORAL_20261125_OVERNIGHT')
    archive.mkdir(parents=True,exist_ok=True)
    for name in ('PROTOCOL.json','LABEL_AUDIT.json','manifest.json','PREPARED.json','INITIAL_WEIGHTS.json','GPU_SMOKE.json','CODE_SNAPSHOT.json','WARMSTART_PROTOCOL.json','WARMSTART_HISTORY.json','SECOND_WARMSTART_DONE.json','JOINT_WARMSTART_PROTOCOL.json','JOINT_WARMSTART_HISTORY.json','JOINT_WARMSTART_DONE.json','BANDON_READY.json','SECOND_BUILDING_LABEL_AUDIT.json','DELIVERY_VERIFICATION.json','initial.pth','initial_second.pth','initial_joint.pth'):
        if(WORK/name).exists():shutil.copy2(WORK/name,archive/name)
    shutil.copytree(WORK/'runs',archive/'runs',dirs_exist_ok=True)
    shutil.copytree(HERE,archive/'scripts',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    logdir=archive/'logs';logdir.mkdir(exist_ok=True)
    for p in WORK.glob('*.log'):shutil.copy2(p,logdir/p.name)
    shutil.copytree(WORK/'BANDON_source/lists',archive/'BANDON_author_lists',dirs_exist_ok=True)
    report=Path('F:/亚米遥感系统/06_验收与审阅/时序检测训练_20261126')
    shutil.copytree(WORK/'report',report,dirs_exist_ok=True)
    record(stage='delivered',status='complete',report=str(report),weights=str(archive),completed_at=time.time(),before_deadline=time.time()<=DEADLINE)
    print('DELIVERED',report,flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        record(stage='supervisor',status='failed',error=str(e),traceback=traceback.format_exc());raise
