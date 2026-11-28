"""Publish completed local evidence, separate from GPU training."""
from pathlib import Path
import hashlib,json,shutil,time,zipfile

ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'work/temporal_continuation_20261126_v7'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def status(stage,**kw):
    p=RUN/'LIVE_STATUS.json';tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(stage=stage,updated=time.time(),report=str(RUN/'report/训练报告.html'),**kw),ensure_ascii=False),encoding='utf-8');tmp.replace(p)


def main():
    status('archiving')
    bundle=RUN.parent/'temporal_v7_evidence.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(RUN.rglob('*')):
            if p.is_file():z.write(p,str(p.relative_to(RUN)))
    with zipfile.ZipFile(bundle) as z:assert z.testzip() is None
    destination=Path('F:/亚米遥感系统/05_训练记录与模型/按模块管理/06_变化识别/TEMPORAL_CONTINUATION_20261126')
    destination.mkdir(parents=True,exist_ok=True)
    shutil.copy2(bundle,destination/bundle.name)
    assert sha(bundle)==sha(destination/bundle.name)
    report_dir=Path('F:/亚米遥感系统/06_验收与审阅/时序续训_20261126')
    report_dir.mkdir(parents=True,exist_ok=True)
    for name in ('训练报告.html','RESULTS.json','training_curves.png','four_month_case.png'):
        shutil.copy2(RUN/'report'/name,report_dir/name)
        assert sha(RUN/'report'/name)==sha(report_dir/name)
    (RUN/'ARCHIVE.json').write_text(json.dumps(dict(path=str(destination/bundle.name),sha256=sha(bundle),verified=True)),encoding='utf-8')
    status('complete',archive=str(destination/bundle.name))


if __name__=='__main__':
    try:main()
    except Exception as e:status('archive_failed',reason=str(e));raise
