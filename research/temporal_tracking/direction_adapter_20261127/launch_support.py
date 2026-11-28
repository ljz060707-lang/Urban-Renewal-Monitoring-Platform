"""Independent sequential workers for audited-support directional training."""
from pathlib import Path
import hashlib,json,shutil,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[3];WORK=ROOT/'work/temporal_valid_event_sampling_20261127_v1'
WORK.mkdir(exist_ok=True)
if (WORK/'SUPERVISOR.json').exists():raise FileExistsError('Choose a fresh version')
files=list(Path(__file__).parent.glob('*.py'))+list((ROOT/'research/temporal_tracking/protected_state_20261126').glob('*.py'))
files+=[ROOT/x for x in ['research/temporal_tracking/event_balance_20261126/train.py','research/temporal_tracking/continuation_20261126/train.py','research/temporal_tracking/continuation_20261126/recover.py','research/temporal_tracking/overnight_20261125/train.py','src/urban_monitor/change/models/siamese_unet.py','src/urban_monitor/change/models/temporal_scan.py']]
hashes={}
for f in files:
    dest=WORK/'source'/f.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
    hashes[str(f.relative_to(ROOT))]=hashlib.sha256(f.read_bytes()).hexdigest()
(WORK/'SOURCE_RECEIPT.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
results={}
for kind in ('linear','spatial'):
    (WORK/'SUPERVISOR.json').write_text(json.dumps(dict(stage='running',arm=kind,results=results)),encoding='utf-8')
    with (WORK/(kind+'.log')).open('w',encoding='utf-8') as out,(WORK/(kind+'.stderr.log')).open('w',encoding='utf-8') as err:
        worker=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('support_train.py')),'--kind',kind],cwd=ROOT,stdout=out,stderr=err)
        try:code=worker.wait(timeout=3.2*3600)
        except subprocess.TimeoutExpired:worker.terminate();worker.wait();code=-9
    results[kind]=dict(exit_code=code,finished=time.time())
(WORK/'SUPERVISOR.json').write_text(json.dumps(dict(stage='finished',results=results)),encoding='utf-8')
report=WORK/'report';report.mkdir(exist_ok=True)
keys=['second/new','second/dem','sn7/new','sn7/dem','sn7/stable','s2looking/cd']
body='<meta charset="utf-8"><h1>有效事件采样训练</h1><p>按有效掩膜建立事件池，每batch保留有效事件。原标签、门槛和原始资产不改写。内部验证用于内选，不是独立城市验收。</p><table border="1"><tr><th>组别</th><th>退出码</th><th>入选轮次</th><th>完整验证</th>'+''.join('<th>'+k+' F1</th>' for k in keys)+'</tr>'
for kind,value in results.items():
    f=WORK/kind/'RESULTS.json'
    r=json.loads(f.read_text(encoding='utf-8')) if f.exists() else {}
    body+='<tr><td>'+kind+'</td><td>'+str(value['exit_code'])+'</td><td>'+str(r.get('selected_epoch'))+'</td><td>'+str(r.get('validation_complete',False))+'</td>'+''.join('<td>%.4f</td>'%r.get('validation',{}).get(k,{}).get('f1',float('nan')) for k in keys)+'</tr>'
(report/'训练报告.html').write_text(body+'</table><p>epoch0表示新训练未超过已有候选。</p>',encoding='utf-8')
