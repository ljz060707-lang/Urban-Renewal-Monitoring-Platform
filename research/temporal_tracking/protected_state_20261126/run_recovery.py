"""Sequential isolated workers: one arm failing cannot cancel the other."""
from pathlib import Path
import json,os,shutil,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'work/temporal_recovery_20261127_v1'
WORK.mkdir(parents=True,exist_ok=True)
if (WORK/'SUPERVISOR.json').exists():raise FileExistsError('Recovery already initialized')
source=WORK/'source';source.mkdir()
for path in Path(__file__).parent.glob('*.py'):shutil.copy2(path,source/path.name)
results={}
for arm in ('staged_anchored','isolated_state'):
    (WORK/'SUPERVISOR.json').write_text(json.dumps(dict(stage='running',arm=arm,pid=os.getpid(),results=results)),encoding='utf-8')
    with (WORK/(arm+'.log')).open('w',encoding='utf-8') as out,(WORK/(arm+'.stderr.log')).open('w',encoding='utf-8') as err:
        process=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('recover_train.py')),'--arm',arm],cwd=ROOT,stdout=out,stderr=err)
        try:code=process.wait(timeout=3.25*3600)
        except subprocess.TimeoutExpired:process.terminate();process.wait();code=-9
    results[arm]=dict(exit_code=code,finished=time.time())
(WORK/'SUPERVISOR.json').write_text(json.dumps(dict(stage='finished',results=results)),encoding='utf-8')
report=WORK/'report';report.mkdir(exist_ok=True)
body='<meta charset="utf-8"><h1>时序恢复训练</h1><p>每组独立进程，完整结果见各组RESULTS.json；无完整验证不认定新精度。</p><pre>'+json.dumps(results,indent=2)+'</pre>'
keys=['s2looking/cd','second/new','second/dem','sn7/stable','sn7/new','sn7/dem']
body+='<table border="1"><tr><th>组别</th><th>验证完整</th>'+''.join('<th>'+k+' F1</th>' for k in keys)+'</tr>'
for arm in results:
    path=WORK/arm/'RESULTS.json'
    if not path.exists():continue
    value=json.loads(path.read_text(encoding='utf-8'))
    body+='<tr><td>'+arm+'</td><td>'+str(value['validation_complete'])+'</td>'+''.join('<td>%.4f</td>'%value['validation'].get(k,{}).get('f1',float('nan')) for k in keys)+'</tr>'
body+='</table><p>内部验证用于内选；未读取Test，城市模型未替换。两组历史更新预算不同，本轮为恢复与补训，不是公平架构消融。</p>'
(report/'训练报告.html').write_text(body,encoding='utf-8')
