from pathlib import Path
import json,os,subprocess,sys,time,hashlib,shutil
ROOT=Path(__file__).resolve().parents[3];WORK=ROOT/'work/temporal_direction_adapter_20261127_v1'
WORK.mkdir(parents=True,exist_ok=True)
if (WORK/'SUPERVISOR.json').exists():raise FileExistsError('Choose a fresh version')
snap=WORK/'source';snap.mkdir();results={}
for f in Path(__file__).parent.glob('*.py'):shutil.copy2(f,snap/f.name)
for kind in ('linear','spatial'):
 (WORK/'SUPERVISOR.json').write_text(json.dumps(dict(stage='running',arm=kind,results=results)),encoding='utf-8')
 with (WORK/(kind+'.log')).open('w',encoding='utf-8') as out,(WORK/(kind+'.stderr.log')).open('w',encoding='utf-8') as err:
  child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('train.py')),'--kind',kind],cwd=ROOT,stdout=out,stderr=err)
  try:code=child.wait(timeout=3.2*3600)
  except subprocess.TimeoutExpired:child.terminate();child.wait();code=-9
 results[kind]=dict(exit_code=code,finished=time.time())
(WORK/'SUPERVISOR.json').write_text(json.dumps(dict(stage='finished',results=results)),encoding='utf-8')
report=WORK/'report';report.mkdir(exist_ok=True)
body='<meta charset="utf-8"><h1>?????????</h1><p>???????????????????epoch0????????????</p><pre>'+json.dumps(results,indent=2)+'</pre>'
for kind in results:
 f=WORK/kind/'RESULTS.json'
 if f.exists():
  r=json.loads(f.read_text());m=r['validation']
  body+='<p>'+kind+' selected_epoch='+str(r['selected_epoch'])+' complete='+str(r['validation_complete'])+'</p><pre>'+json.dumps({k:m.get(k) for k in ['second/new','second/dem','sn7/new','sn7/dem']},indent=2)+'</pre>'
(report/'????.html').write_text(body,encoding='utf-8')
