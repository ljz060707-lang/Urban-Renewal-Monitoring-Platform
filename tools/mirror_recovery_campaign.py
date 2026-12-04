"""Observe an isolated timing campaign and verify successful local deliveries.

Uses an existing untracked SSH connection config. Failed audits only return
their profile; no completion receipt is fabricated. Also returns the queued
existing-GT diagnostic when it finishes. Does not alter cloud production DBs.
"""
import argparse,json,subprocess,time
from pathlib import Path
from tools.mirror_full_delivery import run as mirror,save


def run(connection,queue,output):
    cfg=json.loads(Path(connection).read_text(encoding='utf-8-sig'));out=Path(output);out.mkdir(parents=True,exist_ok=True)
    opts=['-o','BatchMode=yes','-o','ConnectTimeout=20','-i',cfg['key']];remote='/root/urban-production/xian_full_20261202'
    progress=out/'CAMPAIGN_PROGRESS.json';done=json.loads(progress.read_text(encoding='utf-8')).get('returned',{}) if progress.exists() else {}
    done={name:status for name,status in done.items() if (out/name/'PROFILE.json').exists()}
    script='''import pathlib,json
r=pathlib.Path(%r);queue=json.loads((r/%r).read_text());rows=[]
for m in queue['manifests']:
 c=json.loads(pathlib.Path(m).read_text());p=r/c['output'];f=p/'PROFILE.json';v=json.loads(f.read_text()) if f.exists() else {}
 current=json.loads((p/'CURRENT.json').read_text()) if (p/'CURRENT.json').exists() else {}
 terminal=v.get('status') in ('COMPLETE','AUDIT_BLOCKED','FAILED')
 rows.append(dict(name=pathlib.Path(m).parent.name,remote=str(p),status=v.get('status'),stage=v.get('stage') if terminal else current.get('stage',v.get('stage')),detail=current.get('detail'),at=current.get('at')))
f=r/'outputs/visual_gt_probe_20261204/RESULT.json';g=json.loads(f.read_text()) if f.exists() else {}
print(json.dumps(dict(pilots=rows,gt_probe=dict(status=g.get('status','QUEUED'),processed=len(g.get('results',[])),metrics=g.get('metrics')))))
'''%(remote,queue)
    while True:
        try:
            raw=subprocess.check_output(['ssh',*opts,cfg['host'],'python3 -'],input=script,text=True,encoding='utf-8',timeout=60);state=json.loads(raw)
            for item in state['pilots']:
                name=item['name'];status=item['status']
                if name in done or status not in ('COMPLETE','AUDIT_BLOCKED','FAILED'):continue
                dest=out/name;dest.mkdir(exist_ok=True)
                if status=='COMPLETE':
                    selected={k:v for k,v in cfg.items() if k not in ('archive_tool','guard_tool','recovery_status')}
                    selected.update(local=str(dest),remote=item['remote'],title='恢复计时第二轮 '+name+'（非全域交付）')
                    config=out/(name+'_MIRROR.json');save(config,selected);mirror(config);returned='LOCAL_DELIVERY_VERIFIED'
                else:returned=status
                subprocess.run(['scp','-q',*opts,cfg['host']+':'+item['remote']+'/PROFILE.json',str(dest/'PROFILE.json')],check=True)
                done[name]=returned
            save(progress,dict(at=time.time(),**state,returned=done))
            if len(done)==len(state['pilots']) and state['gt_probe']['status']=='COMPLETE':
                subprocess.run(['scp','-q',*opts,cfg['host']+':'+remote+'/outputs/visual_gt_probe_20261204/RESULT.json',str(out/'VISUAL_GT_PROBE_RESULT.json')],check=True)
                break
        except (OSError,ValueError,subprocess.SubprocessError) as exc:save(out/'LAST_ERROR.json',dict(at=time.time(),error=str(exc)))
        time.sleep(60)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--connection',required=True);p.add_argument('--queue',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.connection,a.queue,a.output)
