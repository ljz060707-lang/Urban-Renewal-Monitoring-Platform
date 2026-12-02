"""Monitor an explicitly configured cloud job and verify every delivered byte."""
from __future__ import annotations
import argparse,hashlib,html,json,os,shlex,subprocess,time,tarfile
from pathlib import Path

def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(t,p)

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def run(config):
    c=json.loads(Path(config).read_text(encoding='utf-8-sig'));local=Path(c['local']);local.mkdir(parents=True,exist_ok=True)
    opts=['-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','ConnectTimeout=20','-o','ServerAliveInterval=30','-i',c['key']]
    def ssh(cmd):return subprocess.check_output(['ssh',*opts,c['host'],cmd],text=True,encoding='utf-8',timeout=90)
    def offload_reviews():
        if not c.get('archive_tool'):return
        free=int(ssh('df -B1 --output=avail '+shlex.quote(c['remote'])+' | tail -1').strip())
        if free>=20*(1<<30):return
        command='python3 '+shlex.quote(c['archive_tool'])+' --root '+shlex.quote(c['remote'])
        pack=json.loads(ssh(command+' --action pack'))
        if pack.get('empty'):return
        archive=local/pack['path']
        subprocess.run(['scp','-q',*opts,c['host']+':'+c['remote']+'/'+pack['path'],str(archive)],check=True)
        if digest(archive)!=pack['sha256']:raise ValueError('Review archive hash mismatch')
        with tarfile.open(archive) as tf:
            expected={r['path'] for r in pack['files']}
            for member in tf.getmembers():
                target=(local/member.name).resolve()
                if not member.isfile() or member.name not in expected or not target.is_relative_to(local.resolve()):raise ValueError('Unsafe archive member')
                target.parent.mkdir(parents=True,exist_ok=True)
                with tf.extractfile(member) as source,target.open('wb') as dest:
                    import shutil
                    shutil.copyfileobj(source,dest)
        for r in pack['files']:
            target=local/r['path']
            if target.stat().st_size!=r['bytes'] or digest(target)!=r['sha256']:raise ValueError('Review evidence verification failed')
        save(local/('ARCHIVE_VERIFIED_'+pack['id']+'.json'),pack)
        ssh(command+' --action ack --id '+shlex.quote(pack['id']));archive.unlink()
    while True:
        try:
            p=json.loads(ssh('cat '+shlex.quote(c['remote']+'/PIPELINE.json')));save(local/'PIPELINE.json',p)
            detail=ssh('if test -f '+shlex.quote(c['remote']+'/CURRENT.json')+'; then cat '+shlex.quote(c['remote']+'/CURRENT.json')+'; fi')
            if detail:save(local/'CURRENT.json',json.loads(detail))
            gpu=ssh('nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader')
            text='<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="60"><title>全自动生产进度</title><style>body{font:17px/1.7 system-ui;max-width:1050px;margin:40px auto}pre{white-space:pre-wrap}</style><h1>西安三期全自动生产</h1>'
            text+='<p>更新：'+time.strftime('%Y-%m-%d %H:%M:%S')+'</p><p>阶段：'+html.escape(p['stage'])+'</p><p>GPU：'+html.escape(gpu)+'</p><p>完整调度链已挂接；云端计算完成和本地校验交付分别记录。</p><h2>完成阶段</h2><pre>'+html.escape('\n'.join(p['completed']))+'</pre><h2>当前详情</h2><pre>'+html.escape(detail or json.dumps(p.get('detail'),ensure_ascii=False))+'</pre>'
            temp=local/'progress.tmp';temp.write_text(text,encoding='utf-8');os.replace(temp,local/'全自动生产进度.html')
            if p['stage']=='CLOUD_DELIVERY_READY_PENDING_VERIFIED_DOWNLOAD':break
            if 'audit' not in p['stage'] and 'export' not in p['stage']:offload_reviews()
            if p['stage']=='FAILED_REQUIRES_REPAIR':print('PIPELINE_FAILURE',p.get('detail'),flush=True)
        except Exception as exc:save(local/'MONITOR_ERROR.json',dict(error=str(exc),at=time.time()))
        time.sleep(60)
    receipt=json.loads(ssh('cat '+shlex.quote(c['remote']+'/DELIVERY.json')));completed=[]
    for item in receipt['files']:
        target=(local/item['path']).resolve()
        if not target.is_relative_to(local.resolve()):raise ValueError('Unsafe product path')
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists() or digest(target)!=item['sha256']:
            tmp=target.with_suffix(target.suffix+'.download')
            for attempt in range(3):
                r=subprocess.run(['scp','-q',*opts,c['host']+':'+c['remote']+'/'+item['path'],str(tmp)])
                if r.returncode==0 and tmp.stat().st_size==item['bytes'] and digest(tmp)==item['sha256']:break
                if attempt==2:raise RuntimeError('Delivery verification failed: '+item['path'])
            os.replace(tmp,target)
        completed.append(item);save(local/'DOWNLOAD_PROGRESS.json',dict(completed=completed,total=len(receipt['files'])))
    receipt['local_transfer_verified']=True;receipt['local_verified_at']=time.time();save(local/'LOCAL_DELIVERY.json',receipt)
    page=local/'全自动生产进度.html'
    body=page.read_text(encoding='utf-8') if page.exists() else '<meta charset="utf-8">'
    page.write_text(body+'<h2>本地交付校验完成</h2><p>清单内所有文件均已回传，并通过长度及 SHA256 校验。独立精度资格见 LOCAL_DELIVERY.json。</p>',encoding='utf-8')
    print('LOCAL_DELIVERY_ALL_FILES_SHA256_VERIFIED',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();run(a.config)
