"""Resumable sequential GPU pilot queue; production DB remains read-only."""
import argparse,json,os,subprocess,time
from pathlib import Path


def save(path,value):
    path=Path(path);p=path.with_suffix('.tmp');p.write_text(json.dumps(value,indent=2));p.replace(path)


def run(root):
    import fcntl
    root=Path(root).resolve();lock=(root/'recovery_pilots.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=json.loads((root/'COORDINATE_RECOVERY.json').read_text());migration=json.loads(Path(plan['migration_receipt']).read_text())
    if migration['status']!='MIGRATED':raise ValueError('Migration must pass before pilots')
    queue=json.loads((root/'RECOVERY_PILOTS.json').read_text());results=[]
    for manifest in queue['manifests']:
        cfg=json.loads(Path(manifest).read_text());out=root/cfg['output'];profile=out/'PROFILE.json'
        state=json.loads(profile.read_text()) if profile.exists() else {}
        if state.get('status') not in ('COMPLETE','AUDIT_BLOCKED'):
            save(root/'RECOVERY_STATUS.json',dict(stage='C_RUNNING_FULL_CHAIN_PILOT',manifest=manifest,at=time.time(),pid=os.getpid(),completed=results,production_resumed=False))
            code=subprocess.run([cfg['compute_python'],'-u',str(root/'profile_recovery_stages.py'),'--manifest',manifest]).returncode
            state=json.loads(profile.read_text()) if profile.exists() else dict(status='FAILED',exit_code=code)
            # A failed stage is a finding requiring repair, not an accepted pilot.
        results.append(dict(manifest=manifest,status=state.get('status'),stage=state.get('stage'),profile=str(profile)))
    save(root/'RECOVERY_STATUS.json',dict(stage='C_PILOTS_MEASURED_REQUIRES_REVIEW',at=time.time(),completed=results,production_resumed=False,automatic_routing_promotion=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();run(a.root)
