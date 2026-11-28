"""Bounded observer: never restarts training; runs endpoint audit after confirmed exit."""
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[3]
SCRIPTS=Path(__file__).parent
WORK=ROOT/'work/temporal_component_weight_20261128_v2'
OUT=ROOT/'work/temporal_component_followup_20261128_v1'


def save(name,value):
    tmp=OUT/(name+'.tmp');tmp.write_text(json.dumps(value,indent=2),encoding='utf8');tmp.replace(OUT/name)


def run(name,*args):
    with (OUT/(name+'.stdout.log')).open('w',encoding='utf8') as stdout,(OUT/(name+'.stderr.log')).open('w',encoding='utf8') as stderr:
        subprocess.run([sys.executable,str(SCRIPTS/name),*args],cwd=ROOT,stdout=stdout,stderr=stderr,check=True,timeout=900)


def main():
    global WORK,OUT
    parser=argparse.ArgumentParser();parser.add_argument('--pid',type=int,required=True)
    parser.add_argument('--work',default=str(WORK));parser.add_argument('--out',default=str(OUT))
    parser.add_argument('--strata-out',default=str(ROOT/'work/temporal_component_strata_20261128_v1'))
    parser.add_argument('--label',default='Component weighting')
    args=parser.parse_args();WORK=Path(args.work);OUT=Path(args.out)
    OUT.mkdir(exist_ok=False)
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD];kernel.WaitForSingleObject.restype=wintypes.DWORD
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=kernel.OpenProcess(0x00100000,False,args.pid)
    try:
        protocol=json.loads((WORK/'PROTOCOL.json').read_text('utf8'))
        if not handle:
            assert json.loads((WORK/'RESULTS.json').read_text('utf8'))['complete'],'No live process and no completed results'
        previous=None
        while handle:
            state=kernel.WaitForSingleObject(handle,0)
            if state==0:break
            if state!=258:raise OSError('Unable to inspect training process handle')
            if time.time()>protocol['cutoff_unix']+900:raise TimeoutError('Observer deadline exceeded; training not restarted or killed')
            history=WORK/'history.json'
            stamp=history.stat().st_mtime_ns if history.exists() else 0
            if stamp!=previous:
                run('report_component_comparison.py','--work',str(WORK),'--label',args.label);previous=stamp
            save('STATUS.json',dict(stage='observing_live_training',training_pid=args.pid,updated=time.time()))
            time.sleep(30)
        result=json.loads((WORK/'RESULTS.json').read_text('utf8'))
        assert result['complete'] and result['updates']==5000
        save('STATUS.json',dict(stage='endpoint_checkpoint_audit',updated=time.time()))
        import torch
        audited=[]
        for step in range(1250,5001,250):
            path=WORK/f'step_{step}.pth';ck=torch.load(path,map_location='cpu',weights_only=False)
            assert ck['updates']==step and ck['augmentation_batches']==step
            assert all(float(s['step'])==step for s in ck['optimizer']['state'].values())
            audited.append(dict(step=step,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        assert hashlib.sha256((WORK/'last.pth').read_bytes()).hexdigest()==audited[-1]['sha256']
        assert hashlib.sha256(Path(protocol['source_checkpoint']).read_bytes()).hexdigest()==protocol['source_sha256']
        receipt=json.loads((WORK/'SOURCE_RECEIPT.json').read_text('utf8'))
        assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha for name,sha in receipt.items())
        save('CHECKPOINT_AUDIT.json',dict(passed=True,checkpoints=audited,source_code_unchanged=True,source_checkpoint_unchanged=True))
        run('report_component_comparison.py','--work',str(WORK),'--label',args.label)
        save('STATUS.json',dict(stage='endpoint_strata_replay',updated=time.time()))
        run('audit_event_strata.py','--source',str(WORK),'--out',args.strata_out)
        save('STATUS.json',dict(stage='complete',production_qualified=False,updated=time.time()))
    except Exception:
        save('FAILURE.json',dict(traceback=traceback.format_exc()));save('STATUS.json',dict(stage='failed',updated=time.time()));raise
    finally:
        if handle:kernel.CloseHandle(handle)


if __name__=='__main__':main()
