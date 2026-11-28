"""Observe one held Windows process; refresh report, audit only after its exit.

Never restart training. Uses no GPU until the original worker has terminated
successfully and written its completion receipt.
"""
import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'work/temporal_scannet_duration_20261128_v1'
OUT=ROOT/'work/temporal_scannet_duration_observer_20261128_v1'


def write(name,data):
    target=OUT/name; tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2),encoding='utf-8'); os.replace(tmp,target)


def execute(label,script):
    with (OUT/f'{label}.stdout.log').open('a',encoding='utf-8') as stdout,(OUT/f'{label}.stderr.log').open('a',encoding='utf-8') as stderr:
        p=subprocess.Popen([sys.executable,str(Path(__file__).with_name(script)),'--duration'],cwd=ROOT,
                           stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
        write('STATUS.json',dict(stage=label,child_pid=p.pid,time=time.time()))
        code=p.wait()
        if code: raise RuntimeError(f'{label} exit code {code}; no automatic restart')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--pid',type=int,required=True); args=parser.parse_args()
    OUT.mkdir(exist_ok=False)
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]; kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]; kernel.WaitForSingleObject.restype=wintypes.DWORD
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=None
    try:
        handle=kernel.OpenProcess(0x100000,False,args.pid)
        if not handle: raise ctypes.WinError(ctypes.get_last_error())
        command=subprocess.check_output(['powershell.exe','-NoProfile','-Command',f'(Get-CimInstance Win32_Process -Filter "ProcessId = {args.pid}").CommandLine'],creationflags=subprocess.CREATE_NO_WINDOW).decode('utf-8',errors='replace')
        assert 'continue_scannet_second.py' in command
        write('SOURCE_PROCESS.json',dict(pid=args.pid,command=command,identity='held Windows process handle'))
        while True:
            state=kernel.WaitForSingleObject(handle,0)
            if state==0xffffffff: raise ctypes.WinError(ctypes.get_last_error())
            if (RUN/'FAILURE.json').exists(): raise RuntimeError('Training failure receipt exists')
            if state==0: break
            assert state==258
            execute('report','report_scannet_second.py')
            observed=json.loads((RUN/'STATUS.json').read_text(encoding='utf-8'))
            write('STATUS.json',dict(stage='waiting_for_live_training',pid=args.pid,observed=observed,time=time.time()))
            time.sleep(30)
        complete=json.loads((RUN/'COMPLETE.json').read_text(encoding='utf-8'))
        assert complete['complete'] and complete['step']==6000
        execute('endpoint_audit','audit_scannet_second.py')
        audit=json.loads((RUN/'audit/RESULTS.json').read_text(encoding='utf-8'))
        assert audit['complete'] and audit['full_validation_replay_exact']
        execute('final_report','report_scannet_second.py')
        write('RESULTS.json',dict(complete=True,training_complete=True,full_validation_replay_exact=True,
                                checkpoint_sha256=audit['checkpoint_sha256'],production_qualified=False))
        write('STATUS.json',dict(stage='complete',time=time.time()))
    except Exception:
        write('FAILURE.json',dict(traceback=traceback.format_exc(),time=time.time()))
        raise
    finally:
        if handle: kernel.CloseHandle(handle)


if __name__=='__main__':
    main()
