"""Wait on the live recovery process, then execute finite closeout audits."""
import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_scannet_consistency_duration_20261128_v1'


def main(pid):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
    kernel.WaitForSingleObject.restype=wintypes.DWORD
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=kernel.OpenProcess(0x00100000,False,pid)
    if not handle:raise OSError(ctypes.get_last_error(),'Cannot open recovery process')
    try:
        while True:
            state=kernel.WaitForSingleObject(handle,30000)
            if state==0:break
            if state!=258:raise RuntimeError(f'Process wait failed: {state}')
    finally:kernel.CloseHandle(handle)
    endpoint=json.loads((OUT/'consistent/RESULTS.json').read_text(encoding='utf-8'))
    assert endpoint['complete'] and endpoint['step']==10000
    for phase in ('recover9000','integration','finalize'):
        (OUT/'CLOSEOUT_STATUS.json').write_text(json.dumps(dict(stage=phase,time=time.time())),encoding='utf-8')
        with (OUT/f'closeout_{phase}.stdout.log').open('w') as out,(OUT/f'closeout_{phase}.stderr.log').open('w') as err:
            subprocess.run([sys.executable,str(Path(__file__).with_name('closeout_scannet.py')),phase],
                           cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW,check=True)
    subprocess.run([sys.executable,str(Path(__file__).with_name('report_scannet_consistency_duration.py'))],
                   cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW,check=True)
    (OUT/'CLOSEOUT_STATUS.json').write_text(json.dumps(dict(stage='complete',time=time.time())),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pid',required=True,type=int);args=parser.parse_args()
    try:main(args.pid)
    except Exception as exc:
        (OUT/'CLOSEOUT_FAILURE.json').write_text(json.dumps(dict(error=repr(exc),time=time.time())),encoding='utf-8')
        raise
