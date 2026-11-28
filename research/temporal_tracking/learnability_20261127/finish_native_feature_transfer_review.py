"""Continue an existing live pipeline into gated size evaluation and report; no restarts."""
import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path
import ctypes
from ctypes import wintypes
import train_native_feature_transfer as run

m=run.m
OUT=m.ROOT/'work/temporal_native_feature_transfer_review_pipeline_20261128_v1'
PIPE=m.ROOT/'work/temporal_native_feature_transfer_pipeline_20261128_v1'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--coordinator-pid',type=int,required=True);args=parser.parse_args()
    OUT.mkdir(exist_ok=False);run.run.prior.base.safe_json.install(m)
    handle=None
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
    kernel.WaitForSingleObject.restype=wintypes.DWORD
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    try:
        handle=kernel.OpenProcess(0x100000,False,args.coordinator_pid)
        if not handle:raise ctypes.WinError(ctypes.get_last_error())
        command=subprocess.check_output(['powershell.exe','-NoProfile','-Command',f'(Get-CimInstance Win32_Process -Filter "ProcessId = {args.coordinator_pid}").CommandLine'],creationflags=subprocess.CREATE_NO_WINDOW).decode('utf8',errors='replace').strip()
        assert 'launch_native_feature_transfer.py' in command,command
        m.save(OUT/'SOURCE_PROCESS.json',dict(pid=args.coordinator_pid,identity='Held Windows process handle, resistant to PID reuse',command=command))
        while True:
            if (PIPE/'FAILURE.json').exists():raise RuntimeError('Training/replay pipeline failed; no automatic restart')
            if (PIPE/'RESULTS.json').exists():
                r=json.loads((PIPE/'RESULTS.json').read_text('utf8'))
                assert r['complete'] and r['training_and_replays_complete']
                break
            wait=kernel.WaitForSingleObject(handle,0)
            if wait==0xffffffff:raise ctypes.WinError(ctypes.get_last_error())
            live=wait==258
            if not live:
                # The successful coordinator writes its receipt before exit.
                if (PIPE/'RESULTS.json').exists():continue
                raise RuntimeError('Original coordinator exited without completion receipt; no restart')
            state=json.loads((PIPE/'STATUS.json').read_text('utf8'))
            m.status(OUT,'waiting_for_live_training_pipeline',coordinator_pid=args.coordinator_pid,observed_stage=state)
            time.sleep(5)
        audit=json.loads((m.ROOT/'work/temporal_native_feature_transfer_audit_20261128_v1/RESULTS.json').read_text('utf8'))
        assert audit['both_endpoint_replays_exact'] and audit['matched_exposures']
        jobs=[('sizes','audit_native_feature_transfer_sizes.py','temporal_native_feature_transfer_event_sizes_20261128_v1'),('report','report_native_feature_transfer.py','temporal_native_feature_transfer_review_20261128_v1')]
        for label,script,folder in jobs:
            with (OUT/f'{label}.stdout.log').open('w',encoding='utf8') as stdout,(OUT/f'{label}.stderr.log').open('w',encoding='utf8') as stderr:
                child=subprocess.Popen([sys.executable,str(Path(__file__).with_name(script))],cwd=m.ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
                m.status(OUT,'running',job=label,child_pid=child.pid)
                code=child.wait()
                if code:raise RuntimeError(f'{label} failed with exitcode{code}; no automatic restart')
            assert json.loads((m.ROOT/'work'/folder/'RESULTS.json').read_text('utf8'))['complete']
        m.save(OUT/'RESULTS.json',dict(complete=True,endpoint_replay_and_sizes_and_report=True,bandon_full_evaluation=False,production_qualified=False))
        m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise
    finally:
        if handle:kernel.CloseHandle(handle)

if __name__=='__main__':main()
