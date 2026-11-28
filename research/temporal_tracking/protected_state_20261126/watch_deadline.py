"""Independent Windows guard for this worker handle and the authorized cutoff."""
import argparse,ctypes,json,time
from ctypes import wintypes
from datetime import datetime
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--deadline',required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    stop=datetime.fromisoformat(args.deadline).timestamp()
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];k.OpenProcess.restype=wintypes.HANDLE
    k.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD];k.WaitForSingleObject.restype=wintypes.DWORD
    k.TerminateProcess.argtypes=[wintypes.HANDLE,wintypes.UINT];k.TerminateProcess.restype=wintypes.BOOL
    k.CloseHandle.argtypes=[wintypes.HANDLE]
    # A retained process handle cannot target a later process reusing this PID.
    handle=k.OpenProcess(0x100001,False,args.pid)
    if not handle:raise ctypes.WinError(ctypes.get_last_error())
    def record(stage):
        args.output.write_text(json.dumps(dict(stage=stage,pid=args.pid,deadline=args.deadline,updated=time.time())),encoding='utf-8')
    k.SetThreadExecutionState(0x80000001)
    try:
        record('guarding_worker_and_preventing_system_sleep')
        while time.time()<stop:
            if k.WaitForSingleObject(handle,0)==0:
                record('worker_exited_before_deadline');return
            time.sleep(min(30,max(.1,stop-time.time())))
        if k.WaitForSingleObject(handle,0)==258:
            if not k.TerminateProcess(handle,3):raise ctypes.WinError(ctypes.get_last_error())
            record('worker_stopped_at_authorized_cutoff')
        else:record('worker_exited_before_deadline')
    finally:
        k.SetThreadExecutionState(0x80000000);k.CloseHandle(handle)


if __name__=='__main__':main()
