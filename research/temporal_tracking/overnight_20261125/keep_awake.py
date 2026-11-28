"""Temporary execution request for the authorized overnight GPU job; no power-plan edits."""
import ctypes,json,time
from pathlib import Path
from datetime import datetime,timezone,timedelta

WORK=Path(__file__).resolve().parents[3]/'work/temporal_20261125'
END=datetime(2026,11,26,8,30,tzinfo=timezone(timedelta(hours=8))).timestamp()

def main():
    request=ctypes.windll.kernel32.SetThreadExecutionState
    value=request(0x80000001) # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, display may turn off.
    if not value:raise OSError('SetThreadExecutionState failed')
    print('Temporary system-awake request active',time.time(),flush=True)
    try:
        while time.time()<END:
            p=WORK/'SUPERVISOR_STATUS.json'
            try:
                state=json.loads(p.read_text(encoding='utf-8'))
                if state.get('stage')=='delivered' and state.get('status')=='complete':break
            except (OSError,ValueError):pass
            time.sleep(30)
    finally:
        request(0x80000000)
        print('Temporary system-awake request released',time.time(),flush=True)

if __name__=='__main__':main()
