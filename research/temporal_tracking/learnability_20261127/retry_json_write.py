"""Bounded retry for Windows sharing violations during atomic JSON replacement."""
import json
import os
from pathlib import Path
import time
import uuid


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+str(os.getpid())+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
    try:
        for attempt in range(40):
            try:
                os.replace(temporary,path)
                return
            except PermissionError as error:
                if getattr(error,'winerror',None) not in (5,32,33) or attempt==39:raise
                time.sleep(.1)
    finally:
        if temporary.exists():temporary.unlink()


def install(module):
    assert module.status.__globals__ is module.save.__globals__
    module.save=save


def check(folder):
    from unittest.mock import patch
    folder=Path(folder);folder.mkdir(exist_ok=True);path=folder/'retry_test.json'
    save(path,dict(value='original'));replace=os.replace;calls=[]
    def locked_then_open(src,dst):
        calls.append(1)
        if len(calls)<=2:
            assert json.loads(path.read_text('utf8'))==dict(value='original')
            error=PermissionError('Simulated Windows sharing violation');error.winerror=32;raise error
        return replace(src,dst)
    with patch.object(os,'replace',side_effect=locked_then_open):save(path,dict(value='replacement'))
    assert len(calls)==3 and json.loads(path.read_text('utf8'))==dict(value='replacement')
    assert not list(folder.glob('retry_test.json.*.tmp'))
    return dict(passed=True,simulated_sharing_failures=2,atomic_original_preserved_during_retry=True)
