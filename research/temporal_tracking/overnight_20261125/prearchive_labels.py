# -*- coding: utf-8 -*-
"""Copy immutable corrected GT labels ahead of the final delivery critical path."""
from pathlib import Path
import hashlib,json,shutil,time

ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'work/temporal_20261125'
ARCHIVE=Path('F:/亚米遥感系统/05_训练记录与模型/按模块管理/06_变化识别/TEMPORAL_20261125_OVERNIGHT')


def main():
    source=WORK/'bandon_validation_correction/labels'
    destination=ARCHIVE/'diagnostics/bandon_validation_correction/labels'
    files=sorted(source.glob('*.npz'));assert len(files)==3232
    destination.mkdir(parents=True,exist_ok=True)
    hashes={}
    for path in files:
        target=destination/path.name
        shutil.copy2(path,target)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
        hashes[path.name]=digest
    receipt=dict(status='prearchived_corrected_label_cache_verified',created=time.time(),
        files=len(files),source=str(source),destination=str(destination),files_sha256=hashes,
        scope='Static GT cache only; does not mark model evaluation or delivery complete')
    payload=json.dumps(receipt,ensure_ascii=False,indent=2)
    for path in (WORK/'PREARCHIVE_BANDON_LABELS.json',ARCHIVE/'PREARCHIVE_BANDON_LABELS.json'):
        path.write_text(payload,encoding='utf-8')
    print('prearchived_and_hash_verified',len(files))


if __name__=='__main__':main()
