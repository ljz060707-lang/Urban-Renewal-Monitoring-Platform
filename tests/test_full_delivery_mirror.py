import hashlib,importlib.util,json
import pytest
from pathlib import Path
from types import SimpleNamespace


def test_same_local_destination_refuses_second_downloader(tmp_path):
    spec=importlib.util.spec_from_file_location('delivery_mirror_lock',Path(__file__).parents[1]/'tools/mirror_full_delivery.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    with m.destination_lock(tmp_path):
        with pytest.raises(OSError):
            with m.destination_lock(tmp_path):pass

def test_verified_mirror_handles_chinese_destination_and_final_receipt(tmp_path,monkeypatch):
    spec=importlib.util.spec_from_file_location('delivery_mirror',Path(__file__).parents[1]/'tools/mirror_full_delivery.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    data=b'actual raster bytes';sha=hashlib.sha256(data).hexdigest()
    receipt=dict(files=[dict(path='products/example.tif',bytes=len(data),sha256=sha)],final_delivery_ready=True,local_transfer_verified=False)
    pipeline=dict(stage='CLOUD_DELIVERY_READY_PENDING_VERIFIED_DOWNLOAD',completed=['audit'])
    def remote(args,**kw):
        cmd=args[-1]
        if 'PIPELINE.json' in cmd:return json.dumps(pipeline)
        if 'DELIVERY.json' in cmd:return json.dumps(receipt)
        if 'nvidia-smi' in cmd:return '0 %, 0 MiB, 35 W'
        return ''
    def copy(args,**kw):Path(args[-1]).write_bytes(data);return SimpleNamespace(returncode=0)
    monkeypatch.setattr(m.subprocess,'check_output',remote);monkeypatch.setattr(m.subprocess,'run',copy)
    local=tmp_path/'完整交付';cfg=tmp_path/'mirror.json';cfg.write_text(json.dumps(dict(local=str(local),host='test',remote='/case/out',key='/not-used'),ensure_ascii=False),encoding='utf-8')
    m.run(cfg)
    final=json.loads((local/'LOCAL_DELIVERY.json').read_text(encoding='utf-8'))
    assert final['local_transfer_verified'] and (local/'products/example.tif').read_bytes()==data
    assert '本地交付校验完成' in (local/'全自动生产进度.html').read_text(encoding='utf-8')
