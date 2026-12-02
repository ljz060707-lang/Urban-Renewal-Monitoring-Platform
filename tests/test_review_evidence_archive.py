import importlib.util,json
from pathlib import Path
import pytest

def module():
    spec=importlib.util.spec_from_file_location('review_archive',Path(__file__).parents[1]/'tools/archive_review_evidence.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def test_only_acknowledged_unchanged_evidence_is_removed(tmp_path):
    m=module();folder=tmp_path/'visual_evidence/object';folder.mkdir(parents=True)
    jpg=folder/'case.jpg';jpg.write_bytes(b'image');rec=folder/'case.json';rec.write_text('{}')
    source=tmp_path/'original.tif';source.write_bytes(b'original')
    pack=m.run(tmp_path,'pack');assert jpg.exists() and rec.exists()
    with pytest.raises(ValueError):m.run(tmp_path,'ack','wrong')
    jpg.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):m.run(tmp_path,'ack',pack['id'])
    assert jpg.exists() and source.exists()
    jpg.write_bytes(b'image');m.run(tmp_path,'ack',pack['id'])
    assert source.read_bytes()==b'original' and not jpg.exists() and not rec.exists()
    ledger=json.loads((tmp_path/'ARCHIVED_FILES.json').read_text())
    assert {r['path'] for r in ledger}=={'visual_evidence/object/case.jpg','visual_evidence/object/case.json'}
