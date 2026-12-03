"""Narrow coordinate promotion must retain resolved inputs and reviewed B0."""
import importlib.util,json,sys
from pathlib import Path
import pytest
from urban_monitor.submeter import full_delivery as fd
from test_supplement_migration import populated

# Tools are a namespace package; importing must not rely on caller cwd.
sys.path.insert(0,str(Path(__file__).parents[1]))
spec=importlib.util.spec_from_file_location('coordinate_upgrade',Path(__file__).parents[1]/'tools/prepare_coordinate_recovery.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_promotion_refuses_without_receipt_and_preserves_original_source(tmp_path):
    path,_,_=populated(tmp_path)
    out=tmp_path/'outputs/full_delivery_v6';out.parent.mkdir();(tmp_path/'out').rename(out)
    original=json.loads(path.read_text());original['output']='outputs/full_delivery_v6'
    old_source=tmp_path/'auto_source_v9';(old_source/'src').mkdir(parents=True)
    (old_source/'src/a.py').write_text('original numerical source')
    # prepare uses the single actual full_delivery file as its allowed change.
    name='src/urban_monitor/submeter/full_delivery.py';(old_source/name).parent.mkdir(parents=True)
    (old_source/name).write_text('old coordinate implementation')
    original.update(source_root=str(old_source),source_sha256={'src/a.py':fd.sha(old_source/'src/a.py'),name:fd.sha(old_source/name)})
    old_manifest=tmp_path/'OLD.json';fd.save(old_manifest,original)
    fd.save(out/'LATEST_RUNTIME_UPGRADE.json',dict(new_manifest=str(old_manifest)))
    fd.save(out/'PIPELINE.json',dict(identity=fd.sha(old_manifest),completed=['objects'],stage='RUNNING_object_review'))
    fd.save(out/'REPAIRED_MANIFEST.json',original)
    fd.save(out/'COVERAGE_REPAIR_COMPLETE.json',dict(resolved_manifest_sha256=fd.sha(out/'REPAIRED_MANIFEST.json')))
    (tmp_path/'full_delivery_repair_staged.py').write_text('new coordinate implementation')
    (tmp_path/'migrate_supplement_pixel_coords.py').write_text('independent migration')
    m.prepare(tmp_path)
    assert (old_source/name).read_text()=='old coordinate implementation'
    assert (tmp_path/'auto_source_v10'/name).read_text()=='new coordinate implementation'
    with pytest.raises(FileNotFoundError):m.activate(tmp_path)
    assert json.loads((out/'PIPELINE.json').read_text())['identity']==fd.sha(old_manifest)
