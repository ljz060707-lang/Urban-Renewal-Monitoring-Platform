import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

spec=importlib.util.spec_from_file_location('worker_upgrade',Path(__file__).parents[1]/'tools/upgrade_visual_workers.py')
upgrade=importlib.util.module_from_spec(spec);spec.loader.exec_module(upgrade)


def setup_upgrade(tmp_path):
    old=tmp_path/'old';new=tmp_path/'new';pins={}
    names=['src/urban_monitor/submeter/visual_review.py','src/untouched.py']
    for name in names:
        for root in [old,new]:
            p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('original')
        pins[name]=upgrade.digest(old/name)
    allowed=['src/urban_monitor/submeter/visual_review.py','src/urban_monitor/submeter/visual_review_queue.py','src/urban_monitor/submeter/visual_workers.py']
    for name in allowed:(new/name).write_text('new '+name)
    model=tmp_path/'model.json';model.write_text('{}')
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(dict(source_root=str(old),source_sha256=pins,visual_receipt=str(model),epochs=[dict(source='unchanged.tif')],threshold=.7)))
    validation=tmp_path/'validation.json';validation.write_text(json.dumps(dict(approved=True,validation_count=1000,workers=4,model_sha=upgrade.digest(model),backend_sha256=upgrade.digest(new/allowed[-1]))))
    pilot=tmp_path/'pilot.json';pilot.write_text(json.dumps(dict(passed=True,count=32,validation_sha256=upgrade.digest(validation),source_sha256={name:upgrade.digest(new/name) for name in sorted(allowed)})))
    return manifest,new,validation,pilot


def test_execution_only_preparation_preserves_original_files(tmp_path):
    args=setup_upgrade(tmp_path);before=args[0].read_bytes()
    cfg,runtime=upgrade.prepare(*args)
    assert args[0].read_bytes()==before
    merged={**cfg,**runtime}
    assert merged['epochs']==cfg['epochs'] and merged['threshold']==cfg['threshold']
    assert merged['visual_workers']==4
    assert set(runtime)=={'source_root','source_sha256','visual_workers','visual_workers_validation','visual_workers_validation_sha256'}


def test_unrelated_source_change_is_not_an_execution_upgrade(tmp_path):
    args=setup_upgrade(tmp_path);(args[1]/'src/untouched.py').write_text('changed')
    with pytest.raises(ValueError,match='Unrelated source'):upgrade.prepare(*args)


def test_pilot_must_bind_actual_production_adapter(tmp_path):
    args=setup_upgrade(tmp_path);(args[1]/'src/urban_monitor/submeter/visual_review_queue.py').write_text('untested')
    with pytest.raises(ValueError,match='Pilot did not test'):upgrade.prepare(*args)


def test_changed_model_rejected(tmp_path):
    args=setup_upgrade(tmp_path);(tmp_path/'model.json').write_text('{"changed":true}')
    with pytest.raises(ValueError,match='Different visual model'):upgrade.prepare(*args)
