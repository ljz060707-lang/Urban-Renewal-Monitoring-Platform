"""Public batch isolation, release selection and cross-city metric behavior."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
import yaml
from shapely.geometry import box, mapping

from urban_monitor import production
from urban_monitor.submeter.application_temporal import r4_tracks


def write(path, data):
    path.write_text(yaml.safe_dump(data),encoding='utf-8')
    return path


@pytest.fixture
def batch(tmp_path):
    release=production.read_yaml(production.RELEASE)
    routes={role:dict(checkpoint_sha256=release['modules'][module]['checkpoint_sha256'])
            for role,module in [('roof','recognition'),('facade','facade'),('alignment','alignment')]}
    (tmp_path/'routing.json').write_text(json.dumps(routes))
    write(tmp_path/'inputs.yaml',dict(inputs=dict(epochs=[]),grid=dict(target_lr_grid_template='grid.tif')))
    data=dict(schema_version='URBAN_CITY_BATCH_V1',city_id='city_a',batch_id='run1',
      release_id=release['release_id'],inputs_manifest='inputs.yaml',routing_manifest='routing.json',output_root='products')
    path=write(tmp_path/'batch.yaml',data)
    return path,data


def test_city_adaptation_does_not_leak_into_another_batch(batch):
    path,data=batch;before=production.RELEASE.read_bytes()
    (path.parent/'rule.json').write_text(json.dumps(dict(threshold=5)))
    write(path.parent/'adapt.yaml',dict(city_id='city_a',release_id=data['release_id'],evidence_ref='diagnostic-development-only',aspect_rule_manifest='rule.json'))
    data['adaptation']='adapt.yaml';write(path,data)
    a=production.compile_batch(path)
    del data['adaptation'];data['city_id']='city_b';write(path,data)
    b=production.compile_batch(path)
    assert a['m1_recognition']['aspect_screen']['enabled']
    assert not b['m1_recognition']['aspect_screen']['enabled']
    assert Path(a['output_root']).name=='city_a' and Path(b['output_root']).name=='city_b'
    assert production.RELEASE.read_bytes()==before
    assert b['national_accuracy_qualified'] is False


def test_wrong_city_adaptation_rejected(batch):
    path,data=batch
    write(path.parent/'adapt.yaml',dict(city_id='another_city',release_id=data['release_id'],evidence_ref='case'))
    data['adaptation']='adapt.yaml';write(path,data)
    with pytest.raises(ValueError,match='match city'):production.compile_batch(path)


@pytest.mark.parametrize('mutate', ['release','weight','output_escape','model_override','train'])
def test_retired_or_implicit_override_rejected(batch,mutate):
    path,data=batch
    if mutate=='release':data['release_id']='old'
    if mutate=='weight':
        p=path.parent/'routing.json';d=json.loads(p.read_text());d['roof']['checkpoint_sha256']='a'*64;p.write_text(json.dumps(d))
    if mutate=='output_escape':data['city_id']='../escape'
    if mutate=='model_override':data['model_routing']={'roof':'latest'}
    if mutate=='train':data['execution']={'training_enabled':True}
    write(path,data)
    with pytest.raises(ValueError):production.compile_batch(path)


def test_input_manifest_cannot_smuggle_city_parameters(batch):
    path,_=batch
    write(path.parent/'inputs.yaml',dict(inputs={},grid={},m3_temporal={'threshold':0.1}))
    with pytest.raises(ValueError,match='only inputs/grid'):production.compile_batch(path)


def records(crs='EPSG:32649',offset=0):
    result=[]
    for epoch,date in [('t0','2020-01-01'),('t1','2021-01-01')]:
        for i,x in enumerate([0,30,80]):
            g=box(x+offset,10, x+10+offset,20)
            result.append(dict(observation_id=f'{epoch}_{i}',epoch_id=epoch,actual_date=date,
               geometry=mapping(g),metric_crs=crs,source_payload_sha256=f'{epoch}_{i}',
               source_valid_fraction=1,source_edge_partial_risk=False,source_conflict=False))
    return result


def test_matching_is_city_translation_and_projection_independent(tmp_path):
    epochs=[dict(epoch_id='t0',actual_date='2020-01-01'),dict(epoch_id='t1',actual_date='2021-01-01')]
    a=r4_tracks(records(),epochs,tmp_path/'a',tmp_path/'no_legacy_code')
    b=r4_tracks(records('EPSG:32650',400000),epochs,tmp_path/'b',tmp_path/'no_legacy_code')
    assert [t['observation_ids'] for t in a[0]]==[t['observation_ids'] for t in b[0]]
    assert len(a[0])==3
    assert [(e['score'],e['mutual_best']) for e in a[1]]==[(e['score'],e['mutual_best']) for e in b[1]]
    assert a[3]==b[3]


def test_tracking_rejects_mixed_or_degree_coordinates(tmp_path):
    rows=records();rows[0]['metric_crs']='EPSG:4326'
    with pytest.raises(ValueError,match='metre CRS'):r4_tracks(rows,[],tmp_path,tmp_path)
    rows=records();rows[1]['metric_crs']='EPSG:32650'
    with pytest.raises(ValueError,match='Mixed'):r4_tracks(rows,[],tmp_path,tmp_path)


def test_core_does_not_import_city_cases_or_experiments():
    import ast
    root=production.ROOT/'src/urban_monitor/submeter'
    for path in root.rglob('*.py'):
        tree=ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom):
                assert not (node.module or '').startswith(('xian_r5','research','applications'))
            elif isinstance(node,ast.Import):
                assert not any(n.name.startswith(('xian_r5','research','applications')) for n in node.names)
        assert 'run_xian_r4_tracking_candidate.py' not in path.read_text(encoding='utf-8')


def test_release_matches_current_model_registry():
    from urban_monitor.catalog import load_models
    models={m['model_id']:m for m in load_models()}
    release=production.read_yaml(production.RELEASE)
    for key in ['recognition','facade','alignment']:
        selected=release['modules'][key]
        model=models[selected['model_id']]
        assert model['production_default'] and model['checkpoint_sha256']==selected['checkpoint_sha256']
    assert all(not m['production_default'] for k,m in models.items() if k.startswith(('sn7_','full20_')))
