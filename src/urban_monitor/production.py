"""One city-independent entry: release + explicit city batch -> sealed products.

No experiment discovery, latest-weight fallback, or global city overrides.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / 'configs/system/release.yaml'


def read_yaml(path):
    value = yaml.safe_load(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(value, dict):
        raise ValueError(f'Expected mapping: {path}')
    return value


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def resolve_path(value, base):
    path = Path(value)
    return (path if path.is_absolute() else base/path).resolve()


def identifier(value):
    if not isinstance(value,str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,100}',value):
        raise ValueError('Invalid city/batch identifier')
    return value


def compile_batch(batch_path):
    """Resolve a fresh configuration; never mutate release or another batch.

    Inputs are explicit files, each relative path is resolved against its owner.
    Returned receipt binds every configuration used to compile the batch.
    """
    path = Path(batch_path).resolve()
    batch, release = read_yaml(path), read_yaml(RELEASE)
    allowed = {'schema_version','city_id','batch_id','release_id','inputs_manifest',
               'routing_manifest','output_root','adaptation','execution','evidence_role'}
    if set(batch)-allowed:
        raise ValueError('Unsupported batch keys: '+str(sorted(set(batch)-allowed)))
    if batch.get('schema_version') != 'URBAN_CITY_BATCH_V1':
        raise ValueError('Expected URBAN_CITY_BATCH_V1')
    if batch.get('release_id') != release['release_id']:
        raise ValueError('Release mismatch; no automatic fallback')
    city, run = identifier(batch['city_id']), identifier(batch['batch_id'])
    inputs_path = resolve_path(batch['inputs_manifest'],path.parent)
    inputs = read_yaml(inputs_path)
    if set(inputs)-{'inputs','grid'}:
        raise ValueError('Input manifest may contain only inputs/grid; city parameters belong in adaptation')
    if 'inputs' not in inputs or 'grid' not in inputs:
        raise ValueError('Input manifest requires inputs and grid')
    cfg = deepcopy(release['application'])
    cfg.update(deepcopy(inputs))
    cfg.update(project_id=city,run_name=run)
    cfg['output_root'] = str(resolve_path(batch['output_root'],path.parent)/city)
    cfg['execution']['code_snapshot'] = str(ROOT)
    cfg['m3_temporal']['class_dictionary_path'] = str(ROOT/'configs/system/classes.json')
    limits=batch.get('execution',{})
    if set(limits)-{'max_wallclock_seconds','max_input_pixels'}:
        raise ValueError('Only explicit batch resource limits may override execution')
    for key,value in limits.items():
        if type(value) is not int or value<=0:
            raise ValueError('Resource limits must be positive integers')
    cfg['execution'].update(limits)
    route_path = resolve_path(batch['routing_manifest'],path.parent)
    routes = json.loads(route_path.read_text(encoding='utf-8-sig'))
    for role, module in [('roof','recognition'),('facade','facade'),('alignment','alignment')]:
        if routes[role]['checkpoint_sha256'] != release['modules'][module]['checkpoint_sha256']:
            raise ValueError(f'Retired/unselected checkpoint for {role}; release change required')
    cfg['model_routing']['routing_manifest'] = str(route_path)
    # Supported paths inside the existing spatial input contract.
    keys={'hr_image','hr_building_tif','source_valid_mask','source_registry_ref','date_source_map',
          'lr_image','lr_valid_mask','lr_building_tif','camera_geometry_ref','dsm_or_height_ref',
          'roof_plane_ref','source_registry','target_lr_grid_template'}
    def paths(value):
        if isinstance(value,dict):
            for k,v in value.items():
                if k in keys and v:
                    value[k] = str(resolve_path(v,inputs_path.parent))
                else:
                    paths(v)
        elif isinstance(value,list):
            for v in value: paths(v)
    paths(cfg['inputs']); paths(cfg['grid'])
    configs={str(path):file_hash(path),str(RELEASE):file_hash(RELEASE),
             str(inputs_path):file_hash(inputs_path),str(route_path):file_hash(route_path)}
    if batch.get('adaptation'):
        adapt_path=resolve_path(batch['adaptation'],path.parent)
        adapt=read_yaml(adapt_path)
        if set(adapt)-{'city_id','release_id','evidence_ref','aspect_rule_manifest'}:
            raise ValueError('Unsupported adaptation; model/temporal thresholds require a new reviewed release')
        if adapt.get('city_id')!=city or adapt.get('release_id')!=release['release_id'] or not adapt.get('evidence_ref'):
            raise ValueError('Adaptation must match city/release and cite evidence')
        if adapt.get('aspect_rule_manifest'):
            rule_path=resolve_path(adapt['aspect_rule_manifest'],adapt_path.parent)
            rule=json.loads(rule_path.read_text(encoding='utf-8-sig'))
            if not isinstance(rule.get('threshold'),(int,float)) or not 1<rule['threshold']<1e6:
                raise ValueError('Invalid aspect diagnostic threshold')
            cfg['m1_recognition']['aspect_screen'].update(enabled=True,rule_manifest=str(rule_path))
            configs[str(rule_path)]=file_hash(rule_path)
        configs[str(adapt_path)]=file_hash(adapt_path)
    if 'evidence_role' in batch:
        if batch['evidence_role']!='SYNTHETIC_FIXTURE':
            raise ValueError('evidence_role override only permits SYNTHETIC_FIXTURE')
        cfg['evidence_role']=batch['evidence_role']
    cfg['system_release_id']=release['release_id']
    cfg['city_id']=city
    cfg['batch_config_sha256']=configs
    cfg['national_accuracy_qualified']=False
    return cfg


def execute(action, batch_path):
    from .submeter import application
    cfg=compile_batch(batch_path)
    # A temporary resolved config is copied into the sealed output by the engine.
    # Compiling/validating does not create a city output or read training data.
    with tempfile.TemporaryDirectory(prefix='urban-batch-') as temp:
        path=Path(temp)/'resolved.yaml'
        path.write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False),encoding='utf-8')
        if action=='validate':
            _, pins, _=application.validate(path)
            return dict(valid=True,release_id=cfg['system_release_id'],city_id=cfg['city_id'],
                        inputs=len(pins),configuration_sha256=cfg['batch_config_sha256'],
                        product_level='research_candidate',national_accuracy_qualified=False)
        if action=='plan':
            return dict(application.plan(path),city_id=cfg['city_id'],release_id=cfg['system_release_id'],
                        output=str(Path(cfg['output_root'])/cfg['run_name']),
                        configuration_sha256=cfg['batch_config_sha256'])
        if action not in ('run','resume'):
            raise ValueError(action)
        application.run_application(path,resume=action=='resume')
        return dict(output=str(Path(cfg['output_root'])/cfg['run_name']),release_id=cfg['system_release_id'])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['status','validate','plan','run','resume','full-plan','full-run','full-status'])
    p.add_argument('--batch',type=Path)
    p.add_argument('--manifest',type=Path)
    args=p.parse_args(argv)
    if args.action.startswith('full-'):
        if not args.manifest:p.error('--manifest required for full-area delivery')
        cfg=json.loads(args.manifest.read_text(encoding='utf-8-sig'))
        if args.action=='full-run':
            from .submeter.full_orchestrator import run
            run(args.manifest)
            return 0
        if args.action=='full-status':
            path=Path(cfg['root'])/cfg['output']/'PIPELINE.json'
            result=json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else dict(stage='NOT_STARTED',final_delivery_ready=False)
        else:
            from .submeter.review_backend import review_mode, api_settings, REVIEW_STAGES
            mode = review_mode(cfg)
            result=dict(entry='system full-run',output=str(Path(cfg['root'])/cfg['output']),
                        epochs=[e['label'] for e in cfg['epochs']],
                        stages=['real_pixel_coverage_repair_if_configured','input_hashes','whole_area_omission_scan','facade_subtraction','object_visual_review','local_geometry_reinference','geometry_visual_review','V2_application','ground_residual_audit','R4_tracking','split_merge_groups','event_visual_review','missing_epoch_recovery','raster_vector_area_export','delivery_audit','verified_local_mirror'],
                        review_mode=mode, visual_review_required=mode!='deterministic',
                        local_visual_weights_required=mode=='local',retired_model_fallback=False)
            if cfg.get('execution_location') == 'local':
                result['stages'].remove('verified_local_mirror')
            if mode == 'api':
                result['review_api'] = api_settings(cfg)
                result['api_review_stages'] = list(REVIEW_STAGES)
                result['facade_residual_cleanup'] = cfg.get('facade_residual_cleanup', 'off')
            if mode == 'deterministic':
                result['stages'] = [s.replace('_visual_review','_deterministic_review') for s in result['stages']]
    elif args.action=='status':
        from .submeter.review_backend import production_defaults
        result=read_yaml(RELEASE)
        result['full_area_defaults'] = production_defaults()
    else:
        if not args.batch: p.error('--batch required')
        result=execute(args.action,args.batch)
    print(json.dumps(result,ensure_ascii=False,indent=2,default=str))
    return 0
