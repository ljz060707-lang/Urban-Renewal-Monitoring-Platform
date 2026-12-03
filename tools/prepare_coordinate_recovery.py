"""Prepare/activate a stopped coordinator's narrowly scoped coordinate repair.

Never edits v9. Activation requires the migration receipt and zero bad rows.
"""
import argparse,json,shutil,sqlite3,time
from pathlib import Path
from urban_monitor.submeter.raster_inference import sha
from urban_monitor.submeter.full_delivery import save
from tools.migrate_supplement_pixel_coords import runner_lock,validate_idle


def prepare(root):
    root=Path(root).resolve();out=root/'outputs/full_delivery_v6'
    previous=json.loads((out/'LATEST_RUNTIME_UPGRADE.json').read_text())
    old_manifest=Path(previous['new_manifest']);old=json.loads(old_manifest.read_text());old_source=Path(old['source_root'])
    if old_source.name!='auto_source_v9':raise ValueError('Expected sealed v9 source')
    source=root/'auto_source_v10'
    if source.exists():raise FileExistsError(source)
    shutil.copytree(old_source,source)
    changed='src/urban_monitor/submeter/full_delivery.py'
    shutil.copyfile(root/'full_delivery_repair_staged.py',source/changed)
    (source/'tools').mkdir(exist_ok=True)
    shutil.copyfile(root/'migrate_supplement_pixel_coords.py',source/'tools/migrate_supplement_pixel_coords.py')
    pins=dict(old['source_sha256'])
    for name,expected in pins.items():
        if sha(old_source/name)!=expected:raise ValueError('Original source mismatch: '+name)
        if name!=changed and sha(source/name)!=expected:raise ValueError('Unrelated source change: '+name)
    pins[changed]=sha(source/changed)
    folder=out/'runtime_upgrades'/time.strftime('%Y%m%dT%H%M%SZ_coordinate',time.gmtime());folder.mkdir(parents=True)
    for name in ['PIPELINE.json','REPAIRED_MANIFEST.json','COVERAGE_REPAIR_COMPLETE.json','LATEST_RUNTIME_UPGRADE.json']:
        shutil.copyfile(out/name,folder/('PREVIOUS_'+name))
    shutil.copyfile(old_manifest,folder/'PREVIOUS_INITIAL_MANIFEST.json')
    cfg={**old,'source_root':str(source),'source_sha256':pins};path=folder/'MANIFEST.json';save(path,cfg)
    save(folder/'UPGRADE.json',dict(status='PREPARED_PENDING_MIGRATION',old_manifest=str(old_manifest),new_manifest=str(path),old_identity=sha(old_manifest),new_identity=sha(path),allowed_source_changes=[changed],migration_script_sha256=sha(root/'migrate_supplement_pixel_coords.py'),reason='SUPPLEMENT_PIXEL_COORDINATE_CONTRACT',source=str(source)))
    save(root/'COORDINATE_RECOVERY.json',dict(manifest=str(path),source=str(source),folder=str(folder),migration_receipt=str(folder/'MIGRATION.json')))
    print(json.dumps(dict(manifest=str(path),folder=str(folder))),flush=True)


def activate(root):
    root=Path(root).resolve();out=root/'outputs/full_delivery_v6';plan=json.loads((root/'COORDINATE_RECOVERY.json').read_text());folder=Path(plan['folder'])
    receipt=json.loads(Path(plan['migration_receipt']).read_text())
    if receipt['status'] not in ['MIGRATED','ALREADY_MIGRATED'] or receipt.get('remaining_zero_support',0)!=0:raise ValueError('Migration incomplete')
    path=Path(plan['manifest']);cfg=json.loads(path.read_text());record=json.loads((folder/'UPGRADE.json').read_text())
    if sha(path)!=record['new_identity'] or receipt['manifest_sha256']!=sha(path):raise ValueError('Manifest changed')
    for name,digest in cfg['source_sha256'].items():
        if sha(Path(cfg['source_root'])/name)!=digest:raise ValueError('Source changed: '+name)
    with runner_lock(out),sqlite3.connect(out/'governance.sqlite') as db:
        validate_idle(db,out)
        if db.execute("SELECT count(*) FROM objects WHERE origin='SUPPLEMENT' AND json_extract(meta,'$.stats.pixels')=0").fetchone()[0]:raise ValueError('Unrepaired supplement rows')
        state=json.loads((out/'PIPELINE.json').read_text())
        if state['identity']!=record['old_identity']:raise ValueError('Different coordinator state')
        resolved=json.loads((out/'REPAIRED_MANIFEST.json').read_text())
        resolved.update(source_root=cfg['source_root'],source_sha256=cfg['source_sha256'])
        save(out/'REPAIRED_MANIFEST.json',resolved)
        proof=json.loads((out/'COVERAGE_REPAIR_COMPLETE.json').read_text());proof.update(resolved_manifest_sha256=sha(out/'REPAIRED_MANIFEST.json'),runtime_upgrade=str(folder/'UPGRADE.json'));save(out/'COVERAGE_REPAIR_COMPLETE.json',proof)
        state.update(identity=sha(path),resolved_manifest_sha256=proof['resolved_manifest_sha256'],runtime_upgrade=str(folder/'UPGRADE.json'),stage='STOPPED_READY_AFTER_COORDINATE_REPAIR',detail='Migration passed; supervised restart pending',final_delivery_ready=False)
        state.pop('pid',None);state.pop('child_pid',None);save(out/'PIPELINE.json',state)
        record.update(status='READY_COORDINATE_REPAIR',finished=time.time(),migration_sha256=sha(plan['migration_receipt']),b0_sha256=receipt['b0_sha256']);save(folder/'UPGRADE.json',record);save(out/'LATEST_RUNTIME_UPGRADE.json',record)
    print(json.dumps(record),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--action',choices=['prepare','activate'],required=True);a=p.parse_args();globals()[a.action](a.root)
