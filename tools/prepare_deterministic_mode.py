"""Prepare/activate the deterministic (no-VLM) review mode for a stopped coordinator.

Never edits earlier sealed sources: creates auto_source_v11 from v10 with exactly two
source changes (full_delivery.py routing/receipt, new auto_review.py), a new pinned
MANIFEST with review_mode='deterministic', and an inherited migration receipt (the
supplement coordinate migration already ran on the same database).
"""
import argparse, json, shutil, sqlite3, time
from pathlib import Path
from urban_monitor.submeter.raster_inference import sha
from urban_monitor.submeter.full_delivery import save
from tools.migrate_supplement_pixel_coords import runner_lock, validate_idle

CHANGED = 'src/urban_monitor/submeter/full_delivery.py'
ADDED = 'src/urban_monitor/submeter/auto_review.py'


def prepare(root, staged):
    root = Path(root).resolve(); staged = Path(staged).resolve(); out = root / 'outputs/full_delivery_v6'
    previous = json.loads((out / 'LATEST_RUNTIME_UPGRADE.json').read_text())
    old_manifest = Path(previous['new_manifest']); old = json.loads(old_manifest.read_text()); old_source = Path(old['source_root'])
    if old_source.name != 'auto_source_v10': raise ValueError('Expected sealed v10 source, got ' + old_source.name)
    source = root / 'auto_source_v11'
    if source.exists(): raise FileExistsError(source)
    for name, expected in old['source_sha256'].items():
        if sha(old_source / name) != expected: raise ValueError('Original source mismatch: ' + name)
    shutil.copytree(old_source, source)
    shutil.copyfile(staged / 'full_delivery.py', source / CHANGED)
    shutil.copyfile(staged / 'auto_review.py', source / ADDED)
    pins = dict(old['source_sha256'])
    for name, expected in pins.items():
        if name != CHANGED and sha(source / name) != expected: raise ValueError('Unrelated source change: ' + name)
    pins[CHANGED] = sha(source / CHANGED); pins[ADDED] = sha(source / ADDED)
    folder = out / 'runtime_upgrades' / time.strftime('%Y%m%dT%H%M%SZ_deterministic', time.gmtime()); folder.mkdir(parents=True)
    for name in ['PIPELINE.json', 'REPAIRED_MANIFEST.json', 'COVERAGE_REPAIR_COMPLETE.json', 'LATEST_RUNTIME_UPGRADE.json']:
        shutil.copyfile(out / name, folder / ('PREVIOUS_' + name))
    shutil.copyfile(old_manifest, folder / 'PREVIOUS_INITIAL_MANIFEST.json')
    cfg = {**old, 'source_root': str(source), 'source_sha256': pins, 'review_mode': 'deterministic'}
    path = folder / 'MANIFEST.json'; save(path, cfg)
    prev_receipt = json.loads(Path(previous['new_manifest']).with_name('MIGRATION.json').read_text())
    save(folder / 'MIGRATION.json', {**prev_receipt, 'status': 'ALREADY_MIGRATED', 'manifest': str(path), 'manifest_sha256': sha(path),
                                     'remaining_zero_support': 0, 'inherited_from': str(Path(previous['new_manifest']).with_name('MIGRATION.json'))})
    save(folder / 'UPGRADE.json', dict(status='PREPARED_PENDING_ACTIVATION', old_manifest=str(old_manifest), new_manifest=str(path),
                                       old_identity=sha(old_manifest), new_identity=sha(path), allowed_source_changes=[CHANGED, ADDED],
                                       reason='DETERMINISTIC_NO_VLM_REVIEW_MODE', source=str(source)))
    save(root / 'DETERMINISTIC_MODE.json', dict(manifest=str(path), source=str(source), folder=str(folder), migration_receipt=str(folder / 'MIGRATION.json')))
    print(json.dumps(dict(manifest=str(path), folder=str(folder))), flush=True)


def activate(root):
    root = Path(root).resolve(); out = root / 'outputs/full_delivery_v6'; plan = json.loads((root / 'DETERMINISTIC_MODE.json').read_text()); folder = Path(plan['folder'])
    path = Path(plan['manifest']); cfg = json.loads(path.read_text()); record = json.loads((folder / 'UPGRADE.json').read_text())
    if sha(path) != record['new_identity']: raise ValueError('Manifest changed')
    for name, digest in cfg['source_sha256'].items():
        if sha(Path(cfg['source_root']) / name) != digest: raise ValueError('Source changed: ' + name)
    with runner_lock(out), sqlite3.connect(out / 'governance.sqlite') as db:
        validate_idle(db, out)
        if db.execute("SELECT count(*) FROM objects WHERE origin='SUPPLEMENT' AND json_extract(meta,'$.stats.pixels')=0").fetchone()[0]: raise ValueError('Unrepaired supplement rows')
        state = json.loads((out / 'PIPELINE.json').read_text())
        if state['identity'] != record['old_identity']: raise ValueError('Different coordinator state')
        resolved = json.loads((out / 'REPAIRED_MANIFEST.json').read_text())
        resolved.update(source_root=cfg['source_root'], source_sha256=cfg['source_sha256'], review_mode='deterministic')
        save(out / 'REPAIRED_MANIFEST.json', resolved)
        proof = json.loads((out / 'COVERAGE_REPAIR_COMPLETE.json').read_text()); proof.update(resolved_manifest_sha256=sha(out / 'REPAIRED_MANIFEST.json'), runtime_upgrade=str(folder / 'UPGRADE.json')); save(out / 'COVERAGE_REPAIR_COMPLETE.json', proof)
        state.update(identity=sha(path), resolved_manifest_sha256=proof['resolved_manifest_sha256'], runtime_upgrade=str(folder / 'UPGRADE.json'),
                     stage='STOPPED_READY_DETERMINISTIC_MODE', detail='Deterministic review mode activated; supervised start pending', final_delivery_ready=False)
        state.pop('pid', None); state.pop('child_pid', None); save(out / 'PIPELINE.json', state)
        record.update(status='READY_DETERMINISTIC_MODE', finished=time.time()); save(folder / 'UPGRADE.json', record); save(out / 'LATEST_RUNTIME_UPGRADE.json', record)
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', required=True); p.add_argument('--action', choices=['prepare', 'activate'], required=True); p.add_argument('--staged'); a = p.parse_args()
    prepare(a.root, a.staged) if a.action == 'prepare' else activate(a.root)
