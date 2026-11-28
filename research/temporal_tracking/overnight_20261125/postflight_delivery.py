"""Audit the completed canonical copy and run its selected weights on real RGB.

Run only after the existing supervisor reports delivered/complete. This does not
train, choose a checkpoint, read GT, or change the report's numerical results.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / 'work/temporal_20261125'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def matching(source, destination):
    assert Path(destination).is_file(), str(destination)
    result = digest(source)
    assert digest(destination) == result, str(destination)
    return result


def main():
    supervisor = read(WORK / 'SUPERVISOR_STATUS.json')
    assert supervisor['stage'] == 'delivered' and supervisor['status'] == 'complete'
    archive = Path(supervisor['weights'])
    report = Path(supervisor['report'])
    verification = read(archive / 'DELIVERY_VERIFICATION.json')
    assert verification['status'] == 'verified_research_delivery'
    assert verification['full_gt_support_counts_verified']
    assert verification['completed_run_optimizer_numerics_verified']
    assert verification['bandon_full_validation_encoding_corrected']
    assert verification['gt_selected_four_date_presence_case_verified']
    assert verification['test_images_read'] == 0
    assert digest(report / '\u8bad\u7ec3\u62a5\u544a.html') == verification['report_sha256']
    checked = {}
    for name in ('PROTOCOL.json', 'LABEL_AUDIT.json', 'manifest.json', 'PREPARED.json',
                 'INITIAL_WEIGHTS.json', 'CODE_SNAPSHOT.json', 'initial.pth',
                 'initial_second.pth', 'initial_joint.pth', 'DELIVERY_VERIFICATION.json',
                 'SUPERVISION_DENOMINATOR_AUDIT.json', 'OPTIMIZER_NUMERICS_AUDIT.json'):
        checked[name] = matching(WORK / name, archive / name)
    for destination in archive.iterdir():
        source = WORK / destination.name
        if destination.is_file() and source.is_file() and destination.name not in checked:
            checked[destination.name] = matching(source, destination)
    for name, expected in verification['final_delivery_sources_sha256'].items():
        assert digest(archive / 'scripts' / name) == expected, name
        assert digest(Path(__file__).parent / name) == expected, name
    for name, expected in verification['final_project_source_snapshot_sha256'].items():
        assert digest(archive / 'source_snapshot' / name) == expected, name
        assert digest(ROOT / name) == expected, name
    for folder in ('runs', 'extended'):
        for source in sorted((WORK / folder).rglob('*')):
            if source.is_file() and '__pycache__' not in source.parts:
                relative = source.relative_to(WORK)
                checked[relative.as_posix()] = matching(source, archive / relative)
    for folder in ('bandon_validation_correction', 'bn_recalibration', 'direction_order'):
        for source in sorted((WORK / folder).rglob('*')):
            if source.is_file():
                relative=source.relative_to(WORK / folder)
                checked['diagnostics/'+folder+'/'+relative.as_posix()]=matching(
                    source,archive/'diagnostics'/folder/relative)
    for source in sorted((WORK / 'report').rglob('*')):
        if source.is_file() and source.name != 'POST_DELIVERY_AUDIT.json':
            relative = source.relative_to(WORK / 'report')
            checked['report/' + relative.as_posix()] = matching(source, report / relative)
    handoff = read(report / 'MODEL_HANDOFF.json')
    checkpoint = Path(handoff['archived_checkpoint'])
    assert digest(checkpoint) == handoff['checkpoint_sha256']
    prior = read(WORK / 'baseline_trained_inference_smoke/INFERENCE_RECEIPT.json')
    smoke = WORK / ('selected_archived_inference_' + time.strftime('%H%M%S'))
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'src')
    command = [sys.executable, str(Path(__file__).with_name('predict_pair.py')),
               '--checkpoint', str(checkpoint), '--t1', prior['t1'], '--t2', prior['t2'],
               '--device', 'cpu', '--output', str(smoke)]
    with (WORK / 'selected_archived_inference.log').open('w', encoding='utf-8') as log:
        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    inference = read(smoke / 'INFERENCE_RECEIPT.json')
    assert inference['checkpoint_sha256'] == handoff['checkpoint_sha256']
    assert not inference['ground_truth_read_during_inference']
    assert inference['directional_temporal_order_status']=='unqualified_mixed_source_order'
    arrays = np.load(smoke / 'research_probabilities.npz')
    heads = ('cd', 'new', 'dem', 'stable', 'presence1', 'presence2')
    valid = arrays['valid'].astype(bool)
    assert valid.any() and valid.shape == tuple(inference['shape'][:2])
    for name in heads:
        values = arrays[name][valid]
        assert np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1
    inference_archive = archive / 'selected_archived_inference_smoke'
    shutil.copytree(smoke, inference_archive, dirs_exist_ok=True)
    for destination in (archive / 'FINAL_SUPERVISOR_STATUS.json', report / 'FINAL_SUPERVISOR_STATUS.json'):
        shutil.copy2(WORK / 'SUPERVISOR_STATUS.json', destination)
    receipt = dict(status='canonical_copy_and_selected_inference_verified',
                   checked_files=checked, selected_run=handoff['selected_run'],
                   checkpoint_sha256=handoff['checkpoint_sha256'],
                   inference_archive=str(inference_archive),
                   inference_shape=inference['shape'], finite_probability_heads=list(heads),
                   ground_truth_read_during_inference=False,
                   directional_temporal_order_status='unqualified_mixed_source_order',
                   inference_is_accuracy_evaluation=False,
                   supervisor_completed_before_deadline=supervisor['before_deadline'],
                   completed_at=time.time(), before_deadline=time.time() <= supervisor['deadline'])
    text = json.dumps(receipt, ensure_ascii=False, indent=2)
    for destination in (WORK / 'POST_DELIVERY_AUDIT.json', report / 'POST_DELIVERY_AUDIT.json',
                        archive / 'POST_DELIVERY_AUDIT.json'):
        destination.write_text(text, encoding='utf-8')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'checked_files'}, indent=2))


if __name__ == '__main__':
    if '--wait-for-delivery' in sys.argv:
        while True:
            current=read(WORK/'SUPERVISOR_STATUS.json')
            if current.get('stage')=='delivered' and current.get('status')=='complete':break
            if current.get('status')=='failed':raise RuntimeError('Supervisor failed; postflight not started')
            if time.time()>1795653000:raise TimeoutError('Delivery was not ready by08:30; inspect the same supervisor before any restart')
            time.sleep(3)
    main()
