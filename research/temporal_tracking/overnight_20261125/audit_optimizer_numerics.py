"""Read completed checkpoints to distinguish iterations from actual updates."""
from pathlib import Path
import hashlib
import json
import math
import time

import torch

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / 'work/temporal_20261125'


def audit():
    torch.set_num_threads(2)
    folders = [(name, WORK / 'runs' / name)
               for name in ('baseline', 'factorized', 'factorized_scan')]
    if (WORK / 'extended/EXTENSION_DONE.json').exists():
        protocol = json.loads((WORK / 'extended/EXTENSION_PROTOCOL.json').read_text(encoding='utf-8'))
        name = protocol['variant']
        folders.append(('extended_' + name, WORK / 'extended/runs' / name))
    results = []
    for name, folder in folders:
        status = json.loads((folder / 'RUN_STATUS.json').read_text(encoding='utf-8'))
        assert status['status'] == 'trained', name
        last = torch.load(folder / 'last.pth', map_location='cpu')
        steps = sorted(set(int(state['step']) for state in last['optimizer']['state'].values()
                           if 'step' in state))
        assert len(steps) == 1 and 0 < steps[0] <= last['step'], (name, steps)
        assert all(bool(torch.isfinite(t).all()) for t in last['model'].values()), name
        assert all(math.isfinite(row['train']['loss']) for row in last['history']), name
        best_bytes = (folder / 'best.pth').read_bytes()
        import io
        best = torch.load(io.BytesIO(best_bytes), map_location='cpu')
        assert all(bool(torch.isfinite(t).all()) for t in best['model'].values()), name
        results.append(dict(run=name, iterations=last['step'],
                            actual_optimizer_updates=steps[0],
                            amp_skipped_iterations=last['step'] - steps[0],
                            all_initialized_optimizer_parameters_share_update_count=True,
                            nonfinite_gradient_norm_rounds=[r['epoch'] for r in last['history']
                                if not math.isfinite(r['train']['gradient_norm'])],
                            best_and_last_model_tensors_finite=True,
                            all_round_training_losses_finite=True,
                            selected_checkpoint_sha256=hashlib.sha256(best_bytes).hexdigest(),
                            scope='Completed run optimizer state; not the selected checkpoint update count'))
        del last, best, best_bytes
    receipt = dict(status='verified_completed_run_numerics', created=time.time(), runs=results,
                   interpretation='GradScaler skips nonfinite-gradient steps; clip norms are measured before clipping. This is numerical QA, not accuracy evidence.')
    (WORK / 'OPTIMIZER_NUMERICS_AUDIT.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    return receipt


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
