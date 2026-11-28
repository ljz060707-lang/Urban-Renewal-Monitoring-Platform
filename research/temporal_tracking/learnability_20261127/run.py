"""Bounded probability audit and source-specific learnability experiments."""
from pathlib import Path
import argparse, collections, copy, hashlib, html, importlib.util, json, os
import random, re, shutil, sys, time, traceback
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'src'))
spec = importlib.util.spec_from_file_location('direction_parent', ROOT/'research/temporal_tracking/direction_adapter_20261127/train.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
b, e = a.b, a.e
SEED = 20261128
EDGES = np.linspace(-40, 40, 2049)
DECODER = ('bottleneck', 'dec4', 'dec3', 'dec2', 'dec1', 'full')


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def status(work, stage, **details):
    save(work/'STATUS.json', dict(stage=stage, pid=os.getpid(), updated=time.time(), **details))
    body = '<meta charset="utf-8"><meta http-equiv="refresh" content="30"><h1>时序可学习性诊断与专项短训</h1>'
    body += '<p>先检查概率，再比较新方向头和可训练解码器。训练拟合不代表泛化；当前不会晋升生产模型。</p>'
    body += '<pre>'+html.escape(json.dumps(dict(stage=stage, **details), ensure_ascii=False, indent=2))+'</pre>'
    body += '<p>结果：PROBABILITY_BASELINE.json；各来源/分组 history.json、RESULTS.json。没有 Test/Holdout 评估。</p>'
    for source in ('second', 'sn7'):
        for arm in ('head', 'decoder'):
            path = work/source/arm/'history.json'
            if path.exists():
                h = json.loads(path.read_text('utf-8'))
                body += '<h2>'+source+' / '+arm+'</h2><pre>'+html.escape(json.dumps(h[-1], ensure_ascii=False, indent=2))+'</pre>'
    (work/'report').mkdir(exist_ok=True)
    (work/'report/训练进度.html').write_text(body, encoding='utf-8')


def histogram(logits, target, valid):
    x = np.asarray(logits)[valid]
    y = np.asarray(target)[valid] > 0
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite diagnostic logits')
    x = np.clip(x, EDGES[0], np.nextafter(EDGES[-1], -np.inf))
    return np.stack([np.histogram(x[y], EDGES)[0], np.histogram(x[~y], EDGES)[0]])


def summarize(h):
    pos, neg = h
    tp = pos[::-1].cumsum(); fp = neg[::-1].cumsum()
    positives = int(pos.sum()); negatives = int(neg.sum())
    recall = tp/max(positives, 1); precision = tp/np.maximum(tp+fp, 1)
    ap = float(np.sum(np.diff(np.r_[0., recall])*precision)) if positives else None
    idx = len(pos)//2
    t, f = int(pos[idx:].sum()), int(neg[idx:].sum())
    fixed = dict(tp=t, fp=f, fn=positives-t, precision=t/max(t+f, 1), recall=t/max(positives, 1),
                 f1=2*t/max(t+f+positives, 1))
    return dict(positive_pixels=positives, negative_pixels=negatives, threshold_05=fixed,
                histogram_ap=ap, ap_note='approximate; 2048 clipped logit bins; not independent object AP',
                diagnostic_recall_at_fpr={str(q):float(recall[fp/max(negatives, 1)<=q].max(initial=0)) for q in (1e-5, 1e-4, 1e-3)},
                threshold_note='validation PR envelope is descriptive, not a selected deployment threshold')


def load_parent():
    model = a.c.original_load()
    payload = torch.load(a.PARENT, map_location='cpu', weights_only=False)
    model.load_state_dict({k[8:]:v for k, v in payload['model'].items() if k.startswith('student.')}, strict=True)
    del payload
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model.cuda()


class DirectionModel(nn.Module):
    """Fresh identical heads; optional private decoder, original student untouched."""
    def __init__(self, student, arm):
        super().__init__()
        self.student = student
        for p in student.parameters():
            p.requires_grad = False
        self.decoder = nn.ModuleDict({k:copy.deepcopy(getattr(student.base, k)) for k in DECODER}) if arm == 'decoder' else None
        if self.decoder is not None:
            for p in self.decoder.parameters():
                p.requires_grad = True
        # Fixed fork prevents deepcopy/arm differences from changing head init.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            self.head = nn.Conv2d(32, 2, 1)
            nn.init.normal_(self.head.weight, std=.01)
            nn.init.zeros_(self.head.bias)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        # Disable dropout and BN drift for the controlled fitting diagnostic.
        self.student.eval()
        if self.decoder is not None:
            self.decoder.eval()
        return self

    def forward(self, first, second):
        with torch.no_grad():
            mean = first.new_tensor([.485, .456, .406])[None, :, None, None]
            std = first.new_tensor([.229, .224, .225])[None, :, None, None]
            m = self.student.base
            f = m._fuse(m._encode((first-mean)/std), m._encode((second-mean)/std))
        layers = self.decoder if self.decoder is not None else {k:getattr(m, k) for k in DECODER}
        with torch.set_grad_enabled(self.decoder is not None and torch.is_grad_enabled()):
            x = layers['bottleneck'](f[4])
            for name, level in [('dec4', 3), ('dec3', 2), ('dec2', 1), ('dec1', 0)]:
                x = layers[name](x, f[level])
            x = layers['full'](x)
            x = F.interpolate(x, size=first.shape[-2:], mode='bilinear', align_corners=False)
        logits = self.head(x).float()
        return dict(new=logits[:, 0], dem=logits[:, 1])


def fixed_crop(row, target):
    arrays = b.load_arrays(row)
    h, w = arrays['cd'].shape
    valid = (arrays['valid'] > 0) & (arrays['dv'] > 0)
    if target in ('new', 'dem'):
        yy, xx = np.where(valid & (arrays[target] > 0))
    elif target == 'stable':
        yy, xx = np.where((arrays['sv'] > 0) & (arrays['stable'] > 0))
    else:
        yy, xx = np.where(valid & (arrays['new'] == 0) & (arrays['dem'] == 0))
    if not len(yy):
        return None
    rng = random.Random(SEED+int(hashlib.sha256(row['id'].encode()).hexdigest()[:8], 16))
    j = rng.randrange(len(yy))
    y = max(0, min(int(yy[j])-128, h-256)); x = max(0, min(int(xx[j])-128, w-256))
    arrays = {k:v[y:y+256, x:x+256] for k, v in arrays.items()}
    if arrays['cd'].shape != (256, 256):
        return None
    return e.recovery.slim_tensors(arrays, row), dict(id=row['id'], dataset=row['dataset'], split=row['split'],
        target=target, y=y, x=x, cache=row['cache'], cache_sha256=b.digest(row['cache']),
        human_reviewed=False, acquisition_precision='source month for SN7; no invented exact acquisition date')


def select_training(rows, source):
    group = sorted([r for r in rows if r['split']=='train' and r['dataset']==source],
                   key=lambda r:hashlib.sha256((str(SEED)+r['id']).encode()).hexdigest())
    samples, receipts, used = [], [], set()
    targets = ['new', 'dem', 'stable' if source=='sn7' else 'ordinary', 'ordinary']
    for target in targets:
        added = 0
        for row in group:
            if row['id'] in used:
                continue
            if target != 'ordinary' and row.get('target_counts', {}).get(target, 0) == 0:
                continue
            item = fixed_crop(row, target)
            if item is None:
                continue
            sample, receipt = item
            samples.append(sample); receipts.append(receipt); used.add(row['id']); added += 1
            if added == 8:
                break
        if added != 8:
            raise ValueError('Insufficient real valid support: '+source+'/'+target)
    return samples, receipts


@torch.no_grad()
def evaluate(model, loader, work, label, retain_hist=False):
    model.eval(); hist = collections.defaultdict(lambda:np.zeros((2, 2048), dtype=np.int64))
    batches = 0
    for batch in loader:
        data = b.to_device(batch)
        with torch.autocast('cuda'):
            out = model(data['a'], data['b'])
        mask = ((data['valid'] > 0) & (data['dv'] > 0)).cpu().numpy()
        for task in ('new', 'dem'):
            logits = out[task].float().cpu().numpy(); target = data[task].cpu().numpy()
            for j, source in enumerate(batch['dataset']):
                h = histogram(logits[j], target[j], mask[j])
                hist[source+'/'+task] += h
                if source == 'sn7':
                    aoi = re.fullmatch(r'(.+)_(\d{4}_\d{2})_(\d{4}_\d{2})_(\d+)_(\d+)', batch['id'][j])[1]
                    hist['aoi/'+aoi+'/'+task] += h
        batches += 1
        if batches % 32 == 0:
            status(work, 'evaluating', evaluation=label, batches=batches)
    result = {key:summarize(value) for key, value in hist.items()}
    if retain_hist:
        save(work/(label+'_HISTOGRAM.json'), dict(logit_edges=EDGES.tolist(), counts={k:v.tolist() for k,v in hist.items()}))
    return result


def objective(out, data):
    valid = (data['valid'] > 0) & (data['dv'] > 0)
    supervised = sum(b.old.binary_loss(out[k], data[k], valid) for k in ('new', 'dem'))
    balanced = sum(e.balanced_bce(out[k], data[k], valid) for k in ('new', 'dem'))/2
    exclusive = (out['new'].sigmoid()*out['dem'].sigmoid()*valid).sum()/valid.sum().clamp_min(1)
    return supervised+.5*balanced+.1*exclusive


def train(work, source, arm, samples, val_loader, steps):
    folder = work/source/arm
    folder.mkdir(parents=True)
    b.old.seed_all(SEED)
    model = DirectionModel(load_parent(), arm).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(init_scale=512.)
    train_loader = DataLoader(samples, batch_size=2, shuffle=False, num_workers=0)
    history = []
    order = []; rng = random.Random(SEED)
    while len(order) < steps*2:
        chunk = list(range(len(samples))); rng.shuffle(chunk); order.extend(chunk)
    initial_student_hash = tensor_digest(model.student)
    save(folder/'PROTOCOL.json', dict(source=source, arm=arm, seed=SEED, steps=steps, batch=2, lr=3e-4,
        parent_sha256=a.PARENT_SHA, trainable_parameters=sum(p.numel() for p in params),
        head_init='fresh identical normal(.01), zero bias; not residual', loss='BCE+Dice+.5 balanced BCE+.1 exclusivity',
        augmentation=False, dropout=False, bn_running_updates=False, train_windows=len(samples),
        learning_scope='direction only; stable/presence not claimed improved', promotion_allowed=False))
    retries = 0
    for step in range(steps+1):
        if step:
            model.train()
            data = b.to_device(torch.utils.data.default_collate([samples[i] for i in order[(step-1)*2:step*2]]))
            state = e.recovery.rng_state()
            def forward(amp):
                e.recovery.restore_rng(state)
                with torch.autocast('cuda', enabled=amp):
                    value = objective(model(data['a'], data['b']), data)
                return value, {}
            result = a.r.finite_step(forward, optimizer, scaler, params)
            retries += int(result['fp32_retry'])
            if step == 1:
                assert all(p.grad is None for p in model.student.parameters())
                assert model.head.weight.grad is not None
                if model.decoder is not None:
                    assert any(p.grad is not None and bool(p.grad.abs().sum()) for p in model.decoder.parameters())
                save(folder/'SMOKE.json', dict(real_update=True, frozen_gradients_absent=True, loss=result['loss']))
            if step % 10 == 0 or step == 1:
                status(work, 'training', source=source, arm=arm, updates=step, target_updates=steps, loss=result['loss'], fp32_retries=retries)
                print('UPDATE', source, arm, step, result['loss'], flush=True)
            del data
        if step % 100 == 0 or step == steps:
            optimizer.zero_grad(set_to_none=True)
            fitted = evaluate(model, train_loader, work, source+'_'+arm+'_train')
            validation = evaluate(model, val_loader, work, source+'_'+arm+'_validation')
            history.append(dict(updates=step, train=fitted, validation_monitor=validation, fp32_retries=retries))
            save(folder/'history.json', history)
            torch.save(dict(head=model.head.state_dict(), decoder=model.decoder.state_dict() if model.decoder is not None else None,
                parent=str(a.PARENT), parent_sha256=a.PARENT_SHA, optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                rng=e.recovery.rng_state(), updates=step, arm=arm, source=source), folder/'last.tmp')
            (folder/'last.tmp').replace(folder/'last.pth')
    assert initial_student_hash == tensor_digest(model.student), 'Original model changed'
    save(folder/'RESULTS.json', dict(completed=True, updates=steps, original_student_unchanged=True,
        final=history[-1], fit_is_not_generalization=True, production_qualified=False))
    del model, optimizer, scaler, params
    e.recovery.release()


def tensor_digest(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(); work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=False)
    try:
        torch.set_num_threads(2); torch.backends.cudnn.enabled = False
        b.tensors = e.recovery.slim_tensors
        assert b.digest(a.PARENT) == a.PARENT_SHA
        assert b.digest(b.OLD/'manifest.json') == b.MANIFEST_SHA
        status(work, 'preparing')
        rows = json.loads((b.OLD/'manifest.json').read_text('utf-8'))
        rows = [r for r in rows if r['split'] in ('train', 'validation')]
        steps = 2 if args.smoke else 500
        save(work/'PROTOCOL.json', dict(seed=SEED, smoke=args.smoke, steps_per_arm=steps,
            sequence=['parent probability audit', 'SECOND head', 'SECOND decoder', 'SN7 head', 'SN7 decoder'],
            parent_sha256=a.PARENT_SHA, manifest_sha256=b.MANIFEST_SHA,
            validation='all SN7 internal validation; SECOND first 24 hash-ordered records; smoke uses 2 per source',
            masks='unchanged', train_windows_per_source=32, test_images_read=0, evaluation_images_read=0,
            selection='no promotion or adaptive hyperparameter changes; all four fixed arms complete or explicitly fail',
            sample_review='deterministic label-valid candidates; not yet manually certified clean', production_qualified=False))
        paths = list((ROOT/'research/temporal_tracking').glob('*/train.py'))
        paths += list((ROOT/'research/temporal_tracking/protected_state_20261126').glob('*.py'))
        paths += [Path(__file__), ROOT/'research/temporal_tracking/continuation_20261126/recover.py']
        paths += list((ROOT/'src/urban_monitor/change/models').glob('*.py'))
        receipt = {}
        for path in sorted(set(paths)):
            dst = work/'source'/path.relative_to(ROOT); dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst); receipt[str(path.relative_to(ROOT))] = b.digest(path)
        save(work/'SOURCE_RECEIPT.json', receipt)
        vals = {}
        for source in ('second', 'sn7'):
            subset = [r for r in rows if r['split']=='validation' and r['dataset']==source]
            vals[source] = b.old.expand_validation(subset, 2 if args.smoke else (24 if source=='second' else None))
        parent = load_parent()
        loader = DataLoader(b.Pairs(vals['second']+vals['sn7']), batch_size=2, num_workers=0)
        baseline = evaluate(parent, loader, work, 'PROBABILITY_BASELINE', retain_hist=True)
        save(work/'PROBABILITY_BASELINE.json', baseline)
        del parent; e.recovery.release()
        for source in ('second', 'sn7'):
            status(work, 'selecting_fixed_training_windows', source=source)
            samples, receipts = select_training(rows, source)
            save(work/source/'TRAIN_WINDOWS.json', receipts)
            val_loader = DataLoader(b.Pairs(vals[source]), batch_size=2, num_workers=0)
            for arm in ('head', 'decoder'):
                train(work, source, arm, samples, val_loader, steps)
            del samples; e.recovery.release()
        status(work, 'complete', updates_per_arm=steps, total_updates=steps*4, production_qualified=False)
    except Exception:
        save(work/'FAILURE.json', dict(traceback=traceback.format_exc(), failed_at=time.time()))
        status(work, 'failed', detail='See FAILURE.json; no model promoted')
        raise


if __name__ == '__main__':
    main()
