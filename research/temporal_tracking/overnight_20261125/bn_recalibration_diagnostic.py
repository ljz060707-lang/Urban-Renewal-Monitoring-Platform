"""CPU-only, train-RGB-only BatchNorm recalibration diagnostic."""
from pathlib import Path
import collections,hashlib,io,json,random,time
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from train import WORK,ROOT,SEED,StateModel,Pairs,expand_validation,evaluate,save_json

OUT=WORK/'bn_recalibration'

class CalibrationImages(Dataset):
    def __init__(self,rows):self.rows=rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        with np.load(row['cache']) as z:images={k:z[k] for k in ('a','b')}
        result={};q=row['quadrant'];y=(q//2)*256;x=(q%2)*256
        for key,arr in images.items():
            h,w=arr.shape[:2]
            assert arr.dtype==np.uint8 and arr.ndim==3 and arr.shape[2]==3
            if h<512 or w<512:arr=np.pad(arr,((0,512-h),(0,512-w),(0,0)))
            result[key]=torch.from_numpy(arr[y:y+256,x:x+256].transpose(2,0,1).copy()).float()/255
        return result

def parameter_digest(model):
    digest=hashlib.sha256()
    for name,p in model.named_parameters():
        digest.update(name.encode());digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()

def main():
    if OUT.exists():raise RuntimeError('Diagnostic output already exists; inspect it instead of overwriting')
    OUT.mkdir();torch.set_num_threads(2)
    candidates=[]
    for label,folder in [('baseline',WORK/'runs/baseline'),('factorized',WORK/'runs/factorized'),
                         ('factorized_scan',WORK/'runs/factorized_scan'),('extended_factorized',WORK/'extended/runs/factorized')]:
        status=json.loads((folder/'RUN_STATUS.json').read_text(encoding='utf-8'))
        candidates.append((status['best'],label,folder))
    _,label,folder=max(candidates,key=lambda r:r[0]);source=folder/'best.pth'
    for attempt in range(10):
        try:
            raw=source.read_bytes();payload=torch.load(io.BytesIO(raw),map_location='cpu');break
        except (RuntimeError,EOFError,OSError):
            if attempt==9:raise
            time.sleep(.2)
    (OUT/'source_snapshot.pth').write_bytes(raw)
    rows=json.loads((WORK/'manifest.json').read_text(encoding='utf-8'))
    allocation={'second':32,'s2looking':45,'sn7':19,'bandon':32};calibration=[]
    for dataset,count in allocation.items():
        group=[r for r in rows if r['split']=='train' and r['dataset']==dataset]
        group.sort(key=lambda r:hashlib.sha256(('bn-calibration:'+r['id']).encode()).hexdigest())
        assert len(group)>=count
        calibration+=group[:count]
    # This helper reads cache shapes only; the actual calibration loader reads RGB only.
    windows=expand_validation(calibration);random.Random(SEED).shuffle(windows)
    save_json(OUT/'calibration_rows.json',windows)
    source_offset=json.loads((WORK/'extended/EXTENSION_PROTOCOL.json').read_text())['source_step'] if label.startswith('extended_') else 0
    protocol=dict(status='running',created=time.time(),source_run=label,source_checkpoint=str(source),
        source_checkpoint_sha256=hashlib.sha256(raw).hexdigest(),source_epoch=payload['epoch'],source_step=payload['step'],
        source_path_offset=source_offset,variant=payload['variant'],device='cpu_float32',
        calibration_split='train',calibration_native_blocks=allocation,calibration_windows=len(windows),
        calibration_ground_truth_used=False,calibration_augmentation=False,dropout_active=False,
        screening_rule='same CPU fixed-monitor macro F1 gain >= 0.01; otherwise diagnostic only',
        needs_gpu_monitor_confirmation_before_final_selection=True,model_parameters_optimized=False)
    save_json(OUT/'PROTOCOL.json',protocol)
    model=StateModel(payload['variant']);model.load_state_dict(payload['model'],strict=True);model.eval()
    before_hash=parameter_digest(model)
    monitor=expand_validation([r for r in rows if r['split']=='validation'],24)
    loader=DataLoader(Pairs(monitor),batch_size=4,num_workers=0)
    print('CPU_MONITOR_BEFORE',flush=True)
    before=evaluate(model,loader,torch.device('cpu'));save_json(OUT/'before_monitor.json',before)
    modules=[m for m in model.modules() if isinstance(m,nn.modules.batchnorm._BatchNorm)]
    assert modules
    for m in modules:m.reset_running_stats();m.momentum=None;m.train()
    print('CALIBRATING_TRAIN_RGB',len(windows),'BN_LAYERS',len(modules),flush=True)
    with torch.no_grad():
        for n,batch in enumerate(DataLoader(CalibrationImages(windows),batch_size=4,num_workers=0),1):
            model(batch['a'],batch['b'])
            if n%16==0:print('CALIBRATION_BATCH',n,flush=True)
    model.eval();assert parameter_digest(model)==before_hash
    print('CPU_MONITOR_AFTER',flush=True)
    after=evaluate(model,loader,torch.device('cpu'));save_json(OUT/'after_monitor.json',after)
    gain=after['selection_macro_f1']-before['selection_macro_f1']
    folder=OUT/'runs'/payload['variant'];folder.mkdir(parents=True)
    torch.save(dict(payload,model=model.state_dict(),metrics=after,bn_recalibration=True),folder/'best.pth')
    protocol.update(status='screened',completed=time.time(),bn_layers=len(modules),parameter_sha256=before_hash,
        before_cpu_macro=before['selection_macro_f1'],after_cpu_macro=after['selection_macro_f1'],cpu_macro_gain=gain,
        eligible_for_gpu_confirmation=gain>=.01,checkpoint=str(folder/'best.pth'),
        checkpoint_sha256=hashlib.sha256((folder/'best.pth').read_bytes()).hexdigest())
    save_json(OUT/'PROTOCOL.json',protocol)
    print(json.dumps({k:protocol[k] for k in ('before_cpu_macro','after_cpu_macro','cpu_macro_gain','eligible_for_gpu_confirmation')}),flush=True)

if __name__=='__main__':main()
