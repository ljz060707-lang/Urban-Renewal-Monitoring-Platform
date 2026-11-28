"""Spend remaining authorized night budget on the monitor-selected architecture.

The matched comparison is kept intact. This stage has an explicitly extra budget
and never selects on the full evaluation group.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,json,hashlib,shutil,time,io
from types import SimpleNamespace
import torch
import train

ORIGINAL=train.WORK
EXTENDED=ORIGINAL/'extended'
STOP=datetime(2026,11,26,6,45,tzinfo=timezone(timedelta(hours=8))).timestamp()

def prepare(source,root=EXTENDED):
    source=Path(source);root=Path(root);root.mkdir(parents=True,exist_ok=True)
    checkpoint_bytes=(source/'best.pth').read_bytes()
    payload=torch.load(io.BytesIO(checkpoint_bytes),map_location='cpu')
    variant=payload['variant'];checkpoint=source/'best.pth'
    protocol=dict(source_run=str(source),source_checkpoint=str(checkpoint),source_checkpoint_sha256=hashlib.sha256(checkpoint_bytes).hexdigest(),
        source_epoch=payload['epoch'],source_step=payload['step'],variant=variant,selection_rule='highest fixed-monitor macro F1 across the three completed matched runs',
        source_monitor_macro_f1=payload['metrics']['selection_macro_f1'],extra_budget=True,epochs_cap=90,stop_at=STOP,created=time.time(),
        evaluation_group_used_for_selection=False,learning_rate=1e-4,seed=train.SEED)
    raw=root/'parent_model_state.pth'
    torch.save(payload['model'],raw)
    # Validate exact weights rather than silently accepting a wrapped checkpoint.
    model=train.StateModel(variant);model.load_state_dict(torch.load(raw,map_location='cpu'),strict=True);del model
    protocol['raw_initial_sha256']=hashlib.sha256(raw.read_bytes()).hexdigest()
    shutil.copy2(ORIGINAL/'manifest.json',root/'manifest.json')
    train.save_json(root/'EXTENSION_PROTOCOL.json',protocol)
    return protocol,raw

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--prepare-only',action='store_true');p.add_argument('--output');args=p.parse_args()
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    root=Path(args.output) if args.output else EXTENDED
    protocol,raw=prepare(args.source,root)
    if args.prepare_only:
        protocol['invocation_scope']='preflight_only_not_the_official_extension'
        train.save_json(root/'EXTENSION_PROTOCOL.json',protocol)
        print(json.dumps(protocol,ensure_ascii=False,indent=2));return
    if time.time()>=STOP:raise RuntimeError('The extension training budget has expired')
    train.WORK=root
    values=SimpleNamespace(variant=protocol['variant'],epochs=90,batch=4,workers=2,stop_at=STOP,extra_budget=True)
    folder=train.train_variant(protocol['variant'],values,raw)
    status=json.loads((folder/'RUN_STATUS.json').read_text())
    if status['epochs']<2:raise RuntimeError('Extension did not complete two rounds; do not present it as a finished comparison')
    train.save_json(root/'EXTENSION_DONE.json',dict(status='trained',folder=str(folder),variant=protocol['variant'],completed=time.time(),**{k:status[k] for k in ('epochs','step','best','time_bounded')}))

if __name__=='__main__':main()
