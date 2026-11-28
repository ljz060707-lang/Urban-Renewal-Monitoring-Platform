"""Independent endpoint evaluation replay after the training process completes."""
import hashlib
import argparse
import json
import pathlib
import torch
import train_scannet_second as run


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--duration',action='store_true')
    args=parser.parse_args()
    source=run.ROOT/'work/temporal_scannet_second_20261128_v1'
    out=run.ROOT/'work/temporal_scannet_duration_20261128_v1' if args.duration else source
    complete=json.loads((out/'COMPLETE.json').read_text(encoding='utf-8'))
    protocol=json.loads((out/'PROTOCOL.json').read_text(encoding='utf-8'))
    end=protocol['end'] if args.duration else protocol['steps']
    original=json.loads((source/'PROTOCOL.json').read_text(encoding='utf-8'))
    assert complete['complete'] and complete['step']==end
    assert hashlib.sha256(pathlib.Path(run.__file__).read_bytes()).hexdigest()==original['trainer_sha256']
    assert hashlib.sha256((run.REVIEW/'SOURCE_RECEIPT.json').read_bytes()).hexdigest()==original['source_receipt_sha256']
    assert hashlib.sha256((run.ROOT/'work/temporal_20261125/manifest.json').read_bytes()).hexdigest()==original['manifest_sha256']
    if args.duration:
        assert hashlib.sha256((source/'last.pth').read_bytes()).hexdigest()==protocol['source_sha256']
        assert hashlib.sha256((source/'PROTOCOL.json').read_bytes()).hexdigest()==protocol['source_protocol_sha256']
        assert hashlib.sha256(pathlib.Path(__file__).with_name('continue_scannet_second.py').read_bytes()).hexdigest()==protocol['continuation_sha256']
    train,val=run.setup()
    schedule=run.schedule(train,end)
    if args.duration: schedule=schedule[2*protocol['start']:]
    expected=[dict(id=r['id'],cache=r['cache'],y=y,x=x) for r,y,x in schedule]
    assert expected==protocol['exposures']
    model,opt=run.model_optimizer()
    step=run.restore(out/'last.pth',model,opt)
    assert step==end
    replay=run.evaluate(model,val)
    stored=json.loads((out/f'validation_{step}.json').read_text(encoding='utf-8'))
    assert replay==stored, 'Independent full validation replay mismatch'
    audit=out/'audit'; audit.mkdir(exist_ok=True)
    run.write(audit/'RESULTS.json',dict(complete=True,step=step,full_validation_replay_exact=True,
              schedule_exact=True,trainer_and_manifest_unchanged=True,
              checkpoint_sha256=hashlib.sha256((out/'last.pth').read_bytes()).hexdigest(),
              metrics=replay,independent_generalization=False))
    print('Full validation endpoint replay exact')


if __name__=='__main__':
    main()
