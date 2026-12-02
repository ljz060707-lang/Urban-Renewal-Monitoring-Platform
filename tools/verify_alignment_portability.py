"""Compare portable V2 against complete frozen source modules on fixed tensors."""
import argparse,json,sys,types
from pathlib import Path
import torch
from urban_monitor.submeter.raster_alignment import RetainedAlignment,_module
from urban_monitor.submeter.raster_inference import sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    root=Path(a.bundle);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    portable=RetainedAlignment(root,chunk=16)
    original=sys.modules['_retained_v2_original']
    aliases=['xian_r5','xian_r5.cloud_joint','xian_r5.cloud_joint.alignment','runtime','matching','support']
    saved={name:sys.modules.get(name) for name in aliases};old_path=sys.path[:]
    try:
        package=types.ModuleType('xian_r5');package.__path__=[]
        cloud=types.ModuleType('xian_r5.cloud_joint');cloud.__path__=[];cloud.alignment=original;package.cloud_joint=cloud
        sys.modules.update({'xian_r5':package,'xian_r5.cloud_joint':cloud,'xian_r5.cloud_joint.alignment':original})
        _module('matching',root/'matching.py')
        runtime=types.ModuleType('runtime');runtime.original=original;runtime.old=None;sys.modules['runtime']=runtime
        _module('support',root/'support.py')
        frozen=_module('_full_frozen_v2_verification',root/'matching_v2.py')
    finally:
        sys.path[:]=old_path
        for name,value in saved.items():
            if value is None:sys.modules.pop(name,None)
            else:sys.modules[name]=value
    cp=torch.load(root/'V2.pth',map_location='cpu')
    model=frozen.CorrespondencePredictor(original.AlignmentConfig(**cp['config'])).cuda().eval()
    model.load_state_dict(cp['models']['M_CORR'],strict=True)
    results=[]
    for mode in ['full_reference','reference_hole','partial_source']:
        torch.manual_seed(271)
        hr=torch.rand(1,3,256,256,device='cuda');lr=torch.rand(1,3,64,64,device='cuda')
        masks=torch.zeros(1,3,256,256,device='cuda');masks[0,0,50:80,60:120]=1;masks[0,1,150:170,170:210]=1;masks[0,2,120:122,130:132]=1
        sv=torch.ones(1,1,256,256,device='cuda');lv=torch.ones(1,1,64,64,device='cuda')
        if mode=='reference_hole':lv[:,:,10:20,15:25]=0
        if mode=='partial_source':sv[:,:,:60,:]=0
        with torch.inference_mode():expected=model(hr,lr,masks,source_valid=sv,lr_valid=lv)
        actual=portable.predict(hr,lr,masks,sv,lv)
        assert actual['application_status']==expected['application_status']
        assert torch.equal(actual['resolved_instance_indices'],expected['resolved_instance_indices'])
        errors={}
        for key in ['resolved_total_shift_px','unmatched_logits','source_shift_px']:
            x,y=actual[key],expected[key]
            if x is None or y is None:assert x is None and y is None;continue
            error=float((x-y).abs().max()) if x.numel() else 0.
            assert error<=1e-5,(mode,key,error)
            errors[key]=error
        results.append(dict(case=mode,max_absolute_errors=errors))
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(status='PASS_FROZEN_SOURCE_PARITY',checkpoint_sha256=sha(root/'V2.pth'),cases=results,
                                      accuracy_claim=False,torch=torch.__version__,device=torch.cuda.get_device_name(0)),indent=2))
    print(output.read_text(),flush=True)


if __name__=='__main__':main()
