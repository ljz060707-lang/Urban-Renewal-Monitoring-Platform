"""Matched frozen-feature adapters: event features versus separately learned presence features."""
import copy
import json
import torch
from torch.nn import functional as F
import train_duration_control as prior

m,t,e=prior.m,prior.t,prior.e
SOURCE=m.ROOT/'work/temporal_split_presence_20261128_v1/control/last.pth'
AUX=m.ROOT/'work/temporal_split_presence_20261128_v1/split/last.pth'
START,END=4000,4500

class Transfer(e.PrivateEncoder):
    def forward(self,first,second):
        paired=self.training and torch.is_grad_enabled()
        if paired:first,second=torch.cat([first,second]),torch.cat([second,first])
        with torch.no_grad():
            mean=first.new_tensor([.485,.456,.406])[None,:,None,None];std=first.new_tensor([.229,.224,.225])[None,:,None,None]
            base=self.student.base;f1=base._encode((first-mean)/std);f2=base._encode((second-mean)/std)
            fused=base._fuse(f1,f2);x=base.bottleneck(fused[4])
            for name,level in [('dec4',3),('dec3',2),('dec2',1),('dec1',0)]:x=getattr(base,name)(x,fused[level])
            x=F.interpolate(base.full(x),size=first.shape[-2:],mode='bilinear',align_corners=False)
            self.private_layer4.eval();self.private_single.eval();self.presence_single.eval()
            f1=list(f1);f2=list(f2);f1[4]=self.private_layer4(f1[3]);f2[4]=self.private_layer4(f2[3])
            u=self.private_single(f1,first.shape[-2:]);v=self.private_single(f2,second.shape[-2:])
            # Both arms perform identical frozen feature computations.
            pu=self.presence_single(f1,first.shape[-2:]);pv=self.presence_single(f2,second.shape[-2:])
            p1=self.private_presence(u)[:,0].float();p2=self.private_presence(v)[:,0].float()
        au,av=(pu,pv) if self.native_transfer else (u,v)
        u=u+self.adapter(au);v=v+self.adapter(av)
        out=t.r.j.outputs(self.head(torch.cat([x,u,v,(u-v).abs()],dim=1)))
        out.update(presence1=p1,presence2=p2,paired=paired)
        return out

def restore(enabled):
    audit=json.loads((m.ROOT/'work/temporal_split_presence_audit_20261128_v1/RESULTS.json').read_text('utf8'))
    assert audit['both_endpoint_replays_exact']
    for arm,path in [('control',SOURCE),('split',AUX)]:assert m.b.digest(path)==audit['checkpoint_sha256'][arm]['4000']
    model,old,scaler=prior.restore()
    ck=torch.load(SOURCE,map_location='cpu',weights_only=False)
    assert ck['updates']==START and ck['parent_sha256']==m.a.PARENT_SHA
    for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
    model.weights=ck['class_weights'].cuda();old.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler'])
    model.__class__=Transfer
    model.presence_single=copy.deepcopy(model.private_single)
    aux=torch.load(AUX,map_location='cpu',weights_only=False)
    model.presence_single.load_state_dict(aux['presence_single']);del aux
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        model.adapter=torch.nn.Conv2d(32,32,1,bias=True).cuda()
        torch.nn.init.zeros_(model.adapter.weight);torch.nn.init.zeros_(model.adapter.bias)
    for p in model.parameters():p.requires_grad_(False)
    for module in [model.head,model.adapter]:
        for p in module.parameters():p.requires_grad_(True)
    model.native_transfer=enabled
    options={k:copy.deepcopy(v) for k,v in old.param_groups[0].items() if k!='params'}
    opt=torch.optim.AdamW([dict(options,params=list(model.head.parameters())),dict(options,params=list(model.adapter.parameters()))])
    for p in model.head.parameters():
        opt.state[p]=copy.deepcopy(old.state[p]);assert float(opt.state[p]['step'])==START
    del old
    m.e.recovery.restore_rng(ck['rng'])
    return model,opt,scaler

def frozen_digests(model):
    return {name:m.tensor_digest(getattr(model,name)) for name in ['student','private_layer4','private_single','presence_single','private_presence']}

def update(model,opt,scaler,datasets,orders,step):
    offset=2*(step-START-1)
    def batch(name):return m.b.to_device(torch.utils.data.default_collate([datasets[name][i] for i in orders[name][offset:offset+2]]))
    sn7,second,bandon=batch('sn7'),batch('second'),batch('bandon');model.train()
    def forward(amp):
        with torch.autocast('cuda',enabled=amp):
            a=e.p.objective(model(sn7['a'],sn7['b']),sn7,model.weights)
            out=model(second['a'],second['b'])
            b=prior.prior.partial.objective(dict(out,paired=False),t.p.paired_data(second,True))
            c=prior.prior.bandon_objective(model(bandon['a'],bandon['b']),bandon,model.weights)
            total=a+.5*b+.5*c
        return total,dict(sn7_loss=float(a.detach()),second_loss=float(b.detach()),bandon_loss=float(c.detach()))
    return m.a.r.finite_step(forward,opt,scaler,[p for p in model.parameters() if p.requires_grad])

def data():
    rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'));byid={r['id']:r for r in rows if r['dataset']=='second'}
    sn7=json.loads(t.PREP.read_text('utf8'));bandon=json.loads((prior.SOURCE/'BANDON_WINDOWS.json').read_text('utf8'));second=json.loads((prior.SOURCE/'SECOND_WINDOWS.json').read_text('utf8'))
    records={'sn7':[(r['row'],r['receipt']) for r in sn7],'bandon':[(r['row'],r['receipt']) for r in bandon],'second':[(byid[r['id']],r) for r in second]}
    datasets={k:t.r.x.FixedWindows(v) for k,v in records.items()}
    orders={'sn7':prior.base.c.order_for(END,len(datasets['sn7']))[START*2:]}
    for k in ['second','bandon']:orders[k]=prior.base.c.order_for(END-2000,len(datasets[k]))[(START-2000)*2:]
    assert all(len(v)==1000 for v in orders.values())
    return records,datasets,orders
