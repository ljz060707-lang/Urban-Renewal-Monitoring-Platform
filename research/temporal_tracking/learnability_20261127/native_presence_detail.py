"""Zero-initialized full-resolution RGB/detail residual for native presence."""
import torch
import train_native_presence_encoder_v2 as native


class DetailPresence(native.NativePresence):
    def __init__(self,parent):
        super().__init__(parent,True)
        self.detail=torch.nn.Sequential(
            torch.nn.Conv2d(35,32,3,padding=1,bias=False),torch.nn.GroupNorm(4,32),torch.nn.ReLU(),
            torch.nn.Conv2d(32,32,3,padding=1,bias=False),torch.nn.GroupNorm(4,32),torch.nn.ReLU(),
            torch.nn.Conv2d(32,1,1))
        torch.nn.init.zeros_(self.detail[-1].weight);torch.nn.init.zeros_(self.detail[-1].bias)

    def forward(self,x):
        mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
        std=x.new_tensor([.229,.224,.225])[None,:,None,None]
        rgb=(x-mean)/std
        a=self.stem(rgb);b=self.layer1(self.pool(a));c=self.layer2(b);d=self.layer3(c);e=self.layer4(d)
        features=self.single([a,b,c,d,e],x.shape[-2:])
        return (self.presence(features)[:,0].float()+self.detail(torch.cat([features,rgb],1))[:,0].float())


def build(full=True):
    assert full
    parent,opt,scaler=native.prior.restore(False);del opt,scaler
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(20261129)
        model=DetailPresence(parent).cuda().eval()
    return model,parent
