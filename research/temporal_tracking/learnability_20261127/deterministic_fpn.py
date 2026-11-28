"""Native bilinear forward; deterministic separable transpose interpolation backward."""
import types
import torch
from torch.nn import functional as F


def weights(n,out,device,dtype):
    position=(torch.arange(out,device=device,dtype=dtype)+.5)*(n/out)-.5
    floor=position.floor();fraction=position-floor
    left=floor.long().clamp(0,n-1);right=(floor.long()+1).clamp(0,n-1)
    indices=torch.arange(n,device=device)[None,:]
    return (indices==left[:,None]).to(dtype)*(1-fraction[:,None])+(indices==right[:,None]).to(dtype)*fraction[:,None]


class Bilinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,size):
        ctx.input_shape=x.shape;ctx.input_dtype=x.dtype
        return F.interpolate(x,size=tuple(size),mode='bilinear',align_corners=False)

    @staticmethod
    def backward(ctx,gradient):
        dtype=torch.float64 if gradient.dtype==torch.float64 else torch.float32
        with torch.autocast(gradient.device.type,enabled=False):
            g=gradient.to(dtype);ih,iw=ctx.input_shape[-2:];oh,ow=g.shape[-2:]
            wh=weights(ih,oh,g.device,dtype);ww=weights(iw,ow,g.device,dtype)
            result=torch.matmul(torch.matmul(wh.T,g),ww)
        return result.to(ctx.input_dtype),None


def forward(self,features,size):
    shape=features[0].shape[-2:]
    x=sum(Bilinear.apply(layer(f),shape) for layer,f in zip(self.project,features))
    return Bilinear.apply(self.refine(x),size)


def install(module):
    module.forward=types.MethodType(forward,module)


def check():
    errors=[]
    for shape,size in [((3,5),(8,11)),((8,11),(3,5)),((1,1),(5,7)),((15,16),(32,32))]:
        x=torch.randn(2,3,*shape,dtype=torch.float64,requires_grad=True);gradient=torch.randn(2,3,*size,dtype=torch.float64)
        reference=F.interpolate(x,size=size,mode='bilinear',align_corners=False)
        expected=torch.autograd.grad(reference,x,gradient)[0]
        actual=torch.autograd.grad(Bilinear.apply(x,size),x,gradient)[0]
        torch.testing.assert_close(actual,expected,rtol=1e-10,atol=1e-10);errors.append(float((actual-expected).abs().max()))
    x=torch.randn(2,3,8,8,device='cuda',dtype=torch.float16,requires_grad=True);gradient=torch.randn(2,3,32,32,device='cuda',dtype=torch.float16)
    y=Bilinear.apply(x,(32,32));reference=F.interpolate(x,size=(32,32),mode='bilinear',align_corners=False)
    torch.testing.assert_close(y,reference,rtol=0,atol=0)
    a=torch.autograd.grad(y,x,gradient)[0];b=torch.autograd.grad(Bilinear.apply(x,(32,32)),x,gradient)[0]
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    cpu=x.detach().cpu().float().requires_grad_();ref=F.interpolate(cpu,size=(32,32),mode='bilinear',align_corners=False)
    cpu_gradient=torch.autograd.grad(ref,cpu,gradient.cpu().float())[0].half()
    torch.testing.assert_close(a.cpu(),cpu_gradient,rtol=1e-3,atol=1e-3)
    return dict(cpu_float64_max_errors=errors,cuda_forward_bitwise_native=True,cuda_backward_repeat_exact=True,cuda_half_gradient_matches_cpu_reference=True,
                note='FP32 separable matrix accumulation for backward; numerical algorithm differs from old CUDA atomic accumulation in both arms')
