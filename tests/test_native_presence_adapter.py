import pytest
import torch

from urban_monitor.change.models.presence_adapter import NativePresenceAdapter, mask_presence_logits, normalize_presence_rgb


def test_presence_preprocessing_preserves_rgb_and_training_scale():
    images=torch.zeros(1,3,256,256,dtype=torch.uint8);images[:,0]=255;images[:,1]=127
    out=normalize_presence_rgb(images)
    torch.testing.assert_close(out,images.float()/255,rtol=0,atol=0)
    assert out.dtype==torch.float32 and out.device.type=='cpu'


@pytest.mark.parametrize('images',[torch.zeros(1,3,256,256),torch.zeros(1,4,256,256,dtype=torch.uint8),torch.zeros(1,3,128,128,dtype=torch.uint8)])
def test_presence_preprocessing_rejects_implicit_input_conversion(images):
    with pytest.raises(ValueError):normalize_presence_rgb(images)


def test_presence_invalid_pixels_are_unknown_and_no_events_are_invented():
    logits=torch.tensor([[[0.,2.],[-2.,1.]]]);valid=torch.tensor([[[True,False],[True,False]]])
    result=mask_presence_logits(logits,valid)
    assert set(result)=={'logits','probability','valid'}
    assert torch.isnan(result['probability'][~valid]).all()
    torch.testing.assert_close(result['probability'][valid],logits.sigmoid()[valid],rtol=0,atol=0)
    with pytest.raises(ValueError):mask_presence_logits(logits,valid.byte())


def test_presence_weight_mismatch_is_rejected_before_model_construction(tmp_path):
    path=tmp_path/'wrong.pth';path.write_bytes(b'wrong')
    with pytest.raises(ValueError,match='SHA-256'):
        NativePresenceAdapter(checkpoint=path,checkpoint_sha256='0'*64,architecture='detail_resnet34_presence_256')


def test_predict_applies_validated_context_and_restores_callers_flags():
    class Probe(torch.nn.Module):
        def forward(self,x):
            assert not torch.backends.cudnn.enabled
            assert not torch.is_grad_enabled()
            return x[:,0]
    adapter=NativePresenceAdapter.__new__(NativePresenceAdapter)
    adapter.device=torch.device('cpu');adapter.model=Probe()
    images=torch.zeros(1,3,256,256,dtype=torch.uint8);valid=torch.ones(1,256,256,dtype=torch.bool)
    with torch.backends.cudnn.flags(enabled=True):
        result=adapter.predict(images,valid)
        assert torch.backends.cudnn.enabled
    assert result['valid'].all() and result['probability'].eq(.5).all()
