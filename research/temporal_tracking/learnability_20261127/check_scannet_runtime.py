"""Run a synthetic full-network update on pinned, unmodified SCanNet source.

This is an environment/gradient check, never an accuracy result.
"""
import hashlib
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[3]
REVIEW = ROOT / 'work/temporal_external_baseline_review_20261128_v1'
sys.path.insert(0, str(REVIEW / 'dependencies'))
sys.path.insert(0, str(REVIEW / 'sources/SCanNet'))


def main():
    import torch
    import torch.nn.functional as F
    import timm
    from models.SCanNet import SCanNet

    receipts = json.loads((REVIEW / 'SOURCE_RECEIPT.json').read_text(encoding='utf-8'))
    for row in receipts:
        if row['repository'] == 'DingLei14/SCanNet':
            path = REVIEW / 'sources/SCanNet' / row['path']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
    weights = pathlib.Path(torch.hub.get_dir()) / 'checkpoints/resnet34-b627a593.pth'
    assert weights.is_file(), 'Must use existing local ImageNet weights'
    weight_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    assert weight_sha.startswith('b627a593')
    torch.manual_seed(20261128)
    torch.cuda.manual_seed_all(20261128)
    torch.set_num_threads(4)
    model = SCanNet(input_size=256).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    a = torch.randn(2, 3, 256, 256, device='cuda')
    b = torch.randn_like(a)
    target = torch.randint(1, 7, (2, 256, 256), device='cuda')
    before = model.FCN.layer0[0].weight.detach().clone()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    change, s1, s2 = model(a, b)
    loss = F.binary_cross_entropy_with_logits(change, torch.ones_like(change))
    loss = loss + F.cross_entropy(s1, target) + F.cross_entropy(s2, target)
    loss.backward()
    gradients = {name: float(p.grad.norm()) for name, p in model.named_parameters() if p.grad is not None}
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert gradients['FCN.layer0.0.weight'] > 0
    opt.step()
    assert not torch.equal(before, model.FCN.layer0[0].weight)
    torch.cuda.synchronize()
    result = dict(complete=True, purpose='synthetic_runtime_only_not_training_accuracy',
                  torch=torch.__version__, timm=timm.__version__, input_shape=list(a.shape),
                  output_shapes=[list(x.shape) for x in (change, s1, s2)],
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  loss=float(loss.detach()), finite_gradients=True, encoder_updated=True,
                  gradient_parameter_count=len(gradients), seconds=time.monotonic()-start,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  imagenet_weight_sha256=weight_sha, task_pretrained_weights=False,
                  source_commit='9c80d463bd0ca8cacca68b71c8b9adb7efd9f7a3')
    (REVIEW / 'SCANNET_RUNTIME.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
