"""Optional SECOND consistency objective with explicit pixel validity.

Class zero has no categorical supervision. A same-class changed pixel remains
a change target but contributes no contrastive semantic objective. This utility
does not select a checkpoint or enable itself in existing training recipes.
"""
from __future__ import annotations


def compatible_similarity(first, second, data, margin=0.1):
    """Return loss and mask counts for seven-channel SECOND semantic logits.

    ``data`` must explicitly provide valid, cd, sem1 and sem2 as BxHxW tensors.
    Validity is observation validity, not the known-semantic mask: unchanged
    SECOND pixels are valid for consistency even with unknown semantic labels.
    """
    import torch
    from torch.nn import functional as F

    if first.shape != second.shape or first.ndim != 4 or first.shape[1] != 7:
        raise ValueError('Expected matching Bx7xHxW semantic logits')
    shape = (first.shape[0], *first.shape[2:])
    for key in ('valid', 'cd', 'sem1', 'sem2'):
        if key not in data or tuple(data[key].shape) != shape:
            raise ValueError(f'Explicit {key} with shape {shape} is required')
        if data[key].device != first.device:
            raise ValueError(f'{key} and logits must use the same device')
    if not -1 <= margin <= 1:
        raise ValueError('Cosine margin must lie between -1 and 1')
    valid = data['valid'] > 0
    changed = data['cd'] > 0
    a, b = data['sem1'], data['sem2']
    known_a, known_b = (a >= 1) & (a <= 6), (b >= 1) & (b <= 6)
    positive = valid & ~changed
    negative = valid & changed & known_a & known_b & (a != b)
    active = (positive | negative).reshape(-1)
    p = first[:, 1:].softmax(1).permute(0, 2, 3, 1).reshape(-1, 6)
    q = second[:, 1:].softmax(1).permute(0, 2, 3, 1).reshape(-1, 6)
    target = torch.where(positive, 1., -1.).reshape(-1).to(p.dtype)
    values = F.cosine_embedding_loss(p, q, target, margin=margin, reduction='none')
    loss = (values * active).sum() / active.sum().clamp_min(1)
    return loss, dict(
        unchanged=positive.sum(), changed_different=negative.sum(),
        changed_same_excluded=(valid & changed & known_a & known_b & (a == b)).sum(),
        changed_unknown_excluded=(valid & changed & ~(known_a & known_b)).sum(),
    )
