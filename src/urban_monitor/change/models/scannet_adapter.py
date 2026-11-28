"""Explicit inference contract for the pinned SECOND SCanNet experiment.

This backend returns change/direction masks, not calibrated event probabilities
or a stable-building head. It is separate from the legacy multi-head loader.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

MEANS = ((113.40, 114.08, 116.45), (111.07, 114.04, 118.18))
STDS = ((48.30, 46.27, 48.14), (49.41, 47.01, 47.94))


def normalize_second_rgb(image, epoch):
    """Normalize Bx3x256x256 RGB uint8, exactly as the training recipe."""
    import torch
    if epoch not in (0, 1):
        raise ValueError('epoch must be 0 or 1 in chronological input order')
    if image.dtype != torch.uint8 or image.ndim != 4 or tuple(image.shape[1:]) != (3, 256, 256):
        raise ValueError('Expected Bx3x256x256 RGB uint8; no implicit rescale or stretch')
    mean = torch.tensor(MEANS[epoch], device=image.device).view(1, 3, 1, 1)
    std = torch.tensor(STDS[epoch], device=image.device).view(1, 3, 1, 1)
    return (image.float() - mean) / std


def decode_second_logits(change, first, second, valid):
    """Preserve fixed logit-zero gate and exclude unsupervised class zero."""
    import torch
    if first.shape != second.shape or first.ndim != 4 or first.shape[1] != 7:
        raise ValueError('Expected matching seven-class semantic logits')
    shape = (first.shape[0], *first.shape[2:])
    if tuple(change.shape) != (shape[0], 1, *shape[1:]) or tuple(valid.shape) != shape:
        raise ValueError('Change logits and validity must match semantic spatial dimensions')
    if valid.dtype != torch.bool:
        raise ValueError('Explicit boolean observation validity is required')
    a, b = first[:, 1:].argmax(1) + 1, second[:, 1:].argmax(1) + 1
    changed = (change[:, 0] >= 0) & valid
    return dict(
        binary_change=changed, new_building=changed & (a != 5) & (b == 5),
        demolition=changed & (a == 5) & (b != 5), valid=valid,
        semantic_t1=a.masked_fill(~valid, 255), semantic_t2=b.masked_fill(~valid, 255),
    )


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


class SCanNetSecondAdapter:
    """Load an explicitly hashed local candidate; never download weights."""

    def __init__(self, *, source_root, source_receipt, checkpoint,
                 checkpoint_sha256, dependency_path=None, device='cpu'):
        import torch
        root = Path(source_root).resolve()
        rows = json.loads(Path(source_receipt).read_text(encoding='utf-8'))
        expected = {r['path']: r['sha256'] for r in rows if r['repository'] == 'DingLei14/SCanNet'}
        required = {'models/SCanNet.py', 'models/CSWin_Transformer.py', 'utils/misc.py'}
        if not required.issubset(expected):
            raise ValueError('Incomplete pinned SCanNet source receipt')
        for name, digest in expected.items():
            target = (root / name).resolve()
            if not target.is_relative_to(root) or sha256(target) != digest:
                raise ValueError(f'SCanNet source mismatch: {name}')
        if sha256(checkpoint) != checkpoint_sha256:
            raise ValueError('Checkpoint hash does not match the selected model')
        pretrained = Path(torch.hub.get_dir()) / 'checkpoints/resnet34-b627a593.pth'
        if not pretrained.is_file() or sha256(pretrained) != 'b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f':
            raise ValueError('Pinned local ImageNet initialization is required; downloads disabled')
        # Upstream uses absolute models/utils imports. Refuse an ambiguous cache.
        for name in ('models.SCanNet', 'models.CSWin_Transformer', 'utils.misc'):
            module = sys.modules.get(name)
            if module is not None and not Path(module.__file__).resolve().is_relative_to(root):
                raise RuntimeError(f'Conflicting imported module: {name}; use a fresh process')
        if dependency_path:
            sys.path.insert(0, str(Path(dependency_path).resolve()))
        sys.path.insert(0, str(root))
        official = importlib.import_module('models.SCanNet')
        self.device = torch.device(device)
        self.model = official.SCanNet(input_size=256)
        payload = torch.load(checkpoint, map_location='cpu')
        self.model.load_state_dict(payload['model'], strict=True)
        self.model.eval().to(self.device)
        self.checkpoint_sha256 = checkpoint_sha256

    def predict_tiles(self, first, second, valid):
        import torch
        if first.shape != second.shape:
            raise ValueError('Input pair dimensions differ')
        with torch.inference_mode():
            a = normalize_second_rgb(first.to(self.device), 0)
            b = normalize_second_rgb(second.to(self.device), 1)
            cd, sa, sb = self.model(a, b)
            return decode_second_logits(cd, sa, sb, valid.to(self.device))
