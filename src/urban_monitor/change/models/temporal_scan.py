"""Differentiable bidirectional gated scans over interleaved image pairs.

This is a compact diagonal state-space fusion experiment inspired by
ChangeMamba's temporal interleaving. It uses native PyTorch operations.
"""
import torch
from torch import nn


def affine_scan(decay, update):
    """Inclusive scan of h[t] = decay[t] * h[t-1] + update[t], h[-1]=0."""
    stride = 1
    while stride < update.shape[-1]:
        update = torch.cat(
            [update[..., :stride],
             update[..., stride:] + decay[..., stride:] * update[..., :-stride]],
            dim=-1,
        )
        decay = torch.cat(
            [decay[..., :stride], decay[..., stride:] * decay[..., :-stride]],
            dim=-1,
        )
        stride *= 2
    return update


class TemporalScanFusion(nn.Module):
    def __init__(self, channels, state_channels=32):
        super().__init__()
        width = min(channels, state_channels)
        self.project = nn.Conv2d(channels, width, 1)
        self.gate = nn.Conv2d(width, width, 1)
        self.output = nn.Conv2d(2 * width, 3 * channels, 1)
        # Warm-starting a baseline produces exactly its original fused features.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def _axis(first, second, first_gate, second_gate, vertical):
        if vertical:
            first, second = first.transpose(-1, -2), second.transpose(-1, -2)
            first_gate, second_gate = first_gate.transpose(-1, -2), second_gate.transpose(-1, -2)
        sequence = torch.stack([first, second], dim=-1).flatten(-2)
        decay = torch.stack([first_gate, second_gate], dim=-1).flatten(-2)
        # Float32 recurrence avoids loss of precision under mixed precision.
        decay = decay.float()
        update = (1 - decay) * sequence.float()
        forward = affine_scan(decay, update)
        backward = affine_scan(decay.flip(-1), update.flip(-1)).flip(-1)
        mixed = (forward + backward) * 0.5
        before, after = mixed[..., ::2], mixed[..., 1::2]
        if vertical:
            before, after = before.transpose(-1, -2), after.transpose(-1, -2)
        return before, after

    def forward(self, first, second):
        baseline = torch.cat([first, second, (first - second).abs()], dim=1)
        before, after = self.project(first), self.project(second)
        gate_before, gate_after = self.gate(before).sigmoid(), self.gate(after).sigmoid()
        horizontal = self._axis(before, after, gate_before, gate_after, False)
        vertical = self._axis(before, after, gate_before, gate_after, True)
        context = torch.cat(
            [(horizontal[0] + vertical[0]) * 0.5,
             (horizontal[1] + vertical[1]) * 0.5], dim=1,
        )
        return baseline + self.output(context.to(before.dtype))
