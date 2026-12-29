"""CIDBlock used by the RT-DETR checkpoint (best_rtdetr.pt).

The checkpoint was pickled with this class living in a module named `cid_block`,
so this file MUST stay at the project root with exactly this name.

Layer names/shapes below were read directly from the checkpoint
(reduce, mask, fg, bg, proj + scalar alpha/beta). The forward() wiring is
reconstructed from them - if you still have your original cid_block.py from
training, drop it in here to replace this file.
"""
import torch
import torch.nn as nn


class CIDBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        c = channels // 2
        self.reduce = nn.Sequential(nn.Conv2d(channels, c, 1, bias=False), nn.BatchNorm2d(c), nn.SiLU())
        self.mask = nn.Conv2d(c, 1, 1)
        self.fg = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False), nn.BatchNorm2d(c), nn.SiLU())
        self.bg = nn.Sequential(nn.Conv2d(c, c, 3, padding=3, dilation=3, groups=c, bias=False), nn.BatchNorm2d(c), nn.SiLU())
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.proj = nn.Sequential(nn.Conv2d(c, channels, 1, bias=False), nn.BatchNorm2d(channels))

    def forward(self, x):
        r = self.reduce(x)
        a = torch.sigmoid(self.mask(r))
        fused = self.alpha * (self.fg(r) * a) + self.beta * (self.bg(r) * (1 - a))
        return x + self.proj(fused)
