"""SepNet: the 2D U-Net of the 353 GHz patch runs (V. Bonjean), used by ``PatchUNet(core='sepnet')``.

Shared encoder -> one decoder per group of outputs, with skips:
  1x1 mixing of the input channels -> residual blocks (nconv 3x3 convolutions, reflect padding) and strided
  convolutions down -> optional attention at the bottleneck -> per group: bilinear upsampling, skip concatenation,
  1x1 projection, residual block, 1x1 head (zero-initialised).
Odd network, f(-x) = -f(x): no biases, odd activation asinh (default), so that Q/U estimates flip with the data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class Asinh(nn.Module):
    """Odd, non-saturating activation: ~x near 0, ~sign(x) log(2|x|) at large |x|."""

    def forward(self, x):
        return torch.asinh(x)


def activation(name):
    return {'asinh': Asinh, 'selu': nn.SELU, 'relu': nn.ReLU, 'gelu': nn.GELU,
            'none': nn.Identity}[name]()


def conv3(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride=stride, padding=1, padding_mode='reflect', bias=False)


class Block(nn.Module):
    """x + act(conv3x3(x)), n_conv times inside the branch (1 by default)."""

    def __init__(self, ch, act, n_conv=1):
        super().__init__()
        layers = []
        for _ in range(n_conv):
            layers += [conv3(ch, ch), activation(act)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.net(x)


class RMSNorm(nn.Module):
    """Normalisation of each token by its rms, no bias (keeps the sign symmetry)."""

    def __init__(self, ch):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ch))

    def forward(self, t):
        return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight


class Attention(nn.Module):
    """Transformer block on the bottleneck tokens, bias-free (odd).

    Position comes from a depthwise 3x3 conv, so any patch size works.
    """

    def __init__(self, ch, act, heads=4):
        super().__init__()
        self.pos = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False)
        self.norm1, self.norm2 = RMSNorm(ch), RMSNorm(ch)
        self.attn = nn.MultiheadAttention(ch, heads, bias=False, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(ch, 2 * ch, bias=False), activation(act),
                                 nn.Linear(2 * ch, ch, bias=False))

    def forward(self, x):
        x = x + self.pos(x)
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2)                    # (B, HW, C)
        h = self.norm1(t)
        t = t + self.attn(h, h, h, need_weights=False)[0]
        t = t + self.mlp(self.norm2(t))
        return t.transpose(1, 2).reshape(B, C, H, W)


class Decoder(nn.Module):
    """Bilinear upsampling + skip concat + 1x1 projection + block, then a 1x1 head."""

    def __init__(self, ch, n_out, act, n_conv, even=False):
        super().__init__()
        self.even = even
        levels = list(reversed(range(len(ch) - 1)))
        self.projs = nn.ModuleList([nn.Conv2d(ch[i + 1] + ch[i], ch[i], 1, bias=False) for i in levels])
        self.blocks = nn.ModuleList([Block(ch[i], act, n_conv) for i in levels])
        self.head = nn.Conv2d(ch[0], n_out, 1, bias=False)

    def forward(self, x, skips):
        for proj, block, skip in zip(self.projs, self.blocks, reversed(skips[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = block(proj(torch.cat([x, skip], dim=1)))
        if self.even:                               # |features|: unchanged when the data flip sign
            x = x.abs()
        return self.head(x)


class SepNet(nn.Module):
    """
    Args:
        in_ch:       input channels (8 = 4 frequencies x Q/U, channel 2*i + s)
        outputs:     {group: n_channels}, e.g. {'dust': 8, 'cmb': 2} or {'dust': 8}
        residual:    {group: [input channel indices]} added to the group output, e.g.
                     {'dust': [0..7]} or {'amp': [6, 7]} (the 353 GHz Q/U); a group name
                     alone means its first n input channels; None for no residual
        even:        groups read through |features| before their head, so that they do not
                     change sign with the data (spectral indices: beta must be even)
        base_ch:     channels at full resolution (doubled at each level)
        depth:       number of resolution levels (input size divisible by 2**(depth-1))
        n_conv:      3x3 convs per residual block (1 or 2)
        act:         'asinh' (odd, default), 'selu', 'relu', 'gelu', 'none'
        attn_layers: attention blocks at the bottleneck (0 = none)
        heads:       attention heads (must divide base_ch * 2**(depth-1))
    """

    def __init__(self, in_ch=8, outputs={'dust': 8, 'cmb': 2}, residual='dust', even=(), base_ch=8,
                 depth=4, n_conv=1, act='asinh', attn_layers=0, heads=4):
        super().__init__()
        assert depth >= 2
        if isinstance(residual, str):               # 'dust' -> its first n input channels
            residual = {residual: list(range(outputs[residual]))}
        self.residual = residual or {}
        for k, idx in self.residual.items():
            assert len(idx) == outputs[k] and max(idx) < in_ch
        ch = [base_ch * 2 ** i for i in range(depth)]

        self.mix = nn.Conv2d(in_ch, ch[0], 1, bias=False)
        self.enc = nn.ModuleList([Block(ch[i], act, n_conv) for i in range(depth)])
        self.down = nn.ModuleList([conv3(ch[i], ch[i + 1], stride=2) for i in range(depth - 1)])
        self.mid = nn.Sequential(*[Attention(ch[-1], act, heads) for _ in range(attn_layers)])
        self.decoders = nn.ModuleDict({k: Decoder(ch, n, act, n_conv, even=(k in even))
                                       for k, n in outputs.items()})

        for m in self.modules():                    # LeCun normal (variance 1/fan_in)
            if isinstance(m, nn.Conv2d) and m.groups == 1:
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='linear')
        for dec in self.decoders.values():          # zero heads: output = residual at init
            nn.init.zeros_(dec.head.weight)

    def forward(self, x):
        h = self.mix(x)
        skips = []
        for i, block in enumerate(self.enc):
            h = block(h)
            skips.append(h)
            if i < len(self.down):
                h = self.down[i](h)
        h = self.mid(h)
        out = {k: dec(h, skips) for k, dec in self.decoders.items()}
        for k, idx in self.residual.items():
            out[k] = out[k] + x[:, idx]
        return out
