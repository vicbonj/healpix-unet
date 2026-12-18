"""U-Nets on HEALPix maps: :class:`SphereUNet` (convolutions on the sphere) and :class:`PatchUNet` (square patches
with a margin of real sky, 2D convolutions).

Both map NESTED maps ``d [B, in_ch, npix]`` to outputs on the same pixels. The encoder goes down the NESTED
pyramid by the mean of the 4 children (2 x 2 average pooling on patches), the decoder comes back up by copying every
parent to its children (nearest-neighbour upsampling), with skip connections. One shared encoder, one decoder per
entry of ``outs``. The heads start at zero: with the residual output ``u = d - s * r(d / s)`` an untrained network
is the identity.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import IndexGather, SphereConv, Stencil
from .patches import patch_index
from .sepnet import SepNet


def default_channels(levels):
    """32, 64, 96, 128, then 128."""
    return ([32, 64, 96, 128] + [128] * max(0, levels - 4))[:levels]


class PixelNorm(nn.Module):
    """Normalisation over the channels of every pixel (``[B, C, ...]``)."""

    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))

    def forward(self, x):
        x = (x - x.mean(1, keepdim=True)) * torch.rsqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)
        shape = (1, -1) + (1,) * (x.dim() - 2)
        return x * self.weight.view(shape) + self.bias.view(shape)


class MapGroupNorm(nn.GroupNorm):
    """GroupNorm of patches ``[B P, C, h, w]`` with the statistics of the whole map (its P patches together), as the
    GroupNorm of :class:`SphereUNet` on the sphere: no per-patch normalisation, hence no seams from it."""

    def __init__(self, groups, c, patches):
        super().__init__(groups, c)
        self.patches = patches

    def forward(self, x):
        bp, c, h, w = x.shape
        y = x.view(bp // self.patches, self.patches, c, h, w).transpose(1, 2)
        return super().forward(y).transpose(1, 2).reshape(bp, c, h, w)


def make_norm(kind, c, patches=None):
    if kind == "group":
        g = math.gcd(8, c)
        return nn.GroupNorm(g, c) if patches is None else MapGroupNorm(g, c, patches)
    if kind == "pixel":
        return PixelNorm(c)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"norm must be 'group', 'pixel' or 'none', got {kind!r}")


class SphereBlock(nn.Module):
    """nconv x [sphere convolution -> norm -> LeakyReLU]."""

    def __init__(self, cin, cout, P, nconv, norm, slope):
        super().__init__()
        self.convs = nn.ModuleList(SphereConv(cin if i == 0 else cout, cout, P) for i in range(nconv))
        self.norms = nn.ModuleList(make_norm(norm, cout) for _ in range(nconv))
        self.act = nn.LeakyReLU(slope)

    def forward(self, x, stencil):
        for c, n in zip(self.convs, self.norms):
            x = self.act(n(c(x, stencil)))
        return x


class PlaneBlock(nn.Module):
    """nconv x [3 x 3 Conv2d (reflect padding) -> norm -> LeakyReLU]."""

    def __init__(self, cin, cout, nconv, norm, slope, patches):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1, padding_mode="reflect")
                                   for i in range(nconv))
        self.norms = nn.ModuleList(make_norm(norm, cout, patches) for _ in range(nconv))
        self.act = nn.LeakyReLU(slope)

    def forward(self, x):
        for c, n in zip(self.convs, self.norms):
            x = self.act(n(c(x)))
        return x


def _zero_head(h):
    nn.init.zeros_(h.weight)
    if h.bias is not None:
        nn.init.zeros_(h.bias)
    return h


class _Base(nn.Module):
    """Input scaling and residual output, shared by the two networks."""

    def _setup_io(self, in_ch, outs, residual, scale):
        self.in_ch = int(in_ch)
        outs = [self.in_ch] if outs is None else ([int(outs)] if np.isscalar(outs) else [int(o) for o in outs])
        self.outs = outs
        if residual == "auto":
            residual = list(range(self.in_ch)) if outs[0] == self.in_ch else None
        elif residual is True:
            residual = list(range(self.in_ch))
        elif residual is False:
            residual = None
        if residual is not None:
            residual = [int(i) for i in residual]
            if len(residual) != outs[0] or max(residual) >= self.in_ch:
                raise ValueError("residual: one input channel per output of the first decoder")
        self.residual = residual
        if not (scale == "std" or scale is None or np.isscalar(scale) or len(scale) == self.in_ch):
            raise ValueError("scale: 'std', None, a number or one number per input channel")
        self.scale = scale

    def heads_dtype(self):
        """dtype of the network (float32 unless converted, e.g. by ``.double()``)."""
        return next(self.parameters()).dtype

    def input_scale(self, d):
        """``[B, in_ch, 1]`` scale of the input: its std per map and channel ('std'), a fixed value, or 1 (None)."""
        if self.scale == "std":
            return d.detach().std(-1, keepdim=True).clamp_min(torch.finfo(d.dtype).tiny)
        if self.scale is None:
            return torch.ones_like(d[..., :1])
        s = torch.as_tensor(self.scale, dtype=d.dtype, device=d.device).reshape(1, -1, 1)
        return s.expand(d.shape[0], self.in_ch, 1)

    def forward(self, d):
        """``d``: NESTED maps ``[B, in_ch, npix]`` (``[B, npix]`` if in_ch = 1). Returns the output of every decoder
        (a list, or the tensor alone if there is one decoder), shaped like ``d`` when it was ``[B, npix]`` and the
        decoder has one output. The outputs of the first decoder are ``d[:, residual] - s * r`` (data units) when
        ``residual`` is set; the other outputs are the raw heads (units of the scaled input)."""
        squeeze = d.dim() == 2
        if squeeze:
            d = d[:, None]
        if d.shape[1] != self.in_ch:
            raise ValueError(f"expected {self.in_ch} input channels, got {d.shape[1]}")
        s = self.input_scale(d)
        rs = self.core((d / s).to(self.heads_dtype()))
        out = []
        for k, r in enumerate(rs):
            r = r.to(d.dtype)
            if k == 0 and self.residual is not None:
                r = d[:, self.residual] - s[:, self.residual] * r
            out.append(r[:, 0] if squeeze and r.shape[1] == 1 else r)
        return out[0] if len(out) == 1 else out


class SphereUNet(_Base):
    """U-Net on the HEALPix sphere (NESTED).

    Parameters
    ----------
    nside : int
        Resolution of the maps (power of 2).
    in_ch : int
        Input maps (e.g. 1 for a scalar map, 2 for Q, U).
    outs : int or list of int, optional
        Outputs of each decoder; one decoder per entry (shared encoder). Default ``[in_ch]``.
    levels : int
        Resolutions of the pyramid, ``nside`` down to ``nside / 2^(levels - 1)``.
    channels : list of int, optional
        Channels per level (default 32, 64, 96, 128).
    conv : {'faces', 'nb8', 'tangent'}
        ``'nb8'``: the pixel and its 8 HEALPix neighbours, one weight per slot of the base-face frame (the
        kernel orientation follows each base face, a missing neighbour at the 8 three-face vertices is the pixel
        itself). ``'faces'`` (default): the same operator computed by cuDNN on the 12 face images padded by 1 pixel
        (same weights, same output; 2 times faster than ``'nb8'`` with a quarter of its memory).
        ``'tangent'``: ``ksz x ksz`` taps on the tangent plane, bilinear interpolation, kernel oriented by
        ``gauge`` (the stencil of Healpix-STL-IA; no face edges; slower).
    ksz : int
        Kernel size of the tangent stencil (``'nb8'``/``'faces'``: 3).
    gauge : {'phi', 'cosmo'}
        Orientation of the tangent stencil: ``'phi'`` follows (e_theta, e_phi), the frame of HEALPix Q/U; ``'cosmo'``
        is the STL gauge.
    nconv : int
        Convolutions per block (each followed by the norm and a LeakyReLU).
    norm : {'group', 'pixel', 'none'}
        GroupNorm (gcd(8, c) groups, over the whole map), per-pixel norm over the channels, or none.
    slope : float
        Negative slope of the LeakyReLU.
    residual : 'auto', bool or list of int
        Input channels subtracted from by the first decoder: ``u = d[:, residual] - s * r``. 'auto': all inputs if
        ``outs[0] == in_ch``, else no residual.
    scale : 'std', None, float or list
        Input scale s: the std of every input map ('std', default), fixed values, or 1 (None).
    """

    def __init__(self, nside, in_ch=1, outs=None, levels=4, channels=None, conv="faces", ksz=3, gauge="phi",
                 nconv=2, norm="group", slope=0.2, residual="auto", scale="std"):
        super().__init__()
        if conv not in ("nb8", "tangent", "faces"):
            raise ValueError(f"conv must be 'nb8', 'tangent' or 'faces', got {conv!r}")
        if conv != "tangent" and ksz != 3:
            raise ValueError("ksz != 3 needs conv='tangent'")
        if nside >> (levels - 1) < 1:
            raise ValueError("too many levels for nside")
        self._setup_io(in_ch, outs, residual, scale)
        ch = list(channels or default_channels(levels))
        if len(ch) != levels:
            raise ValueError("one channel count per level")
        self.nside, self.levels, self.channels, self.conv = nside, levels, ch, conv
        self.stencils = nn.ModuleList(Stencil(nside >> k, conv, ksz, gauge) for k in range(levels))
        P = self.stencils[0].P
        self.enc = nn.ModuleList(SphereBlock(self.in_ch if k == 0 else ch[k - 1], c, P, nconv, norm, slope)
                                 for k, c in enumerate(ch))
        self.decs = nn.ModuleList(
            nn.ModuleList(SphereBlock(ch[k + 1] + ch[k], ch[k], P, nconv, norm, slope)
                          for k in range(levels - 2, -1, -1)) for _ in self.outs)
        self.heads = nn.ModuleList(_zero_head(nn.Conv1d(ch[0], o, 1)) for o in self.outs)

    def core(self, x):
        skips = []
        for k, enc in enumerate(self.enc):
            if k:
                x = x.view(x.shape[0], x.shape[1], -1, 4).mean(-1)
            x = enc(x, self.stencils[k])
            skips.append(x)
        out = []
        for dec, head in zip(self.decs, self.heads):
            y = skips[-1]
            for i, blk in enumerate(dec):
                k = self.levels - 2 - i
                y = blk(torch.cat([y.repeat_interleave(4, dim=-1), skips[k]], 1), self.stencils[k])
            out.append(head(y))
        return out


class _PlaneUNet(nn.Module):
    """2D U-Net with the blocks of :class:`SphereUNet` (average pooling down, nearest upsampling)."""

    def __init__(self, in_ch, outs, ch, nconv, norm, slope, patches):
        super().__init__()
        L = len(ch)
        self.enc = nn.ModuleList(PlaneBlock(in_ch if k == 0 else ch[k - 1], c, nconv, norm, slope, patches)
                                 for k, c in enumerate(ch))
        self.decs = nn.ModuleList(
            nn.ModuleList(PlaneBlock(ch[k + 1] + ch[k], ch[k], nconv, norm, slope, patches)
                          for k in range(L - 2, -1, -1)) for _ in outs)
        self.heads = nn.ModuleList(_zero_head(nn.Conv2d(ch[0], o, 1)) for o in outs)

    def forward(self, x):
        skips = []
        for k, enc in enumerate(self.enc):
            x = enc(x if k == 0 else F.avg_pool2d(x, 2))
            skips.append(x)
        out = []
        for dec, head in zip(self.decs, self.heads):
            y = skips[-1]
            for i, blk in enumerate(dec):
                k = len(skips) - 2 - i
                y = blk(torch.cat([F.interpolate(y, scale_factor=2, mode="nearest"), skips[k]], 1))
            out.append(head(y))
        return out


class PatchUNet(_Base):
    """2D U-Net on square patches of the sphere with a margin of real sky.

    Every pixel of ``nside_cut`` (NESTED) is one patch of ``n x n`` pixels, ``n = nside / nside_cut``, along the
    (ix, iy) axes of its base face, plus ``margin`` pixels on each side taken from the neighbouring patches and
    faces (beyond a face edge, the patch grid is extrapolated along the sphere and the pixel containing that point is
    used: approximate, with a few duplicated pixels, only near the 8 three-face vertices). The network runs on the
    patches; the central ``n x n`` part of each is written back (each pixel exactly once).

    Parameters as :class:`SphereUNet`, plus
    nside_cut : int, optional
        Patches = the 12 nside_cut^2 pixels of this resolution (default: patches of 128 pixels, at least 1).
    margin : int, optional
        Margin in pixels (default 2^(levels + 1), 32 for 4 levels). ``n + 2 margin`` must be divisible by
        ``2^(levels - 1)``.
    core : {'block', 'sepnet'}
        ``'block'``: the blocks of :class:`SphereUNet` with 3 x 3 ``Conv2d`` (norm 'group' uses the statistics of
        the whole map). ``'sepnet'``: the SepNet of the 353 GHz runs (odd asinh activation, no bias, residual blocks
        of nconv convolutions, strided convolutions down, bilinear up, base channels ``channels[0]`` doubled per
        level, no norm).
    """

    def __init__(self, nside, in_ch=1, outs=None, nside_cut=None, margin=None, levels=4, channels=None,
                 core="block", nconv=2, norm="group", slope=0.2, residual="auto", scale="std"):
        super().__init__()
        self._setup_io(in_ch, outs, residual, scale)
        nside_cut = max(1, nside // 128) if nside_cut is None else nside_cut
        margin = 2 ** (levels + 1) if margin is None else margin
        n = nside // nside_cut
        if n * nside_cut != nside:
            raise ValueError("nside_cut must divide nside")
        if (n + 2 * margin) % 2 ** (levels - 1):
            raise ValueError(f"patch size {n} + 2 x margin {margin} must be divisible by 2^(levels - 1)")
        self.nside, self.nside_cut, self.margin, self.n = nside, nside_cut, margin, n
        self.npatch = 12 * nside_cut * nside_cut
        npix = 12 * nside * nside
        idx = patch_index(nside, nside_cut, margin)                         # [P, n + 2m, n + 2m] NESTED
        self.cut = IndexGather(idx, npix)
        centre = idx[:, margin:margin + n, margin:margin + n].reshape(-1)
        pos = np.empty(npix, dtype=np.int64)
        pos[centre] = np.arange(centre.size)
        self.write = IndexGather(pos, centre.size)
        ch = list(channels or default_channels(levels))
        if core == "block":
            if len(ch) != levels:
                raise ValueError("one channel count per level")
            self.net = _PlaneUNet(self.in_ch, self.outs, ch, nconv, norm, slope, self.npatch)
        elif core == "sepnet":
            self.net = SepNet(in_ch=self.in_ch, outputs={f"o{k}": o for k, o in enumerate(self.outs)}, residual=None,
                              base_ch=ch[0], depth=levels, n_conv=nconv)
        else:
            raise ValueError(f"core must be 'block' or 'sepnet', got {core!r}")
        self.core_kind = core

    def to_patches(self, x):
        """``[B, C, npix]`` -> ``[B P, C, n + 2m, n + 2m]``."""
        b, c, _ = x.shape
        y = self.cut(x)                                                      # [B, C, P, ne, ne]
        return y.transpose(1, 2).reshape(b * self.npatch, c, y.shape[-2], y.shape[-1])

    def from_patches(self, y, b):
        """``[B P, C, n + 2m, n + 2m]`` -> ``[B, C, npix]`` (central parts)."""
        m, n = self.margin, self.n
        y = y[..., m:m + n, m:m + n]
        y = y.reshape(b, self.npatch, y.shape[1], n * n).transpose(1, 2).reshape(b, y.shape[1], -1)
        return self.write(y)

    def core(self, x):
        out = self.net(self.to_patches(x))
        if isinstance(out, dict):
            out = [out[f"o{k}"] for k in range(len(self.outs))]
        return [self.from_patches(o, x.shape[0]) for o in out]
