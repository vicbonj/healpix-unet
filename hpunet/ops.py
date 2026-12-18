"""Torch operators: an index gather with a gather backward, and the three sphere convolutions."""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import geometry as geo


def inverse_table(idx, n):
    """For a flat index array ``idx`` (values in ``[0, n)``), the table ``inv int64 [J, n]`` of the flat positions
    ``k`` with ``idx[k] = p``, padded with ``len(idx)`` (a zero column), J = the largest number of uses of a pixel."""
    idx = np.asarray(idx).ravel()
    order = np.argsort(idx, kind="stable")
    cnt = np.bincount(idx, minlength=n)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    inv = np.full((max(int(cnt.max()), 1), n), idx.size, dtype=np.int64)
    rank = np.arange(idx.size) - np.repeat(start, cnt)
    inv[rank, idx[order]] = order
    return inv


class _Gather(torch.autograd.Function):
    """``x [..., n] -> x[..., idx]``; backward = gather by the inverse table (no scatter, no sort: the autograd
    backward of advanced indexing is ~10x slower on GPU for 9 npix indices)."""

    @staticmethod
    def forward(ctx, x, idx, inv):
        ctx.inv, ctx.shape = inv, x.shape
        return x[..., idx]

    @staticmethod
    def backward(ctx, g):
        lead = ctx.shape[:-1]
        gf = g.reshape(*lead, -1)
        gf = torch.cat([gf, gf.new_zeros(*lead, 1)], -1)
        return gf[..., ctx.inv].sum(-2), None, None


class IndexGather(nn.Module):
    """Gather ``x[..., idx]`` with a fast backward; the index tables are non-persistent buffers."""

    def __init__(self, idx, n):
        super().__init__()
        idx = np.asarray(idx)
        self.register_buffer("idx", torch.as_tensor(idx, dtype=torch.long), persistent=False)
        self.register_buffer("inv", torch.as_tensor(inverse_table(idx, n)), persistent=False)

    def forward(self, x):
        return _Gather.apply(x, self.idx, self.inv)


class _SparseMM(torch.autograd.Function):
    """``S @ x`` with the transpose precomputed for the backward pass (as Healpix-STL-IA)."""

    @staticmethod
    def forward(ctx, x, S, St):
        ctx.St = St
        return torch.sparse.mm(S, x)

    @staticmethod
    def backward(ctx, g):
        return torch.sparse.mm(ctx.St, g.contiguous()), None, None


class Stencil(nn.Module):
    """Gathers the taps of a convolution at one nside: ``[B, C, npix] -> [B, C, P, npix]`` (P = taps).

    kind: ``'nb8'`` (pixel + 8 HEALPix neighbours, P = 9), ``'tangent'`` (ksz^2 bilinear taps on the tangent
    plane, sparse matrix), ``'faces'`` (no gather: the padded face images of :class:`FaceConv`)."""

    def __init__(self, nside, kind, ksz=3, gauge="phi"):
        super().__init__()
        self.nside, self.kind, self.npix = nside, kind, 12 * nside * nside
        if kind == "nb8":
            self.P = 9
            self.gather = IndexGather(geo.nb8_table(nside), self.npix)
        elif kind == "faces":
            self.P = 9
            pad = geo.face_pad_table(nside)                      # [12, n+2, n+2]
            self.gather = IndexGather(pad, self.npix)
            fn = geo.face_nest(nside).ravel()                     # face-flat position -> NESTED id
            self.register_buffer("nest_of_face", torch.as_tensor(np.argsort(fn)), persistent=False)
        elif kind == "tangent":
            self.P = ksz * ksz
            pix, w = geo.tangent_table(nside, ksz, gauge)
            self.register_buffer("cols", torch.as_tensor(pix.reshape(-1)), persistent=False)
            self.register_buffer("vals", torch.as_tensor(w.reshape(-1), dtype=torch.float32), persistent=False)
            self._csr = {}
        else:
            raise ValueError(f"unknown stencil {kind!r}")

    def matrices(self, device, dtype):
        """CSR ``S [npix P, npix]`` (row ``q P + p``: tap p of pixel q) and its transpose, cached per device."""
        key = (device, dtype)
        if key not in self._csr:
            n, P = self.npix, self.P
            rows = torch.arange(n * P, device=device).repeat_interleave(4)
            coo = torch.sparse_coo_tensor(torch.stack([rows, self.cols]), self.vals.to(dtype),
                                          (n * P, n)).coalesce()
            self._csr = {key: (coo.to_sparse_csr(), coo.t().coalesce().to_sparse_csr())}
        return self._csr[key]

    def forward(self, x):
        if self.kind == "nb8":
            return self.gather(x)                                  # [B, C, 9, n]
        if self.kind == "tangent":
            b, c, n = x.shape
            S, St = self.matrices(x.device, x.dtype)
            t = _SparseMM.apply(x.reshape(b * c, n).t().contiguous(), S, St)   # [n P, B C]
            return t.view(n, self.P, b, c).permute(2, 3, 1, 0)                 # [B, C, P, n]
        raise RuntimeError("the 'faces' stencil is applied by FaceConv")


class SphereConv(nn.Module):
    """Convolution on the sphere ``[B, cin, npix] -> [B, cout, npix]``, weight ``[cout, cin, P]``.

    The weight layout is shared by the three stencils: for ``'nb8'`` and ``'faces'`` slot ``(dx + 1) * 3 + (dy + 1)``
    is the offset ``(dx, dy)`` in the base-face frame, so ``'faces'`` and ``'nb8'`` with the same weights give the
    same output (``'faces'`` uses cuDNN on the 12 padded face images)."""

    def __init__(self, cin, cout, P=9):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(cout, cin, P))
        nn.init.kaiming_uniform_(self.weight.view(cout, cin * P), a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(cout))

    def forward(self, x, stencil):
        w = self.weight.to(x.dtype)
        if stencil.kind == "faces":
            b, c, _ = x.shape
            n = stencil.nside
            y = stencil.gather(x).view(b, c, 12, n + 2, n + 2).transpose(1, 2).reshape(b * 12, c, n + 2, n + 2)
            k = w.view(w.shape[0], c, 3, 3)
            y = F.conv2d(y, k, self.bias.to(x.dtype))                         # [B 12, cout, n, n]
            y = y.view(b, 12, -1, n * n).transpose(1, 2).reshape(b, -1, 12 * n * n)
            return y[..., stencil.nest_of_face]
        t = stencil(x)                                                         # [B, cin, P, n]
        b, c, P, n = t.shape
        out = torch.matmul(w.reshape(w.shape[0], c * P), t.reshape(b, c * P, n))
        return out + self.bias.to(x.dtype)[:, None]
