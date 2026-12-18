"""Square patches of a HEALPix map along the base-face axes, with a margin of real sky.

Every pixel of ``nside_cut`` (NESTED) is a patch of ``n x n`` pixels, ``n = nside / nside_cut``:
``patch[i, j]`` = pixel ``(cx n + i, cy n + j)`` of the base face (``cx, cy``: face coordinates of the coarse pixel).
With ``margin`` m, the patch is extended by m pixels on each side. Inside the base face the margin is exact (face
coordinates). Beyond a face edge, the patch grid is extrapolated linearly on the sphere from its border pixels
(one-sided step), and the pixel containing that point is used: continuous everywhere, approximate (a few duplicated
pixels) only near the 8 vertices where 3 base faces meet.
"""

from functools import lru_cache

import healpy as hp
import numpy as np


@lru_cache(maxsize=8)
def patch_index(nside, nside_cut, margin=0, nest=True, chunk=256):
    """``int64 [12 nside_cut^2, n + 2m, n + 2m]``: pixel id (NESTED, or RING if ``nest=False``) of every patch
    pixel."""
    n = nside // nside_cut
    if n * nside_cut != nside:
        raise ValueError("nside_cut must divide nside")
    ncoarse = 12 * nside_cut * nside_cut
    ne = n + 2 * margin
    idx = np.empty((ncoarse, ne, ne), dtype=np.int64)
    cx, cy, cf = hp.pix2xyf(nside_cut, np.arange(ncoarse), nest=True)
    r = np.arange(-margin, n + margin)
    ii, jj = np.meshgrid(r, r, indexing="ij")
    ai, aj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    for s in range(0, ncoarse, chunk):
        e = min(s + chunk, ncoarse)
        c = e - s
        ix = cx[s:e, None, None] * n + ii[None]
        iy = cy[s:e, None, None] * n + jj[None]
        f = np.broadcast_to(cf[s:e, None, None], ix.shape)
        inside = (ix >= 0) & (ix < nside) & (iy >= 0) & (iy < nside)
        block = np.empty(ix.shape, dtype=np.int64)
        block[inside] = hp.xyf2pix(nside, ix[inside], iy[inside], f[inside], nest=nest)
        out = ~inside
        if out.any():
            fi = np.broadcast_to(cf[s:e, None, None], (c, n, n))
            pin = hp.xyf2pix(nside, cx[s:e, None, None] * n + ai[None], cy[s:e, None, None] * n + aj[None], fi,
                             nest=True)
            V = np.stack(hp.pix2vec(nside, pin, nest=True), -1)            # [c, n, n, 3]
            if n == 1:
                raise ValueError("a margin beyond the face needs patches of at least 2 pixels")
            g_top, g_bot = V[:, 0] - V[:, 1], V[:, -1] - V[:, -2]           # outward one-sided steps
            g_lft, g_rgt = V[:, :, 0] - V[:, :, 1], V[:, :, -1] - V[:, :, -2]
            pc, pi, pj = np.nonzero(out)
            i, j = pi - margin, pj - margin
            ic, jc = np.clip(i, 0, n - 1), np.clip(j, 0, n - 1)
            v = V[pc, ic, jc].copy()
            v += np.maximum(-i, 0)[:, None] * g_top[pc, jc] + np.maximum(i - (n - 1), 0)[:, None] * g_bot[pc, jc]
            v += np.maximum(-j, 0)[:, None] * g_lft[pc, ic] + np.maximum(j - (n - 1), 0)[:, None] * g_rgt[pc, ic]
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            block[pc, pi, pj] = hp.vec2pix(nside, v[:, 0], v[:, 1], v[:, 2], nest=nest)
        idx[s:e] = block
    return idx


def cut_patches(maps, nside_cut, margin=0, nest=True):
    """Maps ``[..., npix]`` -> patches ``[..., 12 nside_cut^2, n + 2m, n + 2m]`` (numpy)."""
    maps = np.asarray(maps)
    return maps[..., patch_index(hp.npix2nside(maps.shape[-1]), nside_cut, margin, nest)]


def uncut_patches(patches, margin=0, nest=True):
    """Patches ``[..., 12 nside_cut^2, n + 2m, n + 2m]`` -> maps ``[..., npix]`` from the central parts (numpy)."""
    patches = np.asarray(patches)
    ncoarse, ne = patches.shape[-3], patches.shape[-1]
    n = ne - 2 * margin
    nside_cut = hp.npix2nside(ncoarse)
    idx = patch_index(nside_cut * n, nside_cut, margin, nest)[:, margin:margin + n, margin:margin + n]
    out = np.zeros(patches.shape[:-3] + (12 * (nside_cut * n) ** 2,), dtype=patches.dtype)
    out[..., idx] = patches[..., margin:margin + n, margin:margin + n]
    return out
