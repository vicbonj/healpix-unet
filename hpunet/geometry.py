"""Index tables of the convolutions on the HEALPix NESTED grid (numpy, built once per nside).

* :func:`nb8_table`: the pixel and its 8 HEALPix neighbours, slot ``(dx + 1) * 3 + (dy + 1)`` for the offset
  ``(dx, dy)`` in the face frame ``(ix, iy)`` of the central pixel; a missing neighbour (the 24 corner pixels at
  the 8 vertices where only 3 base faces meet) is replaced by the pixel itself.
* :func:`face_pad_table`: the 12 base faces as ``(nside + 2) x (nside + 2)`` images whose 1-pixel ring is read
  from :func:`nb8_table`, so that a 3 x 3 ``Conv2d`` on them is exactly the ``nb8`` convolution.
* :func:`tangent_table`: the stencil of Healpix-STL-IA / STL (J.-M. Delouis): ``k x k`` taps on the tangent plane
  of every pixel (spacing: the pixel size), oriented by a gauge, each tap the bilinear interpolation of 4 pixels
  (``healpy.get_interp_weights``).
"""

from functools import lru_cache

import healpy as hp
import numpy as np


def _check_nside(nside):
    if nside < 1 or nside & (nside - 1):
        raise ValueError(f"nside must be a power of 2, got {nside}")


@lru_cache(maxsize=None)
def _healpy_slot_offsets():
    """(dx, dy) in the face frame of the central pixel of the 8 outputs of ``hp.get_all_neighbours``."""
    nside = 8
    p = hp.xyf2pix(nside, 3, 4, 0, nest=True)
    nb = hp.get_all_neighbours(nside, p, nest=True)
    x, y, f = hp.pix2xyf(nside, nb, nest=True)
    assert np.all(f == 0)
    return tuple(zip((x - 3).tolist(), (y - 4).tolist()))


@lru_cache(maxsize=None)
def nb8_table(nside):
    """``int64 [9, npix]``: NESTED id of the neighbour in slot ``(dx + 1) * 3 + (dy + 1)`` of every pixel
    (slot 4 is the pixel itself; a missing neighbour is the pixel itself)."""
    _check_nside(nside)
    npix = 12 * nside * nside
    ids = np.arange(npix)
    nb = hp.get_all_neighbours(nside, ids, nest=True)          # [8, npix], -1 if missing
    out = np.empty((9, npix), dtype=np.int64)
    out[4] = ids
    for k, (dx, dy) in enumerate(_healpy_slot_offsets()):
        out[(dx + 1) * 3 + (dy + 1)] = np.where(nb[k] < 0, ids, nb[k])
    return out


@lru_cache(maxsize=None)
def face_nest(nside):
    """``int64 [12, nside, nside]``: NESTED id of the face-image pixel ``[f, ix, iy]``."""
    _check_nside(nside)
    ix, iy = np.meshgrid(np.arange(nside), np.arange(nside), indexing="ij")
    f = np.broadcast_to(np.arange(12)[:, None, None], (12, nside, nside))
    return hp.xyf2pix(nside, np.broadcast_to(ix, f.shape), np.broadcast_to(iy, f.shape), f, nest=True).astype(np.int64)


@lru_cache(maxsize=None)
def face_pad_table(nside):
    """``int64 [12, nside + 2, nside + 2]``: NESTED ids of every base face padded by 1 pixel. A ring pixel at
    ``(i, j)`` is the nb8 neighbour, in the direction ``(i - ic, j - jc)``, of the nearest face pixel ``(ic, jc)``:
    the padded 3 x 3 convolution reads exactly the nb8 stencil of every pixel."""
    n = nside
    tab = nb8_table(nside)
    r = np.arange(-1, n + 1)
    ii, jj = np.meshgrid(r, r, indexing="ij")
    ic, jc = np.clip(ii, 0, n - 1), np.clip(jj, 0, n - 1)
    slot = (ii - ic + 1) * 3 + (jj - jc + 1)
    fn = face_nest(nside)
    return tab[slot[None], fn[:, ic, jc]]


def _tangent_basis(theta, phi, gauge):
    """Unit normal and the two in-plane axes of the kernel at every pixel."""
    ct, st, cp, sp = np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)
    n = np.stack([st * cp, st * sp, ct], -1)
    e_th = np.stack([ct * cp, ct * sp, -st], -1)
    e_ph = np.stack([-sp, cp, np.zeros_like(phi)], -1)
    if gauge == "phi":
        return n, e_th, e_ph
    if gauge == "cosmo":            # rotation about the normal by -phi (north) / +phi (south), as STL
        a = np.where(theta > np.pi / 2, phi, -phi)[:, None]
        ca, sa = np.cos(a), np.sin(a)
        return n, ca * e_th + sa * e_ph, -sa * e_th + ca * e_ph
    raise ValueError(f"gauge must be 'phi' or 'cosmo', got {gauge!r}")


@lru_cache(maxsize=None)
def tangent_table(nside, ksz=3, gauge="phi", chunk=1 << 18):
    """Bilinear stencil on the tangent plane of every pixel.

    Returns ``pix int64 [npix, ksz^2, 4]`` and ``w float64 [npix, ksz^2, 4]``. Tap ``p = a * ksz + b`` sits at
    ``(a - ksz // 2, b - ksz // 2)`` pixel sizes along the two axes of the gauge (``'phi'``: e_theta, e_phi;
    ``'cosmo'``: the STL gauge), at the angular distance of the offset on the sphere (as STL: tap direction
    ``cos(r) n + sin(r) (cos(t) e1 + sin(t) e2)``)."""
    _check_nside(nside)
    npix = 12 * nside * nside
    g = np.arange(ksz) - ksz // 2
    aa, bb = np.meshgrid(g, g, indexing="ij")
    res = np.sqrt(4 * np.pi / npix)
    r, t = (np.hypot(aa, bb) * res).ravel(), np.arctan2(bb, aa).ravel()
    p = ksz * ksz
    pix = np.empty((npix, p, 4), dtype=np.int64)
    w = np.empty((npix, p, 4), dtype=np.float64)
    for s in range(0, npix, chunk):
        e = min(s + chunk, npix)
        theta, phi = hp.pix2ang(nside, np.arange(s, e), nest=True)
        n, e1, e2 = _tangent_basis(theta, phi, gauge)
        v = (np.cos(r)[None, :, None] * n[:, None]
             + np.sin(r)[None, :, None] * (np.cos(t)[None, :, None] * e1[:, None] + np.sin(t)[None, :, None] * e2[:, None]))
        th, ph = hp.vec2ang(v.reshape(-1, 3))
        pp, ww = hp.get_interp_weights(nside, th, ph, nest=True)       # [4, M]
        pix[s:e] = pp.T.reshape(e - s, p, 4)
        w[s:e] = ww.T.reshape(e - s, p, 4)
    return pix, w
