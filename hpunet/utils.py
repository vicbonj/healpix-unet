"""RING <-> NESTED reordering of maps ``[..., npix]`` (numpy arrays or torch tensors)."""

import healpy as hp
import numpy as np


def _perm(npix, to_nest):
    nside = hp.npix2nside(npix)
    return hp.nest2ring(nside, np.arange(npix)) if to_nest else hp.ring2nest(nside, np.arange(npix))


def ring2nest(m):
    """RING map(s) ``[..., npix]`` -> NESTED."""
    p = _perm(m.shape[-1], True)
    return m[..., p] if isinstance(m, np.ndarray) else m[..., __import__("torch").as_tensor(p, device=m.device)]


def nest2ring(m):
    """NESTED map(s) ``[..., npix]`` -> RING."""
    p = _perm(m.shape[-1], False)
    return m[..., p] if isinstance(m, np.ndarray) else m[..., __import__("torch").as_tensor(p, device=m.device)]
