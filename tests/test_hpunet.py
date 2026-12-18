import healpy as hp
import numpy as np
import pytest
import torch

from hpunet import PatchUNet, SphereUNet, face_pad_table, nb8_table, nest2ring, ring2nest, tangent_table
from hpunet import cut_patches, patch_index, uncut_patches
from hpunet.ops import IndexGather

torch.manual_seed(0)
NS = 16
NPIX = 12 * NS * NS
CONVS = ["nb8", "faces", "tangent"]


def _maps(b=2, c=1, nside=NS, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, c, 12 * nside * nside, generator=g, dtype=torch.float64)


def _randomise_heads(net):
    for name, p in net.named_parameters():
        if "head" in name:
            torch.nn.init.normal_(p, std=0.1)


# --- index tables -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("nside", [1, 2, 4, 16])
def test_nb8_table(nside):
    tab = nb8_table(nside)
    npix = 12 * nside * nside
    assert tab.shape == (9, npix) and tab.min() >= 0 and tab.max() < npix
    assert np.array_equal(tab[4], np.arange(npix))
    nb = hp.get_all_neighbours(nside, np.arange(npix), nest=True)
    assert np.array_equal(np.sort(np.delete(tab, 4, 0), 0), np.sort(np.where(nb < 0, np.arange(npix), nb), 0))
    if nside >= 2:   # 8 three-face vertices x 3 corner pixels lack one neighbour
        assert (nb < 0).sum() == 24
    # interior pixel: slot (dx + 1) * 3 + (dy + 1) is the offset (dx, dy) in the face frame
    if nside >= 4:
        p = hp.xyf2pix(nside, 1, 2, 5, nest=True)
        x, y, f = hp.pix2xyf(nside, tab[:, p], nest=True)
        assert np.all(f == 5)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                k = (dx + 1) * 3 + dy + 1
                assert (x[k], y[k]) == (1 + dx, 2 + dy)


def test_face_pad_table():
    pad = face_pad_table(NS)
    assert pad.shape == (12, NS + 2, NS + 2)
    inner = pad[:, 1:-1, 1:-1]
    assert np.array_equal(np.sort(inner.ravel()), np.arange(NPIX))


@pytest.mark.parametrize("gauge", ["phi", "cosmo"])
def test_tangent_table(gauge):
    pix, w = tangent_table(8, 3, gauge)
    assert pix.shape == (768, 9, 4)
    np.testing.assert_allclose(w.sum(-1), 1, atol=1e-10)
    # centre tap: the pixel itself
    c = (w[:, 4] * (pix[:, 4] == np.arange(768)[:, None])).sum(-1)
    np.testing.assert_allclose(c, 1, atol=1e-6)


def test_patch_index_roundtrip():
    m = np.random.default_rng(0).standard_normal((3, NPIX))
    for margin in (0, 4):
        p = cut_patches(m, 2, margin)
        assert p.shape == (3, 48, 8 + 2 * margin, 8 + 2 * margin)
        np.testing.assert_array_equal(uncut_patches(p, margin), m)
    idx = patch_index(NS, 2, 4)
    # the margin pixels are real neighbouring pixels: within ~2 pixel sizes of the extrapolated grid step
    v = np.stack(hp.pix2vec(NS, idx, nest=True), -1)
    step = np.linalg.norm(v[:, 1:] - v[:, :-1], axis=-1)
    assert step.max() < 3 * hp.nside2resol(NS)


def test_ring_nest():
    m = np.random.default_rng(1).standard_normal(NPIX)
    np.testing.assert_array_equal(nest2ring(ring2nest(m)), m)
    np.testing.assert_array_equal(ring2nest(m), hp.reorder(m, r2n=True))
    t = torch.as_tensor(m)
    assert torch.equal(nest2ring(ring2nest(t)), t)


# --- operators ----------------------------------------------------------------------------------------------------

def test_gather_backward():
    idx = nb8_table(4)
    g = IndexGather(idx, 192)
    x = torch.randn(2, 3, 192, dtype=torch.float64, requires_grad=True)
    w = torch.randn(2, 3, 9, 192, dtype=torch.float64)
    a, = torch.autograd.grad((g(x) * w).sum(), x)
    b, = torch.autograd.grad((x[..., torch.as_tensor(idx)] * w).sum(), x)
    torch.testing.assert_close(a, b)


def test_faces_equals_nb8():
    a = SphereUNet(NS, 2, conv="nb8", levels=3).double()
    _randomise_heads(a)
    b = SphereUNet(NS, 2, conv="faces", levels=3).double()
    b.load_state_dict(a.state_dict())
    x = _maps(c=2)
    torch.testing.assert_close(a(x), b(x))


def test_tangent_matches_stlia():
    stlia = pytest.importorskip("stlia.unet")
    lev = stlia.SphereLevel(NS, 3, "phi", "cpu")
    pix, w = tangent_table(NS, 3, "phi")
    x = torch.randn(NPIX, 2, dtype=torch.float64)
    ref = torch.sparse.mm(lev.S.to(torch.float64), x).view(NPIX, 9, 2)     # STL tap order: (row i, col j) = (e2, e1)
    perm = [j * 3 + i for i in range(3) for j in range(3)]                    # our tap (a, b) = (e1, e2)
    ours = (x[torch.as_tensor(pix)] * torch.as_tensor(w)[..., None]).sum(2)
    torch.testing.assert_close(ours, ref[:, perm], atol=1e-5, rtol=1e-5)


# --- networks -----------------------------------------------------------------------------------------------------

def _nets(in_ch=1, outs=None, **kw):
    for conv in CONVS:
        yield conv, SphereUNet(NS, in_ch, outs, levels=3, channels=[8, 16, 16], conv=conv, **kw)
    for core in ("block", "sepnet"):
        yield f"patch-{core}", PatchUNet(NS, in_ch, outs, nside_cut=2, margin=4, levels=3, channels=[8, 16, 16],
                                         core=core, **kw)


@pytest.mark.parametrize("norm", ["group", "pixel", "none"])
def test_identity_at_init_and_shapes(norm):
    for name, net in _nets(2, norm=norm):
        x = _maps(c=2).float()
        assert torch.equal(net(x), x), name
    for name, net in _nets(1, norm=norm):
        x = _maps(c=1)[:, 0]
        u = net(x)
        assert u.shape == x.shape and u.dtype == x.dtype and torch.equal(u, x), name


def test_multi_decoder_shapes():
    for name, net in _nets(3, outs=[3, 4, 1]):
        x = _maps(c=3).float()
        out = net(x)
        assert [o.shape for o in out] == [x.shape, (2, 4, NPIX), (2, 1, NPIX)], name
        assert torch.equal(out[0], x) and not out[1].any(), name
    net = SphereUNet(NS, 2, outs=1, levels=2, residual=[1])
    x = _maps(c=2).float()
    assert torch.equal(net(x), x[:, [1]])
    with pytest.raises(ValueError):
        SphereUNet(NS, 2, outs=3, residual=[0, 1])


def test_gradient_flow():
    for name, net in _nets(1):
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        x = _maps(c=1).float()
        y = torch.randn_like(x)
        for step in range(2):
            opt.zero_grad()
            loss = ((net(x) - y) ** 2).mean()
            loss.backward()
            if step == 0:     # heads at zero: only they get a gradient
                assert all(p.grad.abs().sum() > 0 for n, p in net.named_parameters() if "head" in n), name
            opt.step()
        dead = [n for n, p in net.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()
                or p.grad.abs().sum() == 0]
        assert not dead, (name, dead)


def test_scale_equivariance():
    """With scale='std' and the residual output, u(a d) = a u(d) for a > 0."""
    for name, net in _nets(1):
        _randomise_heads(net)
        x = _maps(c=1).float()
        torch.testing.assert_close(net(3.0 * x), 3.0 * net(x), rtol=1e-4, atol=1e-4, msg=name)
