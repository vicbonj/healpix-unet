# healpix-unet

U-Nets on the HEALPix sphere in PyTorch, with the convolution techniques we have used for CMB and foreground map
processing as options:

| `conv` | operator | speed | edges |
|---|---|---|---|
| `SphereUNet(conv='nb8')` | the pixel and its 8 HEALPix neighbours, one weight per slot of the base-face frame | medium | kernel orientation follows each base face; 24 pixels at the 8 three-face vertices lack one neighbour (the pixel itself is used) |
| `SphereUNet(conv='faces')` (default) | the same operator, computed with cuDNN on the 12 base-face images padded by 1 pixel | fast (2x `nb8`, 1/4 of its memory) | identical to `nb8` (same weights, same output) |
| `SphereUNet(conv='tangent')` | `ksz x ksz` taps on the tangent plane of every pixel, bilinear interpolation, oriented by a gauge (`'phi'`: along e_theta, e_phi; `'cosmo'`: the STL gauge) | slow | none: one operator everywhere |
| `PatchUNet` | the sphere cut into `12 nside_cut^2` square patches along the face axes, with a margin of real sky, and a 2D U-Net | fast (cuDNN) | margins approximate near the 8 three-face vertices; only the patch centres are written back |

All networks take NESTED maps `[B, in_ch, npix]`, go down the NESTED pyramid by the mean of the 4 children and back up
by copying each parent to its children, with skip connections. They return `u = d - s * r(d / s)` (residual output,
`s` = std of each input map) with the last layer at zero, so an untrained network is the identity.

This package is based on [Healpix-STL-IA](https://github.com/jmdelouis/Healpix-STL-IA) by Jean-Marc Delouis, which
introduced the tangent-plane stencil, the face convolutions and the NESTED-pyramid U-Net for HEALPix maps. The code
was rewritten here; the tangent stencil is tested against Healpix-STL-IA (see [NOTICE](NOTICE)).

## Install

```bash
pip install git+https://github.com/vicbonj/healpix-unet
```

Requires `numpy`, `torch >= 2.0` and `healpy`. The examples also need `matplotlib`.

## Example: denoising a map at nside 256

A Gaussian map with C_l ~ l^-2 plus white noise at pixel signal-to-noise 1. Supervised training: the MSE between the
network output and the clean map. ([examples/quickstart.py](examples/quickstart.py))

```python
import healpy as hp
import numpy as np
import torch

from hpunet import SphereUNet, nest2ring, ring2nest

nside = 256
lmax = 3 * nside - 1
cl = np.zeros(lmax + 1)
cl[2:] = np.arange(2, lmax + 1) ** -2.0


def sky(seed):
    """A Gaussian map with C_l ~ l^-2, unit std, NESTED ordering."""
    np.random.seed(seed)
    m = hp.synfast(cl, nside, lmax=lmax, new=True)
    return ring2nest(m / m.std())


dev = "cuda" if torch.cuda.is_available() else "cpu"
train = torch.tensor(np.stack([sky(k) for k in range(16)]), dtype=torch.float32, device=dev)[:, None]  # [16, 1, npix]

net = SphereUNet(nside, in_ch=1, conv="faces").to(dev)      # u = d - r(d): the identity before training
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
for it in range(1000):
    s = train[torch.randint(len(train), (4,))]
    d = s + torch.randn_like(s)                               # white noise, pixel signal-to-noise 1
    loss = ((net(d) - s) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

s = torch.tensor(sky(1000), dtype=torch.float32, device=dev)[None, None]   # a map not seen in training
d = s + torch.randn_like(s)
with torch.no_grad():
    u = net(d)
print(f"MSE noisy {((d - s) ** 2).mean().item():.3f}, denoised {((u - s) ** 2).mean().item():.3f}")
u_ring = nest2ring(u[0, 0].cpu().numpy())                     # back to RING for healpy
```

This is [examples/quickstart.py](examples/quickstart.py). It takes 11 minutes on an A100 and prints

```
MSE noisy 0.997, denoised 0.184
```

The exact value depends on the test map and the noise draw. The Wiener filter, the optimum here, gives about 0.2.

## Comparison of the methods

[examples/denoise.py](examples/denoise.py) trains every network on the same task and compares it with the Wiener filter
`C_l / (C_l + N_l)` (the optimal estimator for a Gaussian field), on a Gaussian field and on a non-Gaussian
(lognormal) one:

```bash
python examples/denoise.py --out=denoise_out        # nside 256, both fields, all methods
python examples/denoise.py --quick                  # nside 32, a few steps, runs on a CPU
```

Results at nside 256: 32 training maps, 2000 Adam steps of batch 4 (lr 1e-3, cosine decay), fresh noise at every
step, MSE on a test map not seen in training. Signal and noise both have unit variance (pixel S/N 1). One A100 80 GB.

| method | MSE gaussian | MSE lognormal | parameters | ms / training step | ms / forward | peak GPU memory |
|---|---|---|---|---|---|---|
| noisy | 1.0000 | 1.0000 | | | | |
| Wiener | 0.2000 | 0.2454 | | | | |
| `SphereUNet(conv='nb8')` | 0.2004 | 0.1318 | 906,561 | 1185 | 62 | 51 GB |
| `SphereUNet(conv='faces')` | 0.2009 | 0.1317 | 906,561 | 586 | 43 | 14 GB |
| `SphereUNet(conv='tangent')` | 0.2000 | 0.1313 | 906,561 | 1354 | 205 | 54 GB |
| `PatchUNet(core='block')` | 0.2002 | 0.1316 | 906,561 | 389 | 80 | 30 GB |
| `PatchUNet(core='sepnet')` | 0.2029 | 0.1357 | 357,152 | 130 | 14 | 11 GB |

- **Gaussian field**: every network reaches the Wiener filter, the optimum, to within 0.5% (`sepnet`, with 2.5 times
  fewer parameters: 1.4%).
- **Lognormal field**: the Wiener filter is no longer optimal and every network beats it by 46%. The four
  architectures with the same blocks agree to within 0.4%; the tangent stencil is marginally the best.
- **No face-edge or patch-seam artefact** is visible in the residuals, including around a vertex where three base faces
  meet (the figure below is centred on one).
- **Speed and memory**: `faces` computes exactly `nb8` (same weights, same outputs) with cuDNN `Conv2d`, 2 times
  faster and with a quarter of the memory: prefer it for training. `PatchUNet` is the fastest per step for the same
  network.

![maps](docs/maps.png)

Residual power spectra `C_l(u - s)` (the curves of the five networks overlap):

![spectra](docs/spectra.png)

## Options

```python
SphereUNet(nside, in_ch=1, outs=None, levels=4, channels=None, conv="faces", ksz=3, gauge="phi",
           nconv=2, norm="group", slope=0.2, residual="auto", scale="std")
PatchUNet(nside, in_ch=1, outs=None, nside_cut=None, margin=None, levels=4, channels=None,
          core="block", nconv=2, norm="group", slope=0.2, residual="auto", scale="std")
```

- `in_ch`: input maps (1 for a scalar map, 2 for Q, U, 2F for F frequencies...).
- `outs`: outputs per decoder. One shared encoder and one decoder per entry: `outs=[2, 4, 3]` gives three decoders
  and `net(d)` returns a list of three tensors; `outs=9` is one shared decoder. Default `[in_ch]`.
- `levels`, `channels`: depth of the pyramid (nside down to nside / 2^(levels-1)) and channels per level
  (default 32, 64, 96, 128).
- `nconv`: convolutions per block (each followed by the norm and a LeakyReLU of slope `slope`).
- `norm`: `'group'` (GroupNorm with gcd(8, c) groups, over the whole map: on patches too, the statistics are those of
  the map, not of each patch), `'pixel'` (over the channels of every pixel), `'none'`.
- `residual`: input channels from which the first decoder is subtracted, `u = d[:, residual] - s * r`. `'auto'`
  (default): all inputs when `outs[0] == in_ch`, otherwise no residual (the outputs are then the raw heads, in units
  of the scaled input). Other decoders are always raw heads, initialised at zero.
- `scale`: input scale `s`: `'std'` (std of every input map, computed at each call), a number or one number per
  channel, or `None` (1).
- `conv='tangent'` only: `ksz` (kernel size) and `gauge` (`'phi'` or `'cosmo'`).
- `PatchUNet`: `nside_cut` (patches are the pixels of this resolution; default: 128 x 128 patches), `margin` (default
  2^(levels+1), 32 for 4 levels; `n + 2 margin` must be divisible by 2^(levels-1)), `core='block'` (the blocks of
  `SphereUNet` with 3 x 3 `Conv2d`, reflect padding) or `core='sepnet'` (odd network: no bias, asinh activation,
  residual blocks, strided convolutions down, bilinear up, `channels[0]` doubled at every level, no norm).

Helpers: `ring2nest`, `nest2ring` (numpy or torch), `cut_patches`, `uncut_patches`, `patch_index` (numpy), and the
index tables `nb8_table`, `face_pad_table`, `tangent_table`.

### Which convolution?

- **Polarisation (Q, U)**: use `conv='tangent'` (gauge `'phi'`). Q and U are defined in the (e_theta, e_phi) frame of
  every pixel; the `phi` gauge orients the kernel in that same frame everywhere (singular only at the poles). With
  `nb8`/`faces` the kernel follows the (ix, iy) axes of each base face, so it turns relative to the Q/U frame from
  face to face, and jumps across face edges.
- **Scalar maps**: `nb8` or `faces`: identical outputs, `faces` is 2 times faster and needs a quarter of the memory
  (see the comparison: no loss at face edges).
- **Patches**: cuDNN 2D convolutions on large patches; the margin brings real sky to the patch borders, and the
  patch seams are where the margin is not enough.

## Tests

```bash
pip install pytest
pytest tests
```

They check the neighbour tables, `faces == nb8` with the same weights, the tangent stencil against Healpix-STL-IA
(when `stlia` is importable), identity at initialisation, shapes with several decoders, scale equivariance, gradient
flow and the custom gather backward against autograd.

## Credits and license

Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).

- Healpix-STL-IA, J.-M. Delouis, <https://github.com/jmdelouis/Healpix-STL-IA> (Apache 2.0): tangent-plane stencil,
  face convolutions, NESTED-pyramid U-Net with residual output.
- The `nb8` neighbour stencil follows NNhealpix (Krachmalnicoff & Tomasi 2019, A&A 628, A129).
- Patches with a margin of real sky and SepNet: V. Bonjean (CMB / dust component separation).
- HEALPix (Gorski et al. 2005) through [healpy](https://github.com/healpy/healpy).
