# The README example: train a SphereUNet to denoise a Gaussian map at nside 256 (supervised MSE).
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
