"""Denoising a HEALPix map with every network of the package, against the Wiener filter.

Signal: a Gaussian field with C_l ~ l^-2 (l >= 2), or the lognormal field exp(g) built from it (non-Gaussian), at unit
pixel std; white noise of std 1 (pixel signal-to-noise 1). Training is supervised: MSE between the network output
and the clean map, a bank of training maps with a new noise draw at every step. The test map and its noise are not in
the bank. The Wiener filter C_l / (C_l + N_l), with C_l measured on the training maps, is the best linear estimator
(optimal for the Gaussian field).

    python examples/denoise.py                         # nside 256, both fields, all methods (GPU: ~1 h)
    python examples/denoise.py --quick                 # nside 32, a few steps (CPU check)
    python examples/denoise.py --methods=nb8 --fields=gaussian --steps=500
    python examples/denoise.py --merge=out_gaussian,out_lognormal --out=out_all   # one table and figure

Writes <out>/results.json, results.md (the table), maps.npz (RING maps), maps.png, spectra.png.
"""

import argparse
import json
import os
import time

import healpy as hp
import numpy as np
import torch

from hpunet import PatchUNet, SphereUNet, nest2ring, ring2nest

METHODS = {
    "nb8": lambda ns: SphereUNet(ns, conv="nb8"),
    "faces": lambda ns: SphereUNet(ns, conv="faces"),
    "tangent": lambda ns: SphereUNet(ns, conv="tangent"),
    "patch": lambda ns: PatchUNet(ns, core="block"),
    "patch-sepnet": lambda ns: PatchUNet(ns, core="sepnet", channels=[16, 32, 64, 128], nconv=1),
}

ap = argparse.ArgumentParser()
ap.add_argument("--nside", type=int, default=256)
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--ntrain", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--methods", default=",".join(METHODS))
ap.add_argument("--fields", default="gaussian,lognormal")
ap.add_argument("--out", default="denoise_out")
ap.add_argument("--quick", action="store_true", help="nside 32, 30 steps")
ap.add_argument("--merge", default="", help="comma-separated output dirs of earlier runs: merge them, no training")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()
if args.quick:
    args.nside, args.steps, args.ntrain = 32, 30, 4
NS, dev = args.nside, args.device
npix, lmax = 12 * NS * NS, 3 * NS - 1
os.makedirs(args.out, exist_ok=True)
t0 = time.time()
log = lambda s: print(f"[{time.time() - t0:7.1f} s] {s}", flush=True)

ell = np.arange(lmax + 1)
cl = np.zeros(lmax + 1)
cl[2:] = ell[2:] ** -2.0


def field(kind, seed):
    """Clean map (RING, unit std) of the field `kind`."""
    np.random.seed(seed)
    g = hp.synfast(cl, NS, lmax=lmax, new=True)
    g /= g.std()
    m = np.exp(g) if kind == "lognormal" else g
    return (m - m.mean()) / m.std()


def wiener(d, cl_s, sigma):
    """Wiener filter of the RING map d."""
    nl = sigma ** 2 * 4 * np.pi / npix
    w = np.where(cl_s > 0, cl_s / (cl_s + nl), 0.0)
    return hp.alm2map(hp.almxfl(hp.map2alm(d, lmax=lmax, iter=3), w), NS, lmax=lmax)


def train(name, bank, test_d):
    torch.manual_seed(0)
    net = METHODS[name](NS).to(dev)
    nparam = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr / 100)
    g = torch.Generator(device=dev).manual_seed(1)
    sync = torch.cuda.synchronize if dev.startswith("cuda") else (lambda: None)
    if dev.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    times = []
    for it in range(args.steps):
        sync()
        t = time.time()
        s = bank[torch.randint(len(bank), (args.batch,), device=dev, generator=g)]
        d = s + torch.randn(s.shape, device=dev, generator=g)
        loss = ((net(d) - s) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        sync()
        times.append(time.time() - t)
        if it % max(1, args.steps // 10) == 0 or it == args.steps - 1:
            log(f"  {name} step {it}: train MSE {loss.item():.4f}")
    net.eval()
    with torch.no_grad():
        x = torch.as_tensor(test_d, device=dev, dtype=torch.float32)[None]
        net(x)
        sync()
        t = time.time()
        u = net(x)
        sync()
        t_fwd = time.time() - t
    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.startswith("cuda") else float("nan")
    return u[0].cpu().numpy(), dict(params=nparam, step_s=float(np.median(times[5:] or times)), forward_s=t_fwd,
                                    gpu_mem_gb=mem)


results, maps = {}, {}
methods = [m for m in args.methods.split(",") if m]
if args.merge:
    for src in args.merge.split(","):
        r = json.load(open(f"{src}/results.json"))
        NS, npix = r["args"]["nside"], 12 * r["args"]["nside"] ** 2
        lmax, args.steps, args.batch, dev = 3 * NS - 1, r["args"]["steps"], r["args"]["batch"], r["args"]["device"]
        z = np.load(f"{src}/maps.npz")
        for kind, res in r["results"].items():
            results[kind] = res
            maps[kind] = {c: z[f"{kind}_{c}"].astype(np.float64) for c in res if f"{kind}_{c}" in z}
            maps[kind]["truth"] = z[f"{kind}_truth"].astype(np.float64)
    ell = np.arange(lmax + 1)
for kind in ([] if args.merge else [f for f in args.fields.split(",") if f]):
    log(f"{kind}: {args.ntrain} training maps + 1 test map at nside {NS}")
    bank_r = np.stack([field(kind, 100 + k) for k in range(args.ntrain)])
    s_r = field(kind, 7)
    d_r = s_r + np.random.default_rng(8).standard_normal(npix)
    cl_s = np.mean([hp.anafast(m, lmax=lmax) for m in bank_r], 0)
    bank = torch.as_tensor(ring2nest(bank_r), device=dev, dtype=torch.float32)
    res = {"noisy": dict(mse=float(np.mean((d_r - s_r) ** 2)))}
    out = {"truth": s_r, "noisy": d_r}
    w = wiener(d_r, cl_s, 1.0)
    res["wiener"] = dict(mse=float(np.mean((w - s_r) ** 2)))
    out["wiener"] = w
    log(f"{kind}: MSE noisy {res['noisy']['mse']:.4f}, Wiener {res['wiener']['mse']:.4f}")
    for name in methods:
        u_n, info = train(name, bank, ring2nest(d_r))
        u = nest2ring(u_n)
        res[name] = dict(mse=float(np.mean((u - s_r) ** 2)), **info)
        out[name] = u
        log(f"{kind} {name}: test MSE {res[name]['mse']:.4f} (Wiener {res['wiener']['mse']:.4f}), "
            f"{info['step_s'] * 1e3:.0f} ms/step, {info['params']} parameters")
    results[kind], maps[kind] = res, out

json.dump(dict(args=vars(args), results=results), open(f"{args.out}/results.json", "w"), indent=1)
if not args.merge:
    np.savez(f"{args.out}/maps.npz", **{f"{k}_{c}": m.astype(np.float32) for k, o in maps.items() for c, m in o.items()})

# table
lines = [f"nside {NS}, {args.steps} steps of batch {args.batch}, device {dev}; MSE on the test map "
         f"(noise variance 1, signal variance 1)", "",
         "| method | " + " | ".join(f"MSE {k}" for k in results) + " | parameters | ms / training step | ms / forward |",
         "|---|" + "---|" * (len(results) + 3)]
first = next(iter(results.values()))
for name in ["noisy", "wiener"] + methods:
    r0 = first[name]
    row = [f"{results[k][name]['mse']:.4f}" for k in results]
    extra = ([f"{r0['params']:,}", f"{r0['step_s'] * 1e3:.0f}", f"{r0['forward_s'] * 1e3:.0f}"]
             if "params" in r0 else ["", "", ""])
    lines.append(f"| {name} | " + " | ".join(row + extra) + " |")
open(f"{args.out}/results.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)

# figures
import matplotlib                                                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402

# zoom on a vertex where 3 base faces meet (lon 0, lat asin(2/3)): edges and vertex show up there
fov, xs = 30.0, 200
rot, reso = (0.0, np.degrees(np.arcsin(2 / 3))), fov * 60 / xs
cols = ["truth", "noisy", "wiener"] + methods
fig, axes = plt.subplots(2 * len(maps), len(cols), figsize=(2.2 * len(cols), 4.6 * len(maps)), squeeze=False)
for i, (kind, out) in enumerate(maps.items()):
    for j, c in enumerate(cols):
        img = hp.gnomview(out[c], rot=rot, reso=reso, xsize=xs, return_projected_map=True, no_plot=True)
        ax = axes[2 * i, j]
        ax.imshow(img, origin="lower", cmap="RdBu_r", vmin=-3, vmax=3)
        ax.set_title(f"{c}" if c in ("truth", "noisy") else f"{c}\nMSE {results[kind][c]['mse']:.3f}", fontsize=8)
        ax.axis("off")
        ax = axes[2 * i + 1, j]
        if c != "truth":
            r = hp.gnomview(out[c] - out["truth"], rot=rot, reso=reso, xsize=xs, return_projected_map=True,
                            no_plot=True)
            ax.imshow(r, origin="lower", cmap="RdBu_r", vmin=-1.5, vmax=1.5)
            ax.set_title("residual", fontsize=8)
        ax.axis("off")
    axes[2 * i, 0].text(-0.15, 0.5, kind, transform=axes[2 * i, 0].transAxes, rotation=90, va="center",
                        ha="right", fontsize=10)
fig.suptitle(f"Denoising at nside {NS}: {fov:.0f} deg patch centred on a 3-face vertex "
             f"(maps -3..3, residuals -1.5..1.5)", fontsize=10)
fig.tight_layout()
fig.savefig(f"{args.out}/maps.png", dpi=110)

# residual spectra: fixed categorical order (method -> colour), one axis per field
palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
fig, axes = plt.subplots(1, len(maps), figsize=(5.5 * len(maps), 4), squeeze=False)
for ax, (kind, out) in zip(axes[0], maps.items()):
    ls = ell[2:]
    ax.loglog(ls, hp.anafast(out["truth"], lmax=lmax)[2:], color="#262626", lw=2, label="signal")
    ax.loglog(ls, hp.anafast(out["noisy"] - out["truth"], lmax=lmax)[2:], color="#9c9c9c", lw=2, label="noise")
    for k, c in enumerate(["wiener"] + methods):
        ax.loglog(ls, hp.anafast(out[c] - out["truth"], lmax=lmax)[2:], color=palette[k], lw=2, label=c)
    ax.set_xlabel("multipole l")
    ax.set_ylabel("C_l of the residual (u - s)")
    ax.set_title(kind, fontsize=10)
    ax.grid(alpha=0.25, lw=0.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0, -1].legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(f"{args.out}/spectra.png", dpi=110)
log(f"written {args.out}/results.json, results.md, maps.png, spectra.png")
