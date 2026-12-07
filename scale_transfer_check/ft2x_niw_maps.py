"""Example maps and hodographs of the near-inertial turning in one 2x tile: truth, noisy input, native and
fine-tuned pair.

    python scale_transfer_check/ft2x_niw_maps.py <native dir> <raw dir> <niw_video.npz> <step> <out dir> [tile]

Reads ``denoise_video_niwfields_{native,ft2x_s<step>}.npz`` from ``<raw dir>`` (specs niw_fields_native /
ft2x_niw_fields: 2x tiles of the first two windows, sigma 1 / 2 / 5, denoised windows saved), rebuilds
the clean and noisy windows (same noise as denoise_compute.py) and cuts the 97 h near-inertial fit of
``niw_truth.py``. Default tile: the one of window 1 (window 0's fit has only 52 h) with the largest
near-inertial energy at 25-250 km.

Figure 1 ``fig_niw_maps_step<step>.png``: change of the ageostrophic velocity over the window,
dw = w(last hour) - w(first hour), w = uag + i vag, band-passed to 25-250 km (where the pairs
differ; above 250 km every case keeps the wave). Colour: the eastward part; titles: correlation with
the truth's dw (both components) and, for the truth, with the 97 h fit's dw.
Figure 2 ``fig_niw_hodo_step<step>.png``: the 6-hour path of the band-passed velocity (window mean
removed) at the three points where the fit is strongest, sigma 2 and 5.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiles import VARIANTS, cut  # noqa: E402

NAT, RAW, NIW, STEP, OUT = sys.argv[1:6]
N = 256; DX = 2 * 1.8183302; OMEGA = 7.2921e-5; BAND = (25, 250)
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 8.5, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
os.makedirs(OUT, exist_ok=True)

fn = np.load(os.path.join(RAW, "denoise_video_niwfields_native.npz"), allow_pickle=True)
ff = np.load(os.path.join(RAW, f"denoise_video_niwfields_ft2x_s{STEP}.npz"), allow_pickle=True)
tl = fn["tiles_mean2"]; assert np.array_equal(tl, ff["tiles_mean2"])
names = json.loads(str(fn["vars"])); sig = fn["sigmas"]; iu, iv = names.index("uag"), names.index("vag")
z = np.load(os.path.join(NAT, "inputs", "inputs_video.npz"), allow_pickle=True); std = z["std"]
zn = np.load(NIW, allow_pickle=True)
kx = np.fft.fftfreq(N, DX); KX, KY = np.meshgrid(kx, kx); KR = np.hypot(KX, KY)
bp_mask = (KR >= 1 / BAND[1]) & (KR <= 1 / BAND[0])
bp = lambda a: np.fft.ifft2(np.fft.fft2(a, axes=(-2, -1)) * bp_mask, axes=(-2, -1))   # complex in, complex out
vel = lambda a: a[:, iu] * std[iu] + 1j * a[:, iv] * std[iv]                           # (T, C, N, N) -> (T, N, N) m/s
ni_of = lambda r: cut(zn["w_ni"][r[0]], r[3], r[4], "mean2", r[2])
if len(sys.argv) > 6:
    TI = int(sys.argv[6])
else:
    cand = [i for i, r in enumerate(tl) if r[0] == 1]
    TI = max(cand, key=lambda i: float((np.abs(bp(ni_of(tl[i]))) ** 2).sum()))
f, b, q, y, x = tl[TI]
print(f"tile {TI}: window {f}, box {b}, origin ({y}, {x})")
x0 = cut(z["x"][f], y, x, "mean2", q).astype(np.float32)
t, c = x0.shape[:2]
bs = 2; lo, j = (TI // bs) * bs, TI % bs                                               # batch 2 in the specs
noisy = []
for s in sig:
    g = torch.Generator().manual_seed(int(np.random.SeedSequence([0, VARIANTS.index("mean2"), lo + j, int(round(s * 1e4))])
                                          .generate_state(1, np.uint64)[0] % (2 ** 63 - 1)))
    noisy.append(x0 + s * torch.randn((t, c, N, N), generator=g).numpy())
# the rebuilt noise must reproduce the saved denoised windows' inputs: check through the stored MSE of a channel
mse_chk = [float(np.mean((fn["d_mean2"][TI, si] - x0) ** 2)) for si in range(len(sig))]
print("denoised-vs-clean MSE per sigma (native pair)", np.round(mse_chk, 4).tolist(),
      "stored", np.round(fn["mse_mean2"][TI].mean(-1), 4).tolist())
lat = np.load(os.path.join(NAT, "inputs", "lat_video.npy")).astype(np.float64)
fr = 2 * OMEGA * np.sin(np.deg2rad(cut(lat, y, x, "mean2", q))) * 3600.0

wt = bp(vel(x0)); wni = bp(ni_of(tl[TI]))
dw = lambda w: (w[-1] - w[0]) * 100                                                    # cm/s


def corr(a, r):
    return float(np.real(np.vdot(r, a)) / np.sqrt(np.vdot(a, a).real * np.vdot(r, r).real))


dt, dn_ = dw(wt), dw(wni)
vm = np.percentile(np.abs(dt.real), 99.5)
ve = np.percentile(np.abs((dw(bp(vel(fn["d_mean2"][TI, -1]))) - dt).real), 99.5)       # native error at the largest sigma
ext = [0, N * DX, 0, N * DX]
fig, axs = plt.subplots(len(sig), 7, figsize=(17.5, 2.6 * len(sig) + 1.0))
fig.subplots_adjust(left=0.035, right=0.985, top=0.86, bottom=0.12, wspace=0.07, hspace=0.38)
for si, s in enumerate(sig):
    dd_n = dw(bp(vel(fn["d_mean2"][TI, si]))); dd_f = dw(bp(vel(ff["d_mean2"][TI, si]))); dd_i = dw(bp(vel(noisy[si])))
    panels = [(dn_, "97 h near-inertial fit", vm, "RdBu_r"), (dt, "truth", vm, "RdBu_r"),
              (dd_i, f"noisy input (sigma {s:g})", vm, "RdBu_r"), (dd_n, "native prior", vm, "RdBu_r"),
              (dd_f, f"fine-tuned (step {STEP})", vm, "RdBu_r"),
              (dd_n - dt, "native - truth", ve, "PuOr_r"), (dd_f - dt, "fine-tuned - truth", ve, "PuOr_r")]
    for ci, (a, ttl, v, cm) in enumerate(panels):
        ax = axs[si, ci]
        ax.imshow(a.real, origin="lower", extent=ext, cmap=cm, vmin=-v, vmax=v)
        if ci in (2, 3, 4):
            ttl += f"\ncorr. with truth {corr(a, dt):.2f}"
        elif ci >= 5:
            ttl += f"\nrms {np.sqrt(np.mean(np.abs(a) ** 2)):.2f} cm/s"
        elif ci == 1:
            ttl += f"\ncorr. with the 97 h fit {corr(dt, dn_):.2f}"
        ax.set_title(ttl, fontsize=8, loc="left"); ax.set_xticks([]); ax.set_yticks([])
    axs[si, 0].set_ylabel(f"sigma {s:g}", fontsize=9)
for ci, (v, cm, lab) in enumerate(((vm, "RdBu_r", "change of uag over the 5 hours, 25-250 km [cm/s]"), (ve, "PuOr_r", "error [cm/s]"))):
    cax = fig.add_axes([0.06 + 0.6 * ci, 0.055, 0.25, 0.012])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-v, v), cmap=cm), cax=cax, orientation="horizontal")
    cb.set_label(lab, fontsize=8.5); cb.outline.set_visible(False)
when = np.datetime64(int(z["time_unix"][f][0]), "s")
fig.suptitle(f"Near-inertial turning in one 2x tile (931 km), window from {when}: change of the ageostrophic velocity "
             f"between the first and last hour, wavelengths {BAND[0]}-{BAND[1]} km\n"
             "colour = eastward part; correlations use both components. Same noise for both priors.", fontsize=10.5, y=0.975)
p = os.path.join(OUT, f"fig_niw_maps_step{STEP}.png"); fig.savefig(p, dpi=115, facecolor="white"); plt.close(fig); print("wrote", p)

# --- hodographs at the three strongest fit points (20 cells from the edges, 60 cells apart), sigma 2 and 5
mag = (np.abs(wni) ** 2).mean(0); mag[:20] = mag[-20:] = 0; mag[:, :20] = mag[:, -20:] = 0; pts = []
for _ in range(3):
    k = np.unravel_index(np.argmax(mag), mag.shape); pts.append(k)
    yy, xx = np.ogrid[:N, :N]; mag[(yy - k[0]) ** 2 + (xx - k[1]) ** 2 < 60 ** 2] = 0
hs = [i for i, s in enumerate(sig) if s in (2.0, 5.0)]
fig, axs = plt.subplots(len(hs), 3, figsize=(12, 3.9 * len(hs) + 0.9))
fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.07, hspace=0.4, wspace=0.3)
for r, si in enumerate(hs):
    cases = ((bp(vel(noisy[si])), "noisy input", "#b5b5b5", ".:"), (wni, "97 h near-inertial fit", INK, "o--"),
             (wt, "truth", "#257de0", "o-"), (bp(vel(fn["d_mean2"][TI, si])), "native prior", "#f47230", "s-"),
             (bp(vel(ff["d_mean2"][TI, si])), f"fine-tuned (step {STEP})", "#00b894", "D-"))
    for cidx, (py, px) in enumerate(pts):
        ax = axs[r, cidx]
        for w, lab, col, st in cases:
            h = w[:, py - 2:py + 3, px - 2:px + 3].mean((1, 2)); h = (h - h.mean()) * 100
            ax.plot(h.real, h.imag, st, color=col, lw=1.6, ms=4, label=lab)
            ax.plot(h.real[0], h.imag[0], "o", color=col, ms=7, mfc="white")
        ax.set_aspect("equal", "datalim"); ax.axhline(0, color="#e3e3e3", lw=0.8); ax.axvline(0, color="#e3e3e3", lw=0.8)
        ax.set_xlabel("uag [cm/s]"); ax.set_ylabel("vag [cm/s]")
        ax.set_title(f"sigma {sig[si]:g}, point {cidx + 1} ({px * DX:.0f}, {py * DX:.0f} km), "
                     f"inertial period {2 * np.pi / fr[py, px]:.1f} h", fontsize=8.5, loc="left")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.905))
fig.suptitle(f"Ageostrophic velocity over the 6 hours at the three strongest near-inertial points ({BAND[0]}-{BAND[1]} km, "
             "window mean removed, 5x5 cells)\nopen circle = first hour; a clockwise arc is the near-inertial turning",
             fontsize=10, y=0.975)
p = os.path.join(OUT, f"fig_niw_hodo_step{STEP}.png"); fig.savefig(p, dpi=120, facecolor="white"); print("wrote", p)
