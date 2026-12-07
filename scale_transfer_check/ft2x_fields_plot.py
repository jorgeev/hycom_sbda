"""Example fields: native and 2x fine-tuned pair on the same noisy 2x tile, and their internal-tide maps.

    python scale_transfer_check/ft2x_fields_plot.py <native dir> <ft dir> <step> <out dir> [tile]

Figure 1 (``fig_fields_<step>.png``): for one 2x block-mean tile (931 km) and frame 0, per noise level:
truth, the noisy input, the native pair's denoised field, the fine-tuned pair's, and the two errors; one
figure per channel listed in CH. Reads ``denoise_video_fields_native.npz`` and
``denoise_video_fields_ft2x_s<step>.npz`` from ``<ft dir>`` (ft2x_fields*.spec) and rebuilds the clean and
noisy inputs from ``<native dir>/inputs/inputs_video.npz`` with the noise denoise_compute.py drew.
Figure 2 (``fig_tide_maps_<step>.png``): the semidiurnal amplitude fitted on the 6 frames (real part,
band 100-260 km) of the example tile saved by tide_compute.py, truth and both pairs at sigma 0.2 and 1.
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

NAT, FT, STEP, OUT = sys.argv[1:5]
TI = int(sys.argv[5]) if len(sys.argv) > 5 else 0
N = 256; DX = 2 * 1.8183302
STD = {"ssh_nt": (0.2646, 1e3, "mm"), "sst": (0.7293, 1, "degC"), "uag": (0.175, 1e2, "cm/s")}
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 8.5, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
os.makedirs(OUT, exist_ok=True)

z = np.load(os.path.join(NAT, "inputs", "inputs_video.npz"), allow_pickle=True)
ext = [0, N * DX, 0, N * DX]
FIELDS = os.path.exists(os.path.join(FT, f"denoise_video_fields_ft2x_s{STEP}.npz"))
if not FIELDS:
    print("no saved fields for this step: tide maps only")
if FIELDS:
    fn = np.load(os.path.join(FT, "denoise_video_fields_native.npz"), allow_pickle=True)
    ff = np.load(os.path.join(FT, f"denoise_video_fields_ft2x_s{STEP}.npz"), allow_pickle=True)
    assert np.array_equal(fn["tiles_mean2"], ff["tiles_mean2"])
    names = json.loads(str(fn["vars"])); sig = fn["sigmas"]
    f, b, q, y, x = fn["tiles_mean2"][TI]
    x0 = cut(z["x"][f], y, x, "mean2", q).astype(np.float32)                     # (T, C, N, N)
    mask = cut(z["mask"], y, x, "mean2", q) if "mask" in z.files else np.ones((N, N))
    t, c = x0.shape[:2]
    lo, j = (TI // 2) * 2, TI % 2                                                 # batch 2 in the spec
    noisy = []
    for s in sig:
        g = torch.Generator().manual_seed(int(np.random.SeedSequence([0, VARIANTS.index("mean2"), lo + j, int(round(s * 1e4))])
                                              .generate_state(1, np.uint64)[0] % (2 ** 63 - 1)))
        noisy.append(x0 + s * torch.randn((t, c, N, N), generator=g).numpy())
    ext = [0, N * DX, 0, N * DX]
    land = np.where(np.asarray(mask) > 0.5, np.nan, 1.0)
    for ch in ("ssh_nt", "sst", "uag"):
        k = names.index(ch); sd, mul, unit = STD[ch]
        tr = x0[0, k] * sd * mul
        vm = np.nanpercentile(np.abs(tr), 99)
        ve = max(np.nanpercentile(np.abs(fn["d_mean2"][TI, si_, 0, k] * sd * mul - tr), 99) for si_ in range(len(sig)))
        fig, axs = plt.subplots(len(sig), 6, figsize=(15.5, 2.65 * len(sig) + 0.9))
        fig.subplots_adjust(left=0.04, right=0.97, top=0.9, bottom=0.1, wspace=0.08, hspace=0.32)
        for si, s in enumerate(sig):
            dn = fn["d_mean2"][TI, si, 0, k] * sd * mul; dfd = ff["d_mean2"][TI, si, 0, k] * sd * mul
            panels = [(tr, "truth", vm, "RdBu_r"), (noisy[si][0, k] * sd * mul, f"noisy input (sigma {s:g})", vm, "RdBu_r"),
                      (dn, "native prior", vm, "RdBu_r"), (dfd, f"fine-tuned (step {STEP})", vm, "RdBu_r"),
                      (dn - tr, "native prior - truth", ve, "PuOr_r"), (dfd - tr, "fine-tuned - truth", ve, "PuOr_r")]
            for ci, (a, ttl, v, cm) in enumerate(panels):
                ax = axs[si, ci]
                im = ax.imshow(a, origin="lower", extent=ext, cmap=cm, vmin=-v, vmax=v)
                ax.imshow(land, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=2)
                rms = f", rms {np.sqrt(np.mean(a ** 2)):.3g}" if ci >= 4 else ""
                ax.set_title(ttl + rms, fontsize=8.5, loc="left")
                ax.set_xticks([]); ax.set_yticks([])
            axs[si, 0].set_ylabel(f"sigma {s:g}", fontsize=9)
        for ci, (v, cm) in enumerate(((vm, "RdBu_r"), (ve, "PuOr_r"))):
            cax = fig.add_axes([0.04 + 0.62 * ci, 0.045, 0.25, 0.012])
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-v, v), cmap=cm), cax=cax, orientation="horizontal")
            cb.set_label(f"{ch} anomaly [{unit}]" if ci == 0 else f"error [{unit}]", fontsize=8.5); cb.outline.set_visible(False)
        when = np.datetime64(int(z["time_unix"][f][0]), "s")
        fig.suptitle(f"{ch}: one denoiser call on a 2x block-mean tile (931 km, 3.64 km cells), frame 0 of {when}; "
                     "same noise for both priors. Grey: island (not used)", fontsize=10.5, y=0.975)
        p = os.path.join(OUT, f"fig_fields_{ch}_step{STEP}.png"); fig.savefig(p, dpi=120, facecolor="white"); plt.close(fig)
        print("wrote", p)

# --- tide maps from the saved example tile of tide_compute.py
tn = np.load(os.path.join(NAT, "tide_video.npz"), allow_pickle=True)
tf = np.load(os.path.join(FT, f"tide_video_ft2x_s{STEP}.npz"), allow_pickle=True)
exs = tf["example_sigmas"]
kx = np.fft.fftfreq(N, DX); KX, KY = np.meshgrid(kx, kx); KR = np.hypot(KX, KY); band = (KR >= 1 / 260) & (KR < 1 / 100)
bp = lambda C: np.fft.ifft2(np.fft.fft2(C - C.mean()) * band).real * 0.2646 * 1e3
tru = bp(tn["ex_t_mean2"][0]); assert np.allclose(tn["ex_t_mean2"][0], tf["ex_t_mean2"][0])
vm = np.percentile(np.abs(tru), 99)
fig, axs = plt.subplots(1, 1 + 2 * len(exs), figsize=(3.1 * (1 + 2 * len(exs)), 3.6))
fig.subplots_adjust(left=0.02, right=0.98, top=0.78, bottom=0.12, wspace=0.08)
panels = [(tru, "truth")]
for i, s in enumerate(exs):
    panels += [(bp(tn["ex_d_mean2"][0, i]), f"native prior, sigma {s:g}"), (bp(tf["ex_d_mean2"][0, i]), f"fine-tuned, sigma {s:g}")]
for ax, (a, ttl) in zip(axs, panels):
    ax.imshow(a, origin="lower", extent=ext, cmap="RdBu_r", vmin=-vm, vmax=vm)
    cc = np.sum(a * tru) / np.sqrt(np.sum(a ** 2) * np.sum(tru ** 2))
    ax.set_title(ttl + ("" if ttl == "truth" else f"\ncorrelation with truth {cc:.2f}"), fontsize=8.5, loc="left")
    ax.set_xticks([]); ax.set_yticks([])
cax = fig.add_axes([0.35, 0.06, 0.3, 0.03])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-vm, vm), cmap="RdBu_r"), cax=cax, orientation="horizontal")
cb.set_label("semidiurnal sea-level amplitude, real part, 100-260 km [mm]", fontsize=8.5); cb.outline.set_visible(False)
fig.suptitle("Internal tide fitted on the 6 denoised frames of one 2x tile (931 km): truth, native prior, fine-tuned prior "
             f"(step {STEP})", fontsize=10.5, y=0.97)
p = os.path.join(OUT, f"fig_tide_maps_step{STEP}.png"); fig.savefig(p, dpi=120, facecolor="white"); print("wrote", p)
