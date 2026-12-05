"""Figure for the velocity check on the SBDA sequences.

    python internal_tide_check/sda_uv_plot.py <out dir>      # after sda_uv_compute.py and sda_uv_analyse.py
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = sys.argv[1]
RUN = sys.argv[2] if len(sys.argv) > 2 else "tide_nt_sda_nocap"      # only used in the figure title
S = json.load(open(f"{OUT}/sda_uv_summary.json"))
d = np.load(f"{OUT}/sda_uv_amplitudes.npz")
LENS = (6, 12, 24); LO = 140; N = 256; DX = 1.8183302
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
REAL, CTRL, GUID, MEAN = INK, "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(15, 12.2))
gt = fig.add_gridspec(2, 3, top=0.925, bottom=0.40, left=0.075, right=0.985, wspace=0.24, hspace=0.34)
gb = fig.add_gridspec(1, 4, top=0.295, bottom=0.045, left=0.075, right=0.93, wspace=0.08)
x = np.arange(3)
ROW = {"train": "training dates", "val": "validation dates"}
g = lambda split, T, s, k: S[f"{split}_{T}_{LO}_{s}"][k]
vel = lambda split, T, s: np.hypot(g(split, T, s, "uag"), g(split, T, s, "vag"))
for r, split in enumerate(("train", "val")):
    # amplitude relative to the real fit
    ax = fig.add_subplot(gt[r, 0])
    for s, col in (("free", CTRL), ("all", GUID)):
        ax.plot(x, [vel(split, T, s) / vel(split, T, "truth") for T in LENS], "o-", color=col, lw=2, ms=4)
        ax.plot(x, [g(split, T, s, "eta_mm") / g(split, T, "truth", "eta_mm") for T in LENS], "o--", color=col, lw=1.6, ms=3.5)
    ax.axhline(1, color=INK, lw=1); ax.set_ylim(0, 2.8)
    ax.set_ylabel(f"{ROW[split]}\namplitude / real amplitude")
    if r == 0:
        ax.set_title("semidiurnal amplitude, 140-260 km", fontsize=10, loc="left")
        ax.plot([], [], "-", color=INK2, lw=2, label="velocity"); ax.plot([], [], "--", color=INK2, lw=1.6, label="sea level")
        ax.plot([], [], "s", color=CTRL, label="unguided control"); ax.plot([], [], "s", color=GUID, label="guided")
        ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    # coherence with own sea level
    ax = fig.add_subplot(gt[r, 1])
    for s, col, lab in (("truth", REAL, "real, same fit"), ("free", CTRL, "unguided control"), ("all", GUID, "guided")):
        ax.plot(x, [g(split, T, s, "coh") for T in LENS], "o-", color=col, lw=2, ms=4, label=lab)
    ax.plot(x, [S[f"{split}_{T}_{LO}_null"] for T in LENS], "o--", color="#a8a8a8", lw=1.5, ms=3.5, label="guided, sea level of another sequence (null)")
    ax.set_ylim(0, 1.0); ax.set_ylabel("coherence")
    if r == 0:
        ax.set_title("does the velocity match the wave in its own sea level?", fontsize=10, loc="left")
    else:
        ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.05))
    # pattern correlation with the true wave
    ax = fig.add_subplot(gt[r, 2])
    k = lambda T: S[f"{split}_{T}_{LO}_skill_truth"]
    for nm, ls, lw in (("velocity", "-", 2), ("sea level", "--", 1.6)):
        ax.plot(x, [np.mean(k(T)[nm]["free"]) for T in LENS], "o" + ls, color=CTRL, lw=lw, ms=4)
        ax.plot(x, [np.mean(k(T)[nm]["all"]) for T in LENS], "o" + ls, color=GUID, lw=lw, ms=4)
        ax.plot(x, [np.mean(k(T)[nm]["all_mean"]) for T in LENS], "o" + ls, color=MEAN, lw=lw, ms=4)
    ax.axhline(0, color=INK, lw=1); ax.set_ylim(-0.2, 0.7); ax.set_ylabel("pattern correlation")
    if r == 0:
        ax.set_title("does it match the real wave of that date?", fontsize=10, loc="left")
        ax.plot([], [], "s", color=CTRL, label="control members"); ax.plot([], [], "s", color=GUID, label="guided members")
        ax.plot([], [], "s", color=MEAN, label="guided ensemble mean")
        ax.plot([], [], "-", color=INK2, lw=2, label="velocity"); ax.plot([], [], "--", color=INK2, lw=1.6, label="sea level")
        ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
for ax in fig.axes:
    ax.set_xticks(x); ax.set_xticklabels(["first 6 h", "first 12 h", "24 h"]); ax.set_xlim(-0.25, 2.25)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)

# ---- maps: 24 h fit of the northward velocity, band-passed, real against the guided ensemble mean
kx = np.fft.fftfreq(N, DX); KX, KY = np.meshgrid(kx, kx); KR = np.hypot(KX, KY)
yy, xx = np.mgrid[0:N, 0:N]; A = np.stack([np.ones(N * N), xx.ravel(), yy.ravel()], 1); PA = np.linalg.pinv(A)


def bandpass(c, lo=110.0, hi=300.0):
    v = c.reshape(-1).astype(np.complex128); v = v - A @ (PA @ v)
    return np.fft.ifft2(np.fft.fft2(v.reshape(N, N)) * ((KR >= 1 / hi) & (KR <= 1 / lo)))


panels = []
for split in ("train", "val"):
    c = np.array(S[f"{split}_24_{LO}_skill_truth"]["velocity"]["all_mean"]); i = int(np.argsort(c)[len(c) // 2])   # median sequence
    panels += [(f"{ROW[split]}: real", d[f"{split}_24_truth"][2, i]),
               (f"{ROW[split]}: guided mean, r = {c[i]:+.2f}", d[f"{split}_24_all"][2, i].mean(0))]
bp = [bandpass(c) for _, c in panels]; vmax = 1e2 * max(np.percentile(np.abs(bp[j].real), 99.5) for j in (0, 2))
for j, ((title, _), c) in enumerate(zip(panels, bp)):
    ax = fig.add_subplot(gb[0, j])
    im = ax.imshow(1e2 * c.real, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=[0, N * DX, 0, N * DX])
    ax.set_title(title, fontsize=9, loc="left"); ax.set_xticks([0, 200, 400]); ax.set_yticks([0, 200, 400] if j == 0 else [])
    ax.set_xlabel("km"); ax.tick_params(length=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
cb = fig.colorbar(im, cax=fig.add_axes([0.94, 0.075, 0.008, 0.19])); cb.set_label("cm/s", fontsize=8); cb.outline.set_visible(False)
fig.text(0.075, 0.335, "Semidiurnal northward ageostrophic velocity (cosine part, 24 h fit, wavelengths 110-300 km): the sequence with the median "
         "correlation of each set.\nNo velocity is observed in these runs.", fontsize=9.5, color=INK, va="top")
fig.suptitle(f"Internal tide in the ageostrophic velocities of the SBDA sequences ({RUN}, 256-pixel patches, 8 sequences x 8 members)",
             fontsize=11, x=0.075, ha="left", y=0.975)
fig.savefig(f"{OUT}/fig_internal_tide_velocity_sda.png", dpi=120)
print("wrote", f"{OUT}/fig_internal_tide_velocity_sda.png")
