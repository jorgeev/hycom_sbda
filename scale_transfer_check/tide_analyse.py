"""Tables and figure for the internal tide through the video prior.

    python scale_transfer_check/tide_analyse.py <dir> [tag]

Reads ``<dir>/tide_video[_tag].npz`` (from ``tide_compute.py``). ``C`` is the semidiurnal complex
amplitude of ``ssh_nt`` from the 6-frame fit. Per band of physical wavelength and noise level:

* skill = 1 - |C_x - C_truth|^2 / |C_truth|^2, for the denoised window and for the noisy input
  (what the fit gives with no prior at all); 1 = perfect, 0 = no better than returning zero;
* amplitude kept = sqrt(|C_denoised|^2 / |C_truth|^2);
* pattern correlation between denoised and truth.

The band 140-250 km holds the mode-1 semidiurnal wave (~183 km), where the 6-frame fit is valid.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

D = sys.argv[1]
TAG = f"_{sys.argv[2]}" if len(sys.argv) > 2 else ""
r = np.load(os.path.join(D, f"tide_video{TAG}.npz"), allow_pickle=True)
N = 256; DXN = 1.8183302
sig = r["sigmas"]; edges = r["edges_km"]; nb = len(edges) - 1
bands = [f"{edges[k + 1]}-{edges[k]}" for k in range(nb)]
VARS = [v for v in ("native", "mean2", "skip2") if f"pt_{v}" in r.files]
MAIN = 1                                                                 # 140-250 km
HN = (np.outer(np.hanning(N), np.hanning(N)) ** 2).mean()
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
COL = {"native": "#257de0", "mean2": "#f47230", "skip2": "#00b894"}
NAME = {"native": "native 1.8 km (466 km tile)", "mean2": "2x block mean (931 km tile)", "skip2": "2x every 2nd pixel"}
rng = np.random.default_rng(0)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})

S = {}
for v in VARS:
    pt = r[f"pt_{v}"]; fr = r[f"tiles_{v}"][:, 0]; frames = np.unique(fr)
    g = lambda k: r[f"{k}_{v}"]
    tot = pt.sum(0)
    s = dict(amp_mm=1e3 * np.sqrt(pt.mean(0) / (N ** 4 * HN)),
             skill_d=1 - g("ed").sum(0) / tot, skill_n=1 - g("en").sum(0) / tot,
             kept=np.sqrt(g("pd").sum(0) / tot), corr=g("xd_re").sum(0) / np.sqrt(g("pd").sum(0) * tot),
             net_t=r[f"net_t_{v}"].sum(0) / tot, net_d=np.stack([g("net_d_e").sum(0), g("net_d_n").sum(0)]) / g("pd").sum(0))
    per_e = np.stack([g("ed")[fr == f].sum(0) for f in frames]); per_t = np.stack([pt[fr == f].sum(0) for f in frames])
    boot = []
    for _ in range(500):
        i = rng.integers(0, len(frames), len(frames))
        boot.append(1 - per_e[i].sum(0) / per_t[i].sum(0))
    s["ci"] = np.percentile(np.array(boot), [5, 95], axis=0)
    S[v] = s

print(f"video prior, {len(r['tiles_native'])} native / {len(r['tiles_mean2'])} subsampled tiles, {len(np.unique(r['tiles_native'][:, 0]))} windows")
print("truth: rms semidiurnal amplitude per band (mm), wavelength bands in km: " + ", ".join(bands))
for v in VARS:
    print(f"  {v:6s} " + " ".join(f"{a:7.2f}" for a in S[v]["amp_mm"]))
print("truth: net travel (east, north) in 140-250 km: " + "; ".join(
    f"{v} ({S[v]['net_t'][0, MAIN]:+.2f}, {S[v]['net_t'][1, MAIN]:+.2f})" for v in VARS))
for k in (0, 1, 2, 3):
    print(f"\nband {bands[k]} km" + ("   <- mode-1 semidiurnal wave" if k == MAIN else "") + ("   (below the fit's valid range)" if k >= 3 else ""))
    print("   sigma | " + " | ".join(f"{v}: skill denoised [5-95%]  noisy input  amp kept  corr" for v in VARS))
    for si, s_ in enumerate(sig):
        print(f"  {s_:6g} | " + " | ".join(
            f"{S[v]['skill_d'][si, k]:13.3f} [{S[v]['ci'][0, si, k]:.2f},{S[v]['ci'][1, si, k]:.2f}] {S[v]['skill_n'][si, k]:11.2f} "
            f"{S[v]['kept'][si, k]:8.2f} {S[v]['corr'][si, k]:6.2f}" for v in VARS))
print("\ndenoised: net north travel in 140-250 km per sigma (truth: "
      + ", ".join(f"{v} {S[v]['net_t'][1, MAIN]:+.2f}" for v in VARS) + ")")
for v in VARS:
    print(f"  {v:6s} " + " ".join(f"{a:+.2f}" for a in S[v]["net_d"][1, :, MAIN]))


# ---- example maps: the first box, band-passed 110-300 km on the full 931 km box -------------------
def mosaic(q):                                             # four native quadrants -> 512 x 512
    return np.block([[q[0], q[1]], [q[2], q[3]]])


def bandpass(c, dx, lo=110.0, hi=300.0):
    n = c.shape[0]; k = np.fft.fftfreq(n, dx); kr = np.hypot(*np.meshgrid(k, k))
    return np.fft.ifft2(np.fft.fft2(c - c.mean()) * ((kr >= 1 / hi) & (kr <= 1 / lo)))


have_maps = "native" in VARS and "mean2" in VARS and r["ex_t_native"].shape[0] == 4
if have_maps:
    tn = mosaic(r["ex_t_native"]); tm = r["ex_t_mean2"][0]
    print(f"\nlinearity check: |block mean of the native amplitude - amplitude of the block-mean field| max = "
          f"{np.abs(tn.reshape(N, 2, N, 2).mean((1, 3)) - tm).max() * 1e3:.2e} mm (amplitude rms {np.abs(tm).std() * 1e3:.1f} mm)")

fig = plt.figure(figsize=(16, 8.8))
gt = fig.add_gridspec(1, 3, top=0.90, bottom=0.55, left=0.05, right=0.985, wspace=0.24)
gb = fig.add_gridspec(1, 5, top=0.40, bottom=0.07, left=0.05, right=0.93, wspace=0.06)
ax = fig.add_subplot(gt[0, 0])
ax.axhline(0, color=INK2, lw=1); ax.axhline(1, color=INK2, lw=1)
for v in VARS:
    ax.fill_between(sig, S[v]["ci"][0, :, MAIN], S[v]["ci"][1, :, MAIN], color=COL[v], alpha=0.18, lw=0)
    ax.plot(sig, S[v]["skill_d"][:, MAIN], "o-", color=COL[v], lw=2, ms=4, label=NAME[v])
for v in VARS[:2]:
    ax.plot(sig, np.clip(S[v]["skill_n"][:, MAIN], -0.5, None), "--", color=COL[v], lw=1.2)
ax.plot([], [], "--", color=INK2, lw=1.2, label="same fit on the noisy input (no prior)")
ax.set_xscale("log"); ax.set_ylim(-0.5, 1.05); ax.set_xlabel("noise level sigma (model units)")
ax.set_ylabel("skill of the semidiurnal amplitude (1 = exact)")
ax.set_title(f"internal tide, {bands[MAIN]} km: does the prior keep it?", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax = fig.add_subplot(gt[0, 1])
ax.axhline(1, color=INK2, lw=1)
for v in VARS:
    ax.plot(sig, S[v]["kept"][:, MAIN], "o-", color=COL[v], lw=2, ms=4, label=NAME[v])
ax.set_xscale("log"); ax.set_ylim(0, 2); ax.set_xlabel("noise level sigma (model units)")
ax.set_ylabel("amplitude of denoised / amplitude of truth")
ax.set_title(f"amplitude kept, {bands[MAIN]} km", fontsize=10, loc="left")
ax = fig.add_subplot(gt[0, 2])
si = int(np.argmin(np.abs(sig - 0.2))); xb = np.arange(4)
ax.axhline(0, color=INK2, lw=1); ax.axhline(1, color=INK2, lw=1)
for v in VARS:
    ax.plot(xb, S[v]["skill_d"][si, :4], "o-", color=COL[v], lw=2, ms=4, label=NAME[v])
ax.set_xticks(xb); ax.set_xticklabels([f"{b} km" for b in bands[:4]]); ax.set_ylim(-1, 1.05)
ax.set_xlabel("wavelength band"); ax.set_ylabel("skill of the semidiurnal amplitude")
ax.set_title(f"skill by wavelength at sigma {sig[si]:g}", fontsize=10, loc="left")
for a in fig.axes:
    a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
if have_maps:
    exs = r["example_sigmas"]
    panels = [("truth", bandpass(tn, DXN))]
    for j, s_ in enumerate(exs):
        panels.append((f"native tiles, sigma {s_:g}", bandpass(mosaic(r["ex_d_native"][:, j]), DXN)))
        panels.append((f"2x subsampled, sigma {s_:g}", bandpass(r["ex_d_mean2"][0, j], 2 * DXN)))
    vmax = 1e3 * np.percentile(np.abs(panels[0][1].real), 99.5)
    for j, (title, c) in enumerate(panels[:5]):
        ax = fig.add_subplot(gb[0, j])
        im = ax.imshow(1e3 * c.real, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=[0, 931, 0, 931])
        ax.set_title(title, fontsize=8.5, loc="left"); ax.set_xticks([0, 400, 800]); ax.set_yticks([0, 400, 800] if j == 0 else [])
        ax.set_xlabel("km"); ax.tick_params(length=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, cax=fig.add_axes([0.94, 0.09, 0.008, 0.29]))
    cb.set_label("mm", fontsize=8); cb.outline.set_visible(False)
    fig.text(0.05, 0.445, "One 931 km box: semidiurnal sea level (cosine part), wavelengths 110-300 km. "
             "Truth, and the window after one denoiser call (native panels: four tiles side by side).", fontsize=9.5, color=INK)
fig.suptitle("Internal tide through the video prior: semidiurnal amplitude of truth, noisy input and denoised window", fontsize=11, x=0.05, ha="left", y=0.975)
fig.savefig(os.path.join(D, f"fig_tide_video{TAG}.png"), dpi=130)
print("\nwrote", os.path.join(D, f"fig_tide_video{TAG}.png"))
