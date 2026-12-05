"""Tables and figure for the internal tide in the ageostrophic velocities through the video prior.

    python scale_transfer_check/tide_uv_analyse.py <dir> [tag]

Reads ``<dir>/tide_uv_video[_tag].npz`` (from ``tide_uv_compute.py``) and, when present,
``<dir>/tide_video.npz`` (sea level, same tiles and noise). ``C`` is the semidiurnal complex
amplitude of (uag, vag) from the 6-frame fit. Per band of physical wavelength and noise level:

* skill = 1 - |C_x - C_truth|^2 / |C_truth|^2 for the denoised window and for the noisy input;
* amplitude kept and pattern correlation of the denoised velocity;
* coherence of the velocity with the linear-wave velocity predicted from the SAME window's sea
  level, the two-term fit velocity = a x along + b x across (wave: 1, 1), and the rotary ratio.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = sys.argv[1]
TAG = f"_{sys.argv[2]}" if len(sys.argv) > 2 else ""
r = np.load(os.path.join(D, f"tide_uv_video{TAG}.npz"), allow_pickle=True)
eta = np.load(os.path.join(D, "tide_video.npz"), allow_pickle=True) if os.path.exists(os.path.join(D, "tide_video.npz")) and not TAG else None
N = 256; DXN = 1.8183302
sig = r["sigmas"]; edges = r["edges_km"]; nb = len(edges) - 1
bands = [f"{edges[k + 1]}-{edges[k]}" for k in range(nb)]
VARS = [v for v in ("native", "mean2", "skip2") if f"t_v_{v}" in r.files]
MAIN = 1
HN = (np.outer(np.hanning(N), np.hanning(N)) ** 2).mean()
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
COL = {"native": "#257de0", "mean2": "#f47230", "skip2": "#00b894"}
NAME = {"native": "native 1.8 km (466 km tile)", "mean2": "2x block mean (931 km tile)", "skip2": "2x every 2nd pixel"}
rng = np.random.default_rng(0)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def consistency(g, p):
    """coherence with the own-sea-level prediction, two-term coefficients, rotary ratio, net north."""
    v = g(f"{p}_v").sum(0).sum(-2); pp = g(f"{p}_pp").sum(0); xp = g(f"{p}_xp").sum(0)
    aa, bb, ab, ay, by = (g(f"{p}_{k}").sum(0) for k in ("aa", "bb", "ab", "ay", "by"))
    det = aa * bb - np.abs(ab) ** 2
    return dict(coh=np.abs(xp) / np.sqrt(v * pp), gain=np.abs(xp) / pp, a=((bb * ay - ab * by) / det).real, b=((aa * by - np.conj(ab) * ay) / det).real,
                rot=g(f"{p}_cw").sum(0) / g(f"{p}_acw").sum(0), nn=g(f"{p}_nn").sum(0) / v, ne=g(f"{p}_ne").sum(0) / v)


S = {}
for v in VARS:
    g = lambda k, v=v: r[f"{k}_{v}"]
    tv = g("t_v"); fr = r[f"tiles_{v}"][:, 0]; frames = np.unique(fr)
    tot = tv.sum((0, 1))
    s = dict(amp=1e2 * np.sqrt(tv.mean(0) / (N ** 4 * HN)),
             skill_d=1 - g("d_e").sum((0, 2)) / tot, skill_n=1 - g("n_e").sum((0, 2)) / tot,
             kept=np.sqrt(g("d_v").sum((0, 2)) / tot), corr=g("d_x").sum((0, 2)).real / np.sqrt(g("d_v").sum((0, 2)) * tot),
             t=consistency(g, "t"), d=consistency(g, "d"), n=consistency(g, "n"))
    per_e = np.stack([g("d_e")[fr == f].sum((0, 2)) for f in frames]); per_t = np.stack([tv[fr == f].sum((0, 1)) for f in frames])
    boot = []
    for _ in range(500):
        i = rng.integers(0, len(frames), len(frames))
        boot.append(1 - per_e[i].sum(0) / per_t[i].sum(0))
    s["ci"] = np.percentile(np.array(boot), [5, 95], axis=0)
    if eta is not None and f"pt_{v}" in eta.files and np.array_equal(eta["sigmas"], sig):
        s["eta_skill"] = 1 - eta[f"ed_{v}"].sum(0) / eta[f"pt_{v}"].sum(0)
    S[v] = s

print(f"video prior, {len(r['tiles_native'])} native / {len(r['tiles_mean2'])} subsampled tiles, {len(np.unique(r['tiles_native'][:, 0]))} windows")
print("truth: rms semidiurnal amplitude of uag / vag per band (cm/s), wavelength bands in km: " + ", ".join(bands))
for v in VARS:
    print(f"  {v:6s} " + " ".join(f"{a:5.2f}/{b:5.2f}" for a, b in S[v]["amp"].T))
print("truth, own-sea-level check per band: coherence | a (along) | b (across) | rotary | net north")
for v in VARS:
    t = S[v]["t"]
    print(f"  {v:6s} " + " ; ".join(f"{bands[k]}: {t['coh'][k]:.2f} | {t['a'][k]:+.2f} | {t['b'][k]:+.2f} | {t['rot'][k]:5.1f} | {t['nn'][k]:+.2f}" for k in range(4)))
for k in (0, 1, 2):
    print(f"\nband {bands[k]} km" + ("   <- mode-1 semidiurnal wave" if k == MAIN else ""))
    print("   sigma | " + " | ".join(f"{v}: skill denoised [5-95%]  noisy input  amp kept  corr" + ("  (sea level skill)" if "eta_skill" in S[v] else "") for v in VARS))
    for si, s_ in enumerate(sig):
        print(f"  {s_:6g} | " + " | ".join(
            f"{S[v]['skill_d'][si, k]:13.3f} [{S[v]['ci'][0, si, k]:.2f},{S[v]['ci'][1, si, k]:.2f}] {S[v]['skill_n'][si, k]:11.2f} "
            f"{S[v]['kept'][si, k]:8.2f} {S[v]['corr'][si, k]:6.2f}" + (f"  ({S[v]['eta_skill'][si, k]:+.2f})" if "eta_skill" in S[v] else "") for v in VARS))
    print("   denoised velocity against the prediction from the denoised sea level: coherence, a (along), b (across), rotary, net north"
          f"   [truth: " + "; ".join(f"{v} {S[v]['t']['coh'][k]:.2f}, {S[v]['t']['a'][k]:+.2f}, {S[v]['t']['b'][k]:+.2f}, {S[v]['t']['rot'][k]:.1f}, {S[v]['t']['nn'][k]:+.2f}" for v in VARS) + "]")
    for si, s_ in enumerate(sig):
        print(f"  {s_:6g} | " + " | ".join(
            f"{v}: {S[v]['d']['coh'][si, k]:.2f}, {S[v]['d']['a'][si, k]:+.2f}, {S[v]['d']['b'][si, k]:+.2f}, {S[v]['d']['rot'][si, k]:5.1f}, {S[v]['d']['nn'][si, k]:+.2f}"
            f"  (noisy input: {S[v]['n']['coh'][si, k]:.2f}, {S[v]['n']['rot'][si, k]:.1f})" for v in VARS))


# ---- figure -----------------------------------------------------------------------------------
def mosaic(q):
    return np.block([[q[0], q[1]], [q[2], q[3]]])


def bandpass(c, dx, lo=110.0, hi=300.0):
    n = c.shape[0]; k = np.fft.fftfreq(n, dx); kr = np.hypot(*np.meshgrid(k, k))
    return np.fft.ifft2(np.fft.fft2(c - c.mean()) * ((kr >= 1 / hi) & (kr <= 1 / lo)))


have_maps = "native" in VARS and "mean2" in VARS and r["ex_t_native"].shape[0] == 4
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
ax.set_ylabel("skill of the semidiurnal velocity (1 = exact)")
ax.set_title(f"tidal velocity, {bands[MAIN]} km: does the prior keep it?", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax = fig.add_subplot(gt[0, 1])
for v in VARS:
    ax.plot(sig, S[v]["d"]["coh"][:, MAIN], "o-", color=COL[v], lw=2, ms=4, label=NAME[v])
for v in VARS[:2]:
    ax.plot(sig, S[v]["n"]["coh"][:, MAIN], "--", color=COL[v], lw=1.2)
ax.axhline(S["native"]["t"]["coh"][MAIN], color=INK, lw=1.2); ax.text(sig[-1], S["native"]["t"]["coh"][MAIN] + 0.015, "real windows", ha="right", fontsize=7.5, color=INK2)
ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.set_xlabel("noise level sigma (model units)"); ax.set_ylabel("coherence")
ax.set_title("does the denoised velocity match the wave in the denoised sea level?", fontsize=10, loc="left")
ax = fig.add_subplot(gt[0, 2])
ax.axhline(1, color=INK2, lw=1); ax.text(sig[0], 1.08, "1 = no preferred sense", fontsize=7.5, color=INK2, va="bottom")
for v in VARS:
    ax.plot(sig, S[v]["d"]["rot"][:, MAIN], "o-", color=COL[v], lw=2, ms=4, label=NAME[v])
ax.axhline(S["native"]["t"]["rot"][MAIN], color=INK, lw=1.2); ax.text(sig[0], S["native"]["t"]["rot"][MAIN] * 0.93, "real windows", ha="left", va="top", fontsize=7.5, color=INK2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_yticks([1, 2, 5, 10, 20]); ax.set_yticklabels(["1", "2", "5", "10", "20"]); ax.minorticks_off(); ax.set_ylim(0.7, 30)
ax.set_xlabel("noise level sigma (model units)"); ax.set_ylabel("clockwise / anticlockwise power")
ax.set_title("sense of rotation of the denoised semidiurnal velocity", fontsize=10, loc="left")
for a in fig.axes:
    a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
if have_maps:
    exs = r["example_sigmas"]; C = 2                                         # vag
    tn = mosaic(r["ex_t_native"][:, C])
    panels = [("truth", bandpass(tn, DXN))]
    for j, s_ in enumerate(exs):
        panels.append((f"native tiles, sigma {s_:g}", bandpass(mosaic(r["ex_d_native"][:, j, C]), DXN)))
        panels.append((f"2x subsampled, sigma {s_:g}", bandpass(r["ex_d_mean2"][0, j, C], 2 * DXN)))
    vmax = 1e2 * np.percentile(np.abs(panels[0][1].real), 99.5)
    for j, (title, c) in enumerate(panels[:5]):
        ax = fig.add_subplot(gb[0, j])
        im = ax.imshow(1e2 * c.real, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=[0, 931, 0, 931])
        ax.set_title(title, fontsize=8.5, loc="left"); ax.set_xticks([0, 400, 800]); ax.set_yticks([0, 400, 800] if j == 0 else [])
        ax.set_xlabel("km"); ax.tick_params(length=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, cax=fig.add_axes([0.94, 0.09, 0.008, 0.29]))
    cb.set_label("cm/s", fontsize=8); cb.outline.set_visible(False)
    fig.text(0.05, 0.445, "One 931 km box: semidiurnal northward ageostrophic velocity (cosine part), wavelengths 110-300 km. "
             "Truth, and the window after one denoiser call (native panels: four tiles side by side).", fontsize=9.5, color=INK)
fig.suptitle("Internal tide in the ageostrophic velocities through the video prior: truth, noisy input and denoised window", fontsize=11, x=0.05, ha="left", y=0.975)
fig.savefig(os.path.join(D, f"fig_tide_uv_video{TAG}.png"), dpi=130)
print("\nwrote", os.path.join(D, f"fig_tide_uv_video{TAG}.png"))
