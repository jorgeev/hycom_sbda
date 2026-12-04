import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
OUT = sys.argv[1]
f = np.load(f"{OUT}/it_full.npz"); s = np.load(f"{OUT}/it_spectra.npz"); m4 = np.load(f"{OUT}/it_m4.npz")
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig = plt.figure(figsize=(17, 15.5))
gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 0.82], hspace=0.36, wspace=0.9, left=0.055, right=0.94, top=0.905, bottom=0.05)

def spec(ax, lam, series, title, ylim):
    for y, lab, col, lw, ls in series:
        ax.loglog(lam, y, color=col, lw=lw, ls=ls, label=lab, marker="o", ms=3.5, mec="white", mew=0.6)
    ax.set_xlim(900, 9); ax.set_ylim(*ylim)
    ax.set_xlabel("wavelength [km]"); ax.set_ylabel("power density of the semidiurnal amplitude\n[m$^2$ / (cycles/km)$^2$]")
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_xticks([500, 200, 100, 50, 20, 10]); ax.set_xticklabels(["500", "200", "100", "50", "20", "10"]); ax.minorticks_off()
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
ax = fig.add_subplot(gs[0, 0:3])
spec(ax, f["lam"], [(f["r61"], "real, 61-hour fit (reference)", GRAY, 2.2, "-"), (f["r6"], "real, 6-frame fit", BLUE, 2, "-"), (f["rg"], "generated, 6-frame fit", ORANGE, 2, "-")],
     "Full frame 1047 x 1687 km (15 dates; generated: 3 members each)", (1e-4, 8))
ax.annotate("semidiurnal wave\n~183 km: real and generated", xy=(183, 0.75), xytext=(330, 3.4), fontsize=8.5, color=INK, ha="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.annotate("quarter-diurnal wave ~77 km:\nreal only (6-frame fit amplifies it)", xy=(77, 0.2), xytext=(38, 2.2), fontsize=8.5, color=INK, ha="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.axvspan(120, 9, color="#f4f4f4", zorder=0); ax.text(112, 1.25e-4, "below ~120 km the 6-frame fit\nno longer tracks the reference", fontsize=8, color=INK2, ha="left", va="bottom")
ax = fig.add_subplot(gs[0, 3:6])
spec(ax, s["lam"], [(s["rad_61"], "real, 61-hour fit (reference)", GRAY, 2.2, "-"), (s["rad_6"], "real, 6-frame fit", BLUE, 2, "-"), (s["rad_ts_d0.5"], "generated, 6-frame fit (ts_d0.5)", ORANGE, 2, "-")],
     "256 patches, 466 km (63 dates; generated: 2 members each)", (1e-4, 8))
ax.axvspan(120, 9, color="#f4f4f4", zorder=0)
ax.text(850, 5.5, "patch too small to resolve the 183 km peak;\nthe other two sampler arms agree within 8 %", fontsize=8.5, color=INK2, va="top")

# --- 2-D spectra, full frame
kx, ky = f["kx"] * 1000, f["ky"] * 1000
ext = [kx[0], kx[-1], ky[0], ky[-1]]
th = np.linspace(0, 2 * np.pi, 200)
for j, (key, ttl) in enumerate((("p2_61", "real, 61-hour fit"), ("p2_6", "real, 6-frame fit"), ("p2_g", "generated, 6-frame fit"))):
    ax = fig.add_subplot(gs[1, 2 * j:2 * j + 2])
    im = ax.imshow(f[key], origin="lower", extent=ext, cmap="Blues", norm=LogNorm(3e-2, 3), interpolation="nearest", aspect="equal")
    ax.plot(1000 / 183 * np.cos(th), 1000 / 183 * np.sin(th), color=INK, lw=0.7, ls=(0, (2, 3)))
    ax.plot(1000 / 77 * np.cos(th), 1000 / 77 * np.sin(th), color=INK, lw=0.7, ls=(0, (2, 3)))
    ax.text(0, 1000 / 183 + 0.4, "183 km", fontsize=7.5, ha="center", color=INK); ax.text(0, 1000 / 77 + 0.4, "77 km", fontsize=7.5, ha="center", color=INK)
    ax.set_xlim(-16, 16); ax.set_ylim(-16, 16)
    ax.set_xlabel("eastward wavenumber [cycles / 1000 km]"); ax.set_ylabel("northward wavenumber [cycles / 1000 km]" if j == 0 else "")
    ax.set_title(f"Direction of travel: {ttl}", fontsize=10, loc="left")
    ax.tick_params(length=2)
cax = fig.add_axes([0.952, 0.415, 0.008, 0.215]); cb = fig.colorbar(im, cax=cax); cb.set_label("power density", color=INK2); cb.outline.set_visible(False)

# --- maps: band-passed real part of the amplitude (the wave at the window centre)
NY, NX = f["C61"].shape[-2:]; DX = 1.8183302
KX, KY = np.meshgrid(np.fft.fftfreq(NX, DX), np.fft.fftfreq(NY, DX)); KR = np.hypot(KX, KY)
band = (KR >= 1 / 260) & (KR < 1 / 120)
def bp(C): return np.fft.ifft2(np.fft.fft2(C - C.mean()) * band).real * 1e3
w = 1
maps = [(bp(f["C61"][w]), "real, 61-hour fit"), (bp(f["C6"][w]), "real, 6-frame fit (same date)"), (bp(f["G"][w, 0]), "generated, 6-frame fit (one member)")]
xk = np.arange(NX) * DX; yk = np.arange(NY) * DX
for j, (mp, ttl) in enumerate(maps):
    ax = fig.add_subplot(gs[2, 2 * j:2 * j + 2])
    im2 = ax.imshow(mp, origin="lower", extent=[0, xk[-1], 0, yk[-1]], cmap="RdBu_r", vmin=-25, vmax=25, aspect="equal")
    ax.set_title(f"{ttl}: rms {mp.std():.1f} mm", fontsize=10, loc="left")
    ax.set_xlabel("east [km]"); ax.set_ylabel("north [km]" if j == 0 else ""); ax.tick_params(length=2)
cax = fig.add_axes([0.952, 0.065, 0.008, 0.19]); cb = fig.colorbar(im2, cax=cax); cb.set_label("sea level, 120-260 km band [mm]", color=INK2); cb.outline.set_visible(False)

fig.suptitle("Semidiurnal internal-tide signature in generated 6-hour sequences (two-expert video prior, step 90,000, unguided, training dates)\n"
             "The generated sea level carries a semidiurnal wave at the real wavelength (~183 km), travelling the same way (south); it sits on too much large-scale hourly change and lacks the 77 km wave",
             fontsize=11.5, color=INK, y=0.975)
fig.text(0.055, 0.008, "Channel ssh_nt (sea level with the phase-locked tide already removed). Amplitude = least-squares fit of mean + trend + M2 cos/sin per pixel. "
         "\nMiddle row: a wave travelling in a direction puts its energy on that side of the origin. Bottom row: the generated sample is unconditional, so its pattern is not expected to match the real one.", fontsize=8, color=INK2)
fig.savefig(f"{OUT}/fig_internal_tide_generated.png", dpi=130, facecolor="white")
print("arms 256 max deviation from ts_d0.5 above 100 km:", max(np.abs(s[f"rad_{a}"][:7] / s["rad_ts_d0.5"][:7] - 1).max() for a in ("asis", "ts_d0.5_nocap")))
