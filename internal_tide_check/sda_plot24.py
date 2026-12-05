import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = sys.argv[1]
RUN = sys.argv[2] if len(sys.argv) > 2 else "tide_nt_sda_nocap"; TAG = RUN.replace("tide_nt_", "")
s = np.load(f"{OUT}/sda_spectra.npz"); lam = s["lam"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
RAMP = {"free": ["#f8b792", "#f47230", "#9c3d0c"], "all": ["#8fdccb", "#00b894", "#006b56"]}
VALID = {6: 120, 12: 90, 24: 60}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig = plt.figure(figsize=(16, 12.5))
gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1], hspace=0.36, wspace=0.32, left=0.06, right=0.975, top=0.895, bottom=0.07)
def xax(ax):
    ax.set_xlim(500, 9); ax.set_xticks([400, 200, 100, 50, 20, 10]); ax.set_xticklabels(["400", "200", "100", "50", "20", "10"]); ax.minorticks_off()
    ax.set_xlabel("wavelength [km]"); ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
for c, split in enumerate(("train", "val")):
    ax = fig.add_subplot(gs[0, 2 * c:2 * c + 2]); k = f"{split}_24"
    for nm, lab, col, lw in (("ref", "real, 61-hour fit (reference)", GRAY, 2.4), ("truth", "real, 24-hour fit", BLUE, 2), ("free", "unguided control, 24-hour fit", ORANGE, 2), ("all", "guided (assimilated), 24-hour fit", AQUA, 2)):
        ax.loglog(lam, s[f"{k}_rad_{nm}"], color=col, lw=lw, label=lab, marker="o", ms=3.5, mec="white", mew=0.6)
    ax.axvspan(VALID[24], 9, color="#f4f4f4", zorder=0); ax.set_ylim(1e-5, 15); xax(ax)
    if c == 0: ax.set_ylabel("power density of the semidiurnal amplitude\n[m$^2$ / (cycles/km)$^2$]"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    rms = s[f"{k}_rms"]
    ax.set_title(f"Full 24 hours, {'training' if split == 'train' else 'validation'} dates (shaded: fit less reliable below ~60 km)", fontsize=10.5, loc="left")
    ax.text(0.02, 0.04, "90-260 km rms amplitude [mm]\nreal %.1f   unguided %.1f   guided %.1f" % (rms[1], rms[2], rms[3]), transform=ax.transAxes, fontsize=9, color=INK, va="bottom")
    print(split, "24 h ratio to real 24 h fit, wavelengths", np.round(lam[:12]).astype(int).tolist())
    for nm in ("free", "all"): print("   ", nm, np.round(s[f"{k}_rad_{nm}"][:12] / s[f"{k}_rad_truth"][:12], 2).tolist())
j = 0
for split in ("train", "val"):
    for nm, name in (("free", "unguided control"), ("all", "guided")):
        ax = fig.add_subplot(gs[1, j]); j += 1
        for T, col in zip((6, 12, 24), RAMP[nm]):
            r = s[f"{split}_{T}_rad_{nm}"] / s[f"{split}_{T}_rad_truth"]; ok = lam >= VALID[T]
            ax.loglog(lam[ok], r[ok], color=col, lw=2, marker="o", ms=3.5, mec="white", mew=0.6, label=f"{T}-hour fit")
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        ax.axhline(1, color=INK2, lw=1, ls=(0, (4, 3)))
        ax.set_ylim(0.15, 120); xax(ax); ax.set_xlim(500, 35)
        ax.set_xticks([400, 200, 100, 50]); ax.set_xticklabels(["400", "200", "100", "50"])
        ax.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]); ax.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10", "20", "50", "100"])
        if j == 1: ax.set_ylabel("power relative to the real sequence\n(same fit length; 1 = right)")
        ax.set_title(f"{name}, {'training' if split == 'train' else 'validation'} dates", fontsize=10, loc="left")
fig.suptitle(f"Semidiurnal spectra from the full 24-hour sequences ({RUN}, 256 patches, 8 sequences x 8 members)\n"
             "Top: full 24-hour fit. Bottom: generated / real by fit length (6, 12, 24 hours), each line drawn only where that fit is reliable",
             fontsize=11.5, color=INK, y=0.975)
fig.savefig(f"{OUT}/fig_internal_tide_{TAG}_24h.png", dpi=130, facecolor="white")
