import sys, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = sys.argv[1]
s = np.load(f"{OUT}/sda_spectra.npz"); d = np.load(f"{OUT}/sda_amplitudes.npz")
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig = plt.figure(figsize=(17.5, 15.5))
gs = fig.add_gridspec(3, 12, height_ratios=[1, 1, 0.92], hspace=0.38, wspace=1.6, left=0.05, right=0.985, top=0.905, bottom=0.055)
lam = s["lam"]
lim = {6: 120, 12: 90}
for r, T in enumerate((6, 12)):
    for c, split in enumerate(("train", "val")):
        ax = fig.add_subplot(gs[r, 4 * c:4 * c + 4]); k = f"{split}_{T}"
        for nm, lab, col, lw in (("ref", "real, 61-hour fit (reference)", GRAY, 2.4), ("truth", f"real, {T}-hour fit", BLUE, 2), ("free", f"unguided control, {T}-hour fit", ORANGE, 2), ("all", f"guided (assimilated), {T}-hour fit", AQUA, 2)):
            ax.loglog(lam, s[f"{k}_rad_{nm}"], color=col, lw=lw, label=lab, marker="o", ms=3.5, mec="white", mew=0.6)
        ax.axvspan(lim[T], 9, color="#f4f4f4", zorder=0)
        ax.set_xlim(500, 9); ax.set_ylim(1e-4, 12)
        ax.set_xticks([400, 200, 100, 50, 20, 10]); ax.set_xticklabels(["400", "200", "100", "50", "20", "10"]); ax.minorticks_off()
        ax.set_xlabel("wavelength [km]")
        if c == 0: ax.set_ylabel("power density of the semidiurnal\namplitude [m$^2$ / (cycles/km)$^2$]")
        ax.set_title(f"First {T} hours, {'training' if split == 'train' else 'validation'} dates (shaded: fit unreliable below ~{lim[T]} km)", fontsize=10, loc="left")
        ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        if r == 0 and c == 0: ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        rms = s[f"{k}_rms"]
        ax.text(0.02, 0.04, "90-260 km rms amplitude [mm]\nreal %.1f   unguided %.1f   guided %.1f" % (rms[1], rms[2], rms[3]), transform=ax.transAxes, fontsize=8.5, color=INK, va="bottom")

# --- skill panel
ax = fig.add_subplot(gs[0:2, 8:12])
groups = [("train", 6), ("train", 12), ("train", 24), ("val", 6), ("val", 12), ("val", 24)]
xs = [0, 1, 2, 3.6, 4.6, 5.6]
for x, (split, T) in zip(xs, groups):
    k = f"{split}_{T}"
    cf = s[f"{k}_corr_free_tru"]; ca = s[f"{k}_corr_all_tru"]; cm = s[f"{k}_corr_allmean_tru"]
    ax.scatter(np.full(8, x + 0.12), ca.mean(1), s=14, color=AQUA, alpha=0.35, lw=0, zorder=2)
    ax.scatter([x - 0.18], [cf.mean()], s=70, color=ORANGE, edgecolor="white", lw=1.5, zorder=3, label="unguided members" if x == 0 else None)
    ax.scatter([x + 0.12], [ca.mean()], s=70, color=AQUA, edgecolor="white", lw=1.5, zorder=3, label="guided members (small dots: each sequence)" if x == 0 else None)
    ax.scatter([x + 0.34], [cm.mean()], s=70, marker="D", color=BLUE, edgecolor="white", lw=1.5, zorder=3, label="guided ensemble mean" if x == 0 else None)
    ax.text(x + 0.46, cm.mean(), "%.2f" % cm.mean(), ha="left", va="center", fontsize=8.5, color=INK)
ax.axhline(0, color="#b5b5b5", lw=1); ax.axvline(2.85, color=GRID, lw=1)
ax.set_xticks(xs); ax.set_xticklabels([f"{T} h" for _, T in groups])
ax.text(1, -0.36, "training dates", ha="center", fontsize=9, color=INK2); ax.text(4.6, -0.36, "validation dates", ha="center", fontsize=9, color=INK2)
ax.set_ylim(-0.4, 0.75); ax.set_xlim(-0.6, 6.6)
ax.set_ylabel("pattern correlation with the real wave field\n(same place and time, 90-260 km)")
ax.set_title("Does assimilation recover the actual wave?", fontsize=10, loc="left")
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc="upper right")

# --- maps: one training sequence, first 12 h
DX = 1.8183302; N = 256; i = 1; T = 12
kx = np.fft.fftfreq(N, DX); KX, KY = np.meshgrid(kx, kx); KR = np.hypot(KX, KY); band = (KR >= 1 / 260) & (KR < 1 / 90)
def bp(C): return np.fft.ifft2(np.fft.fft2(C - C.mean()) * band).real * 1e3
g = np.load("aws_runs/runs/tide_nt_sda_nocap/s0090000_l0090000/train/hat_s3/all/samples_sda_video_256.npz", allow_pickle=True)
lab = json.loads(str(g["term_label"]))[i]; idx = [j for j, t in enumerate(lab) if t.startswith("ssh_swot") and int(t.split("@")[1]) < T]
sw = np.any(g["obs_mask"][i, idx], 0); hrs = [int(lab[j].split("@")[1]) for j in idx]
maps = [(bp(d[f"train_{T}_truth"][i]), "real"), (bp(d[f"train_{T}_all"][i].mean(0)), "guided, mean of 8 members"), (bp(d[f"train_{T}_all"][i, 0]), "guided, one member"), (bp(d[f"train_{T}_free"][i, 0]), "unguided, one member")]
ext = [0, N * DX, 0, N * DX]
for j, (mp, ttl) in enumerate(maps):
    ax = fig.add_subplot(gs[2, 3 * j:3 * j + 3])
    im = ax.imshow(mp, origin="lower", extent=ext, cmap="RdBu_r", vmin=-30, vmax=30, aspect="equal")
    ax.contour(np.arange(N) * DX, np.arange(N) * DX, sw.astype(float), levels=[0.5], colors=[INK], linewidths=0.8, linestyles="--")
    ax.set_title(f"{ttl}: rms {mp.std():.1f} mm", fontsize=10, loc="left")
    ax.set_xlabel("east [km]"); ax.set_ylabel("north [km]" if j == 0 else ""); ax.tick_params(length=2)
cax = fig.add_axes([0.05, 0.012, 0.25, 0.008]); cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.outline.set_visible(False)
fig.text(0.31, 0.011, f"sea level in the 90-260 km band [mm], first 12 hours of training sequence {i} (2017-01-22), the sequence with the best match. Dashed outline = SWOT pass at hour {hrs[0]}.", fontsize=8.5, color=INK2, va="center")
fig.suptitle("Semidiurnal internal-tide signature in the 24-hour assimilation sequences (tide_nt_sda_nocap, 256 patches, 8 sequences x 8 members)\n"
             "About the right energy near 150 km, but several to tens of times too much above 200 km; guidance recovers a little of the real wave on training dates and none on validation dates",
             fontsize=11.5, color=INK, y=0.975)
fig.savefig(f"{OUT}/fig_internal_tide_sda_nocap.png", dpi=130, facecolor="white")
