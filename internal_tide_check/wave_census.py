"""Which internal-wave classes are in the stores? Frequency-wavenumber census of ssh_nt, uag, vag.

    python internal_tide_check/wave_census.py <out dir> [first hour] [hours]

Reads a block of hourly full frames (default 720 h from hour 1440), block-averages 4x4 pixels
(7.3 km), removes the time mean and trend per pixel, and computes

* the rotary frequency spectrum of ``uag + i vag`` in three latitude bands (clockwise =
  negative frequency), to look for the near-inertial peak moving with latitude;
* the frequency-wavenumber spectrum of ``ssh_nt`` and of the ageostrophic kinetic energy,
  summed in bands of period and wavelength, with the clockwise share of the velocity.

Mode-1 dispersion ``w^2 = f^2 + c^2 k^2`` is drawn with c fixed by the 183 km semidiurnal ring.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zarr

OUT = sys.argv[1]; H0 = int(sys.argv[2]) if len(sys.argv) > 2 else 1440; NT = int(sys.argv[3]) if len(sys.argv) > 3 else 720
B = 4; DX = 1.8183302 * B
root = "/unity/f1/ozavala/DATA/ATLc0.02_exp_04.3/datasets/"
man = json.load(open(root + "gulfstream_manifest.json"))
stores = [(s["global_hour_offset"], s["n_hours"], zarr.open(root + s["path"], mode="r")) for s in man["stores"].values()]
lat = np.asarray(stores[0][2]["coords/lat"][:])
if lat.ndim == 1:
    lat = np.broadcast_to(lat[:, None], (576, 936))
lat = lat[:, :936 // B * B].reshape(576 // B, B, 936 // B, B).mean((1, 3))


def read(v, h):
    for off, m, z in stores:
        if off <= h < off + m:
            a = np.asarray(z[f"dynamic/{v}"][h - off])[:, :936 // B * B]
            return a.reshape(576 // B, B, 936 // B, B).mean((1, 3))          # NaN if any land pixel in the block


def block(v):
    with ThreadPoolExecutor(8) as ex:
        return np.stack(list(ex.map(lambda h: read(v, h), range(H0, H0 + NT))))


t = np.arange(NT) - (NT - 1) / 2; G = np.stack([np.ones(NT), t], 1); PG = np.linalg.pinv(G)
hann_t = np.hanning(NT); wt = (hann_t ** 2).mean()


def prep(a):
    a = a - np.tensordot(G, np.tensordot(PG, a, axes=(1, 0)), axes=(1, 0))
    return a


eta = prep(block("ssh_nt")); print("read ssh_nt", eta.shape, flush=True)
w = prep(block("uag")) + 1j * prep(block("vag")); print("read uag, vag", flush=True)
ok = np.isfinite(eta[0]) & np.isfinite(w[0]); eta = np.nan_to_num(eta); w = np.nan_to_num(w)
NY, NX = ok.shape
print(f"hours {H0}..{H0 + NT - 1}, grid {NY} x {NX} at {DX:.1f} km, ocean blocks {ok.mean():.3f}")
freq = np.fft.fftfreq(NT, 1.0)                                   # cycles per hour; negative = clockwise for u + i v
OM = 7.2921e-5; f_cph = lambda la: 2 * OM * np.sin(np.deg2rad(la)) * 3600 / (2 * np.pi)

# ---- rotary spectra by latitude band -----------------------------------------------------
Wf = np.fft.fft(w * hann_t[:, None, None], axis=0); P = np.abs(Wf) ** 2 / (NT * wt)        # (cm/s)^2-like per cph after scaling
Ef = np.fft.fft(eta * hann_t[:, None, None], axis=0); PE = np.abs(Ef) ** 2 / (NT * wt)
edges = np.quantile(lat[:, 0], [0, 1 / 3, 2 / 3, 1]); LB = []
print("\nrotary spectrum of uag + i vag by latitude band: clockwise peak between 30 h and 15 h")
for a, b in zip(edges[:-1], edges[1:]):
    m = ok & (lat >= a) & (lat <= b); la = lat[m].mean()
    cw = P[:, m].mean(1); fi = f_cph(la)
    sel = (freq < -1 / 30) & (freq > -1 / 15); pk = -1 / freq[sel][np.argmax(cw[sel])]
    LB.append((la, P[:, m].mean(1), PE[:, m].mean(1)))
    print(f"  latitude {a:.1f}-{b:.1f} (mean {la:.1f}): inertial period {1 / fi:.1f} h (range {1 / f_cph(b):.1f}-{1 / f_cph(a):.1f}); clockwise peak at {pk:.1f} h; "
          f"clockwise / anticlockwise power at that peak {cw[sel].max() / P[:, m].mean(1)[np.argmin(np.abs(freq - 1 / pk))]:.0f}")

# ---- frequency-wavenumber bands ----------------------------------------------------------
han = np.outer(np.hanning(NY), np.hanning(NX)); hn = (han ** 2).mean()
kx = np.fft.fftfreq(NX, DX); ky = np.fft.fftfreq(NY, DX); KR = np.hypot(*np.meshgrid(kx, ky))
F3e = np.fft.fft(np.fft.fft2(eta * han) * hann_t[:, None, None], axis=0); P3e = np.abs(F3e) ** 2 / (NT ** 2 * wt * (NY * NX) ** 2 * hn)
F3w = np.fft.fft(np.fft.fft2(w * han) * hann_t[:, None, None], axis=0); P3w = np.abs(F3w) ** 2 / (NT ** 2 * wt * (NY * NX) ** 2 * hn)
del F3e, F3w
PER = [(1e9, 48), (48, 26), (26, 17), (17, 13.2), (13.2, 11.6), (11.6, 6.6), (6.6, 5.8), (5.8, 2)]
PN = ["> 48 h", "48-26 h", "26-17 h (inertial, diurnal)", "17-13.2 h", "13.2-11.6 h (semidiurnal)", "11.6-6.6 h", "6.6-5.8 h (M4)", "5.8-2 h"]
WL = [(1e9, 500), (500, 250), (250, 140), (140, 100), (100, 70), (70, 40), (40, 14.5)]
af = np.abs(freq)
fm = [(af >= 1 / hi) & (af < 1 / lo) if hi < 1e8 else (af < 1 / lo) for hi, lo in PER]
km = [(KR >= 1 / hi) & (KR < 1 / lo) if hi < 1e8 else (KR < 1 / lo) for hi, lo in WL]
TE = np.array([[P3e[f][:, k].sum() for k in km] for f in fm]) * 1e6                      # mm^2
TW = np.array([[P3w[f][:, k].sum() for k in km] for f in fm]) * 1e4                      # (cm/s)^2
TC = np.array([[P3w[f & (freq < 0)][:, k].sum() for k in km] for f in fm]) * 1e4
hdr = "  period \\ wavelength km      " + " ".join(f"{'>500' if hi > 1e8 else f'{hi}-{lo}':>10s}" for hi, lo in WL) + "      total"
print("\nsea level (ssh_nt) variance, mm^2:\n" + hdr)
for n_, r in zip(PN, TE):
    print(f"  {n_:28s}" + " ".join(f"{v:10.2f}" for v in r) + f" {r.sum():10.2f}")
print("\nageostrophic velocity variance (uag^2 + vag^2), (cm/s)^2:\n" + hdr)
for n_, r in zip(PN, TW):
    print(f"  {n_:28s}" + " ".join(f"{v:10.2f}" for v in r) + f" {r.sum():10.2f}")
print("\nclockwise share of that variance:\n" + hdr)
for n_, r, c in zip(PN, TW, TC):
    print(f"  {n_:28s}" + " ".join(f"{v:10.2f}" for v in c / r) + f" {c.sum() / r.sum():10.2f}")
print(f"\ntotals: sea level {TE.sum():.0f} mm^2 (rms {np.sqrt(TE.sum()):.0f} mm), ageostrophic velocity {TW.sum():.0f} (cm/s)^2; "
      f"share at periods under 26 h: sea level {TE[2:].sum() / TE.sum():.4f}, velocity {TW[2:].sum() / TW.sum():.2f}")

# ---- figure ------------------------------------------------------------------------------
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"; C3 = ["#f47230", "#257de0", "#00b894"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(16, 5.6)); gs = fig.add_gridspec(1, 3, top=0.86, bottom=0.12, left=0.05, right=0.955, wspace=0.24, width_ratios=[1, 1, 1.12])
pos = freq > 0; sm = lambda a: np.convolve(a, np.ones(3) / 3, mode="same")
neg = lambda q: q[::-1][:pos.sum()]                                # power at -freq[pos]
ax = fig.add_subplot(gs[0, 0])
for (la, p, _), c in zip(LB, C3):
    ax.plot(freq[pos], 1e4 * sm(neg(p)), color=c, lw=1.6, label=f"clockwise, {la:.1f}N")
    ax.axvline(f_cph(la), color=c, lw=1, ls=":")
ax.plot(freq[pos], 1e4 * sm(LB[1][1][pos]), color=INK2, lw=1, ls="--", label=f"anticlockwise, {LB[1][0]:.1f}N")
for per, lab, ha in ((12.4206, "M2", "left"), (6.2103, "M4", "left"), (23.934, "K1", "right")):
    ax.axvline(1 / per, color=INK2, lw=0.8); ax.text(1 / per, 0.97, f" {lab} ", transform=ax.get_xaxis_transform(), va="top", ha=ha, fontsize=7.5, color=INK2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1 / 200, 0.5); ax.set_xlabel("frequency (cycles per hour)"); ax.set_ylabel("power, (cm/s)^2 per cph")
ax.set_title("rotary spectrum of the ageostrophic velocity", fontsize=10, loc="left"); ax.legend(frameon=False, fontsize=8, loc="lower left")
ax = fig.add_subplot(gs[0, 1])
Pfe = np.stack([P3e[:, k].sum(1) for k in km]); grp = [((0, 1), ">250 km"), ((2,), "250-140 km"), ((3, 4), "140-70 km"), ((5, 6), "70-15 km")]
for (idx, lab), c in zip(grp, [INK, "#257de0", "#f47230", "#00b894"]):
    p = Pfe[list(idx)].sum(0); ax.plot(freq[pos], 1e6 * NT * sm(p[pos] + neg(p)), color=c, lw=1.6, label=lab)
for per, lab in ((12.4206, "M2"), (6.2103, "M4")):
    ax.axvline(1 / per, color=INK2, lw=0.8); ax.text(1 / per, 0.97, " " + lab, transform=ax.get_xaxis_transform(), va="top", fontsize=7.5, color=INK2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1 / 200, 0.5); ax.set_xlabel("frequency (cycles per hour)"); ax.set_ylabel("power, mm^2 per cph")
ax.set_title("sea level (ssh_nt) by wavelength band", fontsize=10, loc="left"); ax.legend(frameon=False, fontsize=8, loc="lower left")
ax = fig.add_subplot(gs[0, 2])
ke = 1.0 / np.array([1000, 500, 350, 250, 200, 167, 140, 120, 100, 85, 70, 58, 48, 40, 33, 27, 22, 18, 14.6]); kc = np.sqrt(ke[:-1] * ke[1:])
rk = [(KR >= a) & (KR < b) for a, b in zip(ke[:-1], ke[1:])]
fe = np.geomspace(1 / 100, 0.5, 46); fc = np.sqrt(fe[:-1] * fe[1:])
Z = np.array([[P3e[(af >= a) & (af < b)][:, k].sum() for k in rk] for a, b in zip(fe[:-1], fe[1:])]) * 1e6
Z = Z / (np.log(fe[1:] / fe[:-1])[:, None] * np.log(ke[1:] / ke[:-1])[None, :])           # mm^2 per log-frequency per log-wavenumber
top = np.log10(Z[fc > 1 / 30].max())
im = ax.pcolormesh(ke, fe, np.log10(np.maximum(Z, 1e-12)), cmap="Blues", vmin=top - 4, vmax=top)
cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045); cb.set_label("log10 mm^2 per log frequency per log wavenumber", fontsize=7.5); cb.outline.set_visible(False)
f0 = f_cph(lat[ok].mean()); c1 = np.sqrt((1 / 12.4206) ** 2 - f0 ** 2) * 183.0          # km per hour, from the 183 km M2 ring
kk = np.geomspace(ke[0], ke[-1], 200)
for n_, ls in ((1, "-"), (2, "--"), (3, ":")):
    ax.plot(kk, np.sqrt(f0 ** 2 + (c1 / n_ * kk) ** 2), color="#f47230", lw=1.3, ls=ls, label=f"mode {n_}" + (f" (c = {c1 / 3.6:.1f} m/s)" if n_ == 1 else ""))
ax.axhline(f0, color=INK2, lw=0.8); ax.text(ke[0] * 1.05, f0 * 1.05, "f", fontsize=8, color=INK2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1 / 40, 0.5); ax.set_xlabel("wavenumber (cycles per km)"); ax.set_ylabel("frequency (cycles per hour)")
ax.set_title("sea level: frequency-wavenumber content", fontsize=10, loc="left"); ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=8, loc="upper left")
for a in fig.axes[:2]:
    a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
fig.suptitle(f"Internal-wave census of the stores: hours {H0}-{H0 + NT - 1}, 7.3 km blocks", fontsize=11, x=0.05, ha="left", y=0.965)
fig.savefig(f"{OUT}/fig_wave_census.png", dpi=130)
print("\nwrote", f"{OUT}/fig_wave_census.png")
