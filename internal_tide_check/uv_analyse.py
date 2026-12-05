"""Is the internal tide visible in the generated ageostrophic velocities, and does it match the
wave in the same sample's sea level?

    python internal_tide_check/uv_analyse.py <out dir>        # reads uv_amplitudes.npz

The stores define ``uag = u - ug`` with ``ug`` the geostrophic velocity of (smoothed) sea level.
For a linear wave of frequency w the surface momentum balance ``-iw u - f v = -g eta_x``,
``-iw v + f u = -g eta_y`` holds pointwise, so the wave's ageostrophic velocity follows from its
sea-level amplitude ``eta`` alone:

    C_uag = g (-i w eta_x + (w^2/f) eta_y) / (w^2 - f^2)
    C_vag = g (-i w eta_y - (w^2/f) eta_x) / (w^2 - f^2)

Three signatures are measured per band of wavelength, for the real 61 h reference, the real
6-frame fit and the generated 6-frame windows:

1. amplitude and spectrum of the semidiurnal velocity (a ring near 183 km);
2. coherence of the velocity with the prediction from the SAME sample's sea level
   (null: prediction from another window's sea level);
3. rotary ratio, clockwise over anticlockwise power: ((w+f)/(w-f))^2 for a free wave
   (10 to 25 across the box), 1 for motion with no preferred sense.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = sys.argv[1]
z = np.load(f"{OUT}/uv_amplitudes.npz")
DX = float(z["dx_m"]) / 1e3; DXM = float(z["dx_m"]); lat = z["lat"]; lon = z["lon"]
ok = z["nfr"] == 61
ref = z["ref61"][:, ok]; real = z["real6"][:, ok]; gen = z["gen6"][:, ok]
n, NM = gen.shape[1], gen.shape[2]; NY, NX = lat.shape
WS = 2 * np.pi / (12.4206012 * 3600.0); G0 = 9.81
f = (2 * 7.2921e-5 * np.sin(np.deg2rad(lat)))
R = 6371e3
ex = np.stack([np.gradient(lon, axis=1) * np.pi / 180 * R * np.cos(np.deg2rad(lat)), np.gradient(lat, axis=1) * np.pi / 180 * R])
ang = np.degrees(np.arctan2(ex[1], ex[0]))
print(f"windows with a full 61 h reference: {n}; members {NM}; mesh x-axis is {ang.min():+.2f} to {ang.max():+.2f} deg from east")
print(f"latitude {lat.min():.1f}-{lat.max():.1f}; free-wave rotary ratio ((w+f)/(w-f))^2: {((WS + f.min()) / (WS - f.min())) ** 2:.1f} "
      f"to {((WS + f.max()) / (WS - f.max())) ** 2:.1f}, at the mean latitude {((WS + f.mean()) / (WS - f.mean())) ** 2:.1f}")


def terms(eta):
    """The two parts of the prediction, each (C_uag, C_vag): ``along`` is the velocity along the
    sea-level gradient, a quarter cycle out of phase with it; ``across`` is the part at right angles.
    A wave gives along + across. Sea level with NO wave velocity (uag = -ug) gives 0 x along +
    (1 - f^2/w^2) x across, about 0.6 x across here."""
    ex_ = np.gradient(eta, axis=-1) / DXM; ey_ = np.gradient(eta, axis=-2) / DXM
    den = WS ** 2 - f ** 2
    return (np.stack([G0 * -1j * WS * ex_ / den, G0 * -1j * WS * ey_ / den]),
            np.stack([G0 * (WS ** 2 / f) * ey_ / den, -G0 * (WS ** 2 / f) * ex_ / den]))


def predict(eta):                                   # eta (..., NY, NX) complex, metres -> C_uag, C_vag
    a, b = terms(eta)
    return a[0] + b[0], a[1] + b[1]


ky = np.fft.fftfreq(NY, DX); kx = np.fft.fftfreq(NX, DX); KX, KY = np.meshgrid(kx, ky); KR = np.hypot(KX, KY)
yy, xx = np.mgrid[0:NY, 0:NX]; A = np.stack([np.ones(NY * NX), xx.ravel(), yy.ravel()], 1); PA = np.linalg.pinv(A)
han = np.outer(np.hanning(NY), np.hanning(NX)); hn = (han ** 2).mean()


def F(C):
    sh = C.shape; c = C.reshape(-1, NY * NX).astype(np.complex128); c = c - (c @ PA.T) @ A.T
    return np.fft.fft2(c.reshape(-1, NY, NX) * han).reshape(sh)


def psd2(fq): return np.abs(fq) ** 2 * DX ** 2 / (NY * NX * hn)


BANDS = [(250, 500), (140, 250), (100, 140), (70, 100)]
BM = [(KR >= 1 / hi) & (KR < 1 / lo) for lo, hi in BANDS]
edges = np.concatenate([np.arange(1, 16) / 1000.0, 1 / np.array([62, 55, 48, 40, 32, 25, 18, 12, 8, 5])])
lam = 1 / np.sqrt(edges[:-1] * edges[1:]); rings = [(KR >= a) & (KR < b) for a, b in zip(edges[:-1], edges[1:])]
rms = lambda P, m: np.sqrt((P[..., m].sum(-1) / (NY * NX * DX * DX)).mean())


def coh(fa, fb, m):                                  # fa, fb: (2, ..., NY, NX) velocity pairs
    num = (fa[..., m] * np.conj(fb[..., m])).sum(); pa = (np.abs(fa[..., m]) ** 2).sum(); pb = (np.abs(fb[..., m]) ** 2).sum()
    return abs(num) / np.sqrt(pa * pb), num / pb, 1 - (np.abs(fa[..., m] - fb[..., m]) ** 2).sum() / pa


def rotary(fu, fv, m):
    cw = (np.abs(fu[..., m] + 1j * fv[..., m]) ** 2).sum(); acw = (np.abs(fu[..., m] - 1j * fv[..., m]) ** 2).sum()
    return cw / acw


def net(fq, m):                                      # fq (2, ...): east, north travel of the velocity amplitude
    P = (np.abs(fq) ** 2).sum(0)
    return (P[..., m] * (KX[m] / KR[m])).sum() / P[..., m].sum(), (P[..., m] * (KY[m] / KR[m])).sum() / P[..., m].sum()


S = {"61 h reference (real)": ref, "real, 6 frames": real, "generated, 6 frames": gen}
FV = {k: F(v[1:]) for k, v in S.items()}                               # (2, n[, k], NY, NX)
FP = {k: F(np.stack(predict(v[0]))) for k, v in S.items()}             # predicted from the same sample's sea level
FE = {k: F(v[0]) for k, v in S.items()}
FPnull = F(np.stack(predict(np.roll(gen[0], 1, axis=0))))              # another window's sea level
gnull = gen[1:].real + 1j * np.roll(gen[1:].imag, 1, axis=1)           # direction null: mix windows
FDnull = F(gnull)

print("\n1. rms semidiurnal amplitude per band:   sea level (mm) | uag (cm/s) | vag (cm/s) | predicted from own sea level: uag, vag (cm/s)")
for (lo, hi), m in zip(BANDS, BM):
    print(f"  {lo}-{hi} km")
    for k in S:
        print(f"    {k:22s} {1e3 * rms(psd2(FE[k]), m):6.2f} | {1e2 * rms(psd2(FV[k][0]), m):6.2f} | {1e2 * rms(psd2(FV[k][1]), m):6.2f} | "
              f"{1e2 * rms(psd2(FP[k][0]), m):6.2f} {1e2 * rms(psd2(FP[k][1]), m):6.2f}")
print("\n   6-frame fit against the 61 h reference, velocity (coherence, amplitude ratio):")
for (lo, hi), m in zip(BANDS, BM):
    c, gcx, _ = coh(FV["real, 6 frames"], FV["61 h reference (real)"], m)
    print(f"  {lo}-{hi} km: coherence {c:.3f}, gain {abs(gcx):.2f}")

print("\n2. velocity against the prediction from the SAME sample's sea level: coherence | gain (amplitude, phase deg) | variance explained")
C2 = {}
for (lo, hi), m in zip(BANDS, BM):
    print(f"  {lo}-{hi} km")
    for k in S:
        c, gcx, ev = coh(FV[k], FP[k], m); C2[(k, lo)] = c
        print(f"    {k:22s} {c:.3f} | {abs(gcx):.2f} {np.degrees(np.angle(gcx)):+6.1f} | {ev:+.2f}")
    c, gcx, ev = coh(FV["generated, 6 frames"], FPnull, m); C2[("null", lo)] = c
    print(f"    {'generated, other window':22s} {c:.3f}   (null)")

print(f"\n   two-term fit, velocity = a x along + b x across (a wave: a = 1, b = 1; sea level without wave velocity: a = 0, b = {1 - (f.mean() / WS) ** 2:.2f})")
AB = {}
for (lo, hi), m in zip(BANDS, BM):
    row = []
    for k in S:
        ta, tb = (F(t_)[..., m].ravel() for t_ in terms(S[k][0])); y = FV[k][..., m].ravel()
        M = np.array([[np.vdot(ta, ta), np.vdot(ta, tb)], [np.vdot(tb, ta), np.vdot(tb, tb)]])
        a_, b_ = np.linalg.solve(M, np.array([np.vdot(ta, y), np.vdot(tb, y)])); AB[(k, lo)] = (a_, b_)
        row.append(f"{k}: a {a_.real:+.2f}{a_.imag:+.2f}i, b {b_.real:+.2f}{b_.imag:+.2f}i")
    print(f"  {lo}-{hi} km: " + "; ".join(row))

print("\n3. rotary ratio, clockwise / anticlockwise power")
R3 = {}
for (lo, hi), m in zip(BANDS, BM):
    R3[lo] = {k: rotary(FV[k][0], FV[k][1], m) for k in S}
    print(f"  {lo}-{hi} km: " + "; ".join(f"{k} {v:.1f}" for k, v in R3[lo].items()))

print("\n4. net travel of the velocity amplitude (east, north), 140-250 km")
for k in S:
    e_, n_ = net(FV[k], BM[1]); print(f"    {k:22s} ({e_:+.3f}, {n_:+.3f})")
e_, n_ = net(FDnull, BM[1]); print(f"    {'generated, mixed windows (null)':22s} ({e_:+.3f}, {n_:+.3f})")

rad = {k: np.stack([(psd2(FV[k]).sum(0).reshape(-1, NY, NX).mean(0))[m].mean() for m in rings]) for k in S}
print("\n5. radial spectrum of the semidiurnal velocity amplitude (uag + vag): variance per unit log wavelength, (cm/s)^2:")
print("   wavelength km | " + " | ".join(S))
kc = np.sqrt(edges[:-1] * edges[1:])
for j in range(len(lam)):
    if lam[j] >= 60:
        print(f"   {lam[j]:8.0f} | " + " | ".join(f"{1e4 * 2 * np.pi * kc[j] ** 2 * rad[k][j]:10.3f}" for k in S))
json.dump({"coh": {f"{k}|{lo}": float(v) for (k, lo), v in C2.items()}, "rotary": {str(lo): {k: float(v) for k, v in d.items()} for lo, d in R3.items()}},
          open(f"{OUT}/uv_summary.json", "w"), indent=1)

# ---- figure -----------------------------------------------------------------------------------
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
COL = {"61 h reference (real)": INK, "real, 6 frames": "#257de0", "generated, 6 frames": "#f47230"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(16, 8.6))
gt = fig.add_gridspec(1, 3, top=0.90, bottom=0.57, left=0.05, right=0.985, wspace=0.24)
gb = fig.add_gridspec(1, 4, top=0.42, bottom=0.07, left=0.05, right=0.93, wspace=0.06)
ax = fig.add_subplot(gt[0, 0])
sel = lam >= 60
ax.axvspan(60, 120, color="#f4f4f4", zorder=0); ax.text(117, 0.02, "6-frame fit not\nsemidiurnal here", fontsize=7.5, color=INK2, transform=ax.get_xaxis_transform(), va="bottom", ha="left")
for k in S:
    ax.plot(lam[sel], 1e4 * 2 * np.pi * kc[sel] ** 2 * rad[k][sel], "o-", color=COL[k], lw=2, ms=3.5, label=k)
ax.axvline(183, color=INK2, lw=1, ls=":"); ax.text(183, 0.97, " 183 km", fontsize=7.5, color=INK2, transform=ax.get_xaxis_transform(), va="top")
ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
ax.set_xticks([1000, 500, 250, 183, 120, 60]); ax.set_xticklabels(["1000", "500", "250", "", "120", "60"]); ax.minorticks_off()
ax.set_xlabel("wavelength (km)"); ax.set_ylabel("variance per log wavelength, (cm/s)^2")
ax.set_ylim(5, 600)
ax.set_title("semidiurnal ageostrophic velocity by wavelength", fontsize=10, loc="left"); ax.legend(frameon=False, fontsize=8, loc="upper left")
ax = fig.add_subplot(gt[0, 1])
xb = np.arange(len(BANDS))
for k in S:
    ax.plot(xb, [C2[(k, lo)] for lo, hi in BANDS], "o-", color=COL[k], lw=2, ms=4, label=k)
ax.plot(xb, [C2[("null", lo)] for lo, hi in BANDS], "o--", color="#a8a8a8", lw=1.5, ms=3.5, label="generated, sea level of another window (null)")
ax.set_xticks(xb); ax.set_xticklabels([f"{lo}-{hi} km" for lo, hi in BANDS]); ax.set_ylim(0, 1.02)
ax.set_xlabel("wavelength band"); ax.set_ylabel("coherence")
ax.set_title("does the velocity match the wave in its own sea level?", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.08))
ax = fig.add_subplot(gt[0, 2])
lo_t, hi_t = ((WS + f.min()) / (WS - f.min())) ** 2, ((WS + f.max()) / (WS - f.max())) ** 2
ax.axhspan(lo_t, hi_t, color="#eaf6ee", zorder=0); ax.text(1.5, hi_t * 0.93, "free semidiurnal wave", ha="center", va="top", fontsize=7.5, color=INK2)
ax.axhline(1, color=INK2, lw=1); ax.text(0, 1.08, "1 = no preferred sense", fontsize=7.5, color=INK2, va="bottom")
for k in S:
    ax.plot(xb, [R3[lo][k] for lo, hi in BANDS], "o-", color=COL[k], lw=2, ms=4, label=k)
ax.set_yscale("log"); ax.set_yticks([1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50"]); ax.minorticks_off(); ax.set_ylim(0.7, 60)
ax.set_xticks(xb); ax.set_xticklabels([f"{lo}-{hi} km" for lo, hi in BANDS])
ax.set_xlabel("wavelength band"); ax.set_ylabel("clockwise / anticlockwise power")
ax.set_title("sense of rotation of the semidiurnal velocity", fontsize=10, loc="left")
for a in fig.axes:
    a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)


def bandpass(c, lo=110.0, hi=300.0):
    v = c.reshape(-1).astype(np.complex128); v = v - A @ (PA @ v)
    return np.fft.ifft2(np.fft.fft2(v.reshape(NY, NX)) * ((KR >= 1 / hi) & (KR <= 1 / lo)))


i = n // 2
panels = [("real: vag", real[2, i]), ("real: predicted from its sea level", predict(real[0, i])[1]),
          ("generated: vag", gen[2, i, 0]), ("generated: predicted from its sea level", predict(gen[0, i, 0])[1])]
bp = [bandpass(c) for _, c in panels]; vmax = 1e2 * np.percentile(np.abs(bp[0].real), 99.5)
for j, ((title, _), c) in enumerate(zip(panels, bp)):
    ax = fig.add_subplot(gb[0, j])
    im = ax.imshow(1e2 * c.real, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=[0, NX * DX, 0, NY * DX])
    ax.set_title(title, fontsize=9, loc="left"); ax.set_xticks([0, 500, 1000, 1500]); ax.set_yticks([0, 500, 1000] if j == 0 else [])
    ax.set_xlabel("km"); ax.tick_params(length=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
cb = fig.colorbar(im, cax=fig.add_axes([0.94, 0.11, 0.008, 0.26])); cb.set_label("cm/s", fontsize=8); cb.outline.set_visible(False)
fig.text(0.05, 0.455, "One window, full frame: semidiurnal northward ageostrophic velocity (cosine part), wavelengths 110-300 km. "
         "The generated sample is unguided, so it is not expected to match the real one.", fontsize=9.5, color=INK)
fig.suptitle("Internal tide in the ageostrophic velocities: real fields and unguided samples of the video prior", fontsize=11, x=0.05, ha="left", y=0.975)
fig.savefig(f"{OUT}/fig_internal_tide_velocity.png", dpi=130)
print("\nwrote", f"{OUT}/fig_internal_tide_velocity.png")
