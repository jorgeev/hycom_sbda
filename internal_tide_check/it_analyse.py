import sys, numpy as np
OUT = sys.argv[1]
d = np.load(f"{OUT}/it_amplitudes.npz")
DX = float(d["dx"]); N = 256
ok = d["nfr"] == 61
ky = np.fft.fftfreq(N, DX); kx = np.fft.fftfreq(N, DX)
KX, KY = np.meshgrid(kx, ky); KR = np.hypot(KX, KY)
yy, xx = np.mgrid[0:N, 0:N]
A = np.stack([np.ones(N * N), xx.ravel(), yy.ravel()], 1); PA = np.linalg.pinv(A)
han = np.outer(np.hanning(N), np.hanning(N)); hn = (han ** 2).mean()
def F(C):
    """(..., N, N) complex -> 2-D Fourier coefficients of the detrended, tapered field."""
    sh = C.shape; c = C.reshape(-1, N * N)
    c = c - (c @ PA.T) @ A.T
    return np.fft.fft2(c.reshape(-1, N, N) * han).reshape(sh)
def psd2(f):                       # power density, m^2 / (cycles/km)^2
    return np.abs(f) ** 2 * DX ** 2 / (N * N * hn)
edges = 1.0 / np.array([466, 300, 220, 180, 150, 125, 105, 90, 75, 62, 50, 40, 30, 22, 15, 10, 7, 4.5])
lam = 1.0 / np.sqrt(edges[:-1] * edges[1:])
def radial(P):                     # mean density per ring, (…, nb)
    return np.stack([P[..., (KR >= a) & (KR < b)].mean(-1) for a, b in zip(edges[:-1], edges[1:])], -1)
def band_var(P, lo, hi):           # variance in a wavelength band [lo, hi] km, m^2
    m = (KR >= 1 / hi) & (KR < 1 / lo)
    return P[..., m].sum(-1) / (N * DX) ** 2
F61 = F(d["C61"][ok]); F6 = F(d["C6"][ok])
arms = [k[2:] for k in d.files if k.startswith("G_")]
FG = {a: F(d[f"G_{a}"][ok]) for a in arms}             # (n, K, N, N)
res = {"lam": lam, "arms": np.array(arms)}
P61 = psd2(F61); P6 = psd2(F6)
res["rad_61"] = radial(P61.mean(0)); res["rad_6"] = radial(P6.mean(0))
# coherence of the 6-frame estimate with the reference, per ring
num = F6 * np.conj(F61)
coh = np.array([np.abs(num[..., (KR >= a) & (KR < b)].sum()) / np.sqrt(P6[..., (KR >= a) & (KR < b)].sum() * P61[..., (KR >= a) & (KR < b)].sum()) * (DX ** 2 / (N * N * hn)) for a, b in zip(edges[:-1], edges[1:])])
gain = np.array([(num[..., (KR >= a) & (KR < b)].sum().real) / (np.abs(F61[..., (KR >= a) & (KR < b)]) ** 2).sum() for a, b in zip(edges[:-1], edges[1:])])
res["coh"] = coh; res["gain"] = gain
print("n windows with a full 61 h reference:", ok.sum())
print("wavelength km | PSD ref61  real6  " + "  ".join(arms) + " | coh(real6,ref61) gain | gen/real6 " )
for a in arms:
    res[f"rad_{a}"] = radial(psd2(FG[a]).mean((0, 1)))
for j in range(len(lam)):
    print("%8.0f | %.2e %.2e " % (lam[j], res["rad_61"][j], res["rad_6"][j]) + " ".join("%.2e" % res[f"rad_{a}"][j] for a in arms) + " | %.2f %.2f | " % (coh[j], gain[j]) + " ".join("%.2f" % (res[f"rad_{a}"][j] / res["rad_6"][j]) for a in arms))
for lo, hi, name in ((90, 220, "mode-1 band 90-220 km"), (50, 90, "mode-2 band 50-90 km"), (10, 50, "10-50 km"), (50, 260, "50-260 km")):
    r61 = np.sqrt(band_var(P61, lo, hi).mean()); r6 = np.sqrt(band_var(P6, lo, hi).mean())
    print(f"{name}: rms amplitude |C| mm  ref61 {1e3*r61:.2f}  real6 {1e3*r6:.2f}  " + "  ".join(f"{a} {1e3*np.sqrt(band_var(psd2(FG[a]), lo, hi).mean()):.2f}" for a in arms))
    res[f"rms_{lo}_{hi}"] = np.array([r61, r6] + [np.sqrt(band_var(psd2(FG[a]), lo, hi).mean()) for a in arms])
# directional: mean 2-D spectra (fftshifted) and propagating fraction
for name, P in (("61", P61.mean(0)), ("6", P6.mean(0)), *[(a, psd2(FG[a]).mean((0, 1))) for a in arms]):
    res[f"p2_{name}"] = np.fft.fftshift(P).astype(np.float32)
def asym(f, lo, hi):
    """per-sample directional contrast in a band: 1 - sum min(P(k),P(-k)) / (sum P / 2) -> 0 standing/isotropic-symmetric, 1 one-way."""
    P = np.abs(f) ** 2
    Pm = np.roll(np.flip(P, (-1, -2)), (1, 1), (-1, -2))          # P(-k)
    m = (KR >= 1 / hi) & (KR < 1 / lo)
    return 1 - 2 * np.minimum(P, Pm)[..., m].sum(-1) / (P + Pm)[..., m].sum(-1)
def sector(f, lo, hi, nsec=8):
    P = np.abs(f) ** 2; m = (KR >= 1 / hi) & (KR < 1 / lo)
    ang = np.arctan2(KY, KX)
    s = np.stack([P[..., m & (ang >= -np.pi + i * 2 * np.pi / nsec) & (ang < -np.pi + (i + 1) * 2 * np.pi / nsec)].sum(-1) for i in range(nsec)], -1)
    return s / s.sum(-1, keepdims=True)
for lo, hi in ((90, 220), (50, 90)):
    s61 = sector(F61, lo, hi); s6 = sector(F6, lo, hi)
    print(f"band {lo}-{hi} km: one-way contrast  ref61 {asym(F61,lo,hi).mean():.2f}  real6 {asym(F6,lo,hi).mean():.2f}  " + "  ".join(f"{a} {asym(FG[a],lo,hi).mean():.2f}" for a in arms))
    print("   strongest sector share (mean over samples): ref61 %.2f real6 %.2f " % (s61.max(-1).mean(), s6.max(-1).mean()) + " ".join("%s %.2f" % (a, sector(FG[a], lo, hi).max(-1).mean()) for a in arms) + " (isotropic = 0.125)")
    print("   mean sector shares (E..N..W..S, from -180 deg): ref61", np.round(s61.mean(0), 2), "real6", np.round(s6.mean(0), 2), arms[0], np.round(sector(FG[arms[0]], lo, hi).mean((0, 1)), 2))
    # does the 6-frame estimate find the same direction as the reference?
    print("   same strongest sector, real6 vs ref61: %.2f of windows (chance 0.125)" % (s61.argmax(-1) == s6.argmax(-1)).mean())
# null: white frame noise through the 6-frame estimator, matched to nothing (shape only)
np.savez(f"{OUT}/it_spectra.npz", **res)
