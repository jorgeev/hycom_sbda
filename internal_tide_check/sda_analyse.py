import sys, numpy as np
OUT = sys.argv[1]
d = np.load(f"{OUT}/sda_amplitudes.npz")
DX = 1.8183302; N = 256
kx = np.fft.fftfreq(N, DX); KX, KY = np.meshgrid(kx, kx); KR = np.hypot(KX, KY)
yy, xx = np.mgrid[0:N, 0:N]; A = np.stack([np.ones(N * N), xx.ravel(), yy.ravel()], 1); PA = np.linalg.pinv(A)
han = np.outer(np.hanning(N), np.hanning(N)); hn = (han ** 2).mean()
def F(C):
    sh = C.shape; c = C.reshape(-1, N * N); c = c - (c @ PA.T) @ A.T
    return np.fft.fft2(c.reshape(-1, N, N) * han).reshape(sh)
def psd2(f): return np.abs(f) ** 2 * DX ** 2 / (N * N * hn)
edges = 1.0 / np.array([466, 300, 220, 180, 150, 125, 105, 90, 75, 62, 50, 40, 30, 22, 15, 10, 7, 4.5])
lam = 1.0 / np.sqrt(edges[:-1] * edges[1:]); rings = [(KR >= a) & (KR < b) for a, b in zip(edges[:-1], edges[1:])]
def radial(P): return np.array([P[..., m].mean() for m in rings])
def brms(f, lo, hi):
    m = (KR >= 1 / hi) & (KR < 1 / lo); return 1e3 * np.sqrt((psd2(f)[..., m].sum(-1) / (N * DX) ** 2).mean())
def net(f, lo, hi):
    P = np.abs(f) ** 2; m = (KR >= 1 / hi) & (KR < 1 / lo)
    return (P[..., m] * (KX[m] / KR[m])).sum(-1) / P[..., m].sum(-1), (P[..., m] * (KY[m] / KR[m])).sum(-1) / P[..., m].sum(-1)
def corr(fa, fb, lo, hi):
    """band-limited complex pattern correlation (real part), per leading index."""
    m = (KR >= 1 / hi) & (KR < 1 / lo)
    return (fa[..., m] * np.conj(fb[..., m])).sum(-1).real / np.sqrt((np.abs(fa[..., m]) ** 2).sum(-1) * (np.abs(fb[..., m]) ** 2).sum(-1))
def skill(fa, fb, lo, hi):
    """1 - |a-b|^2/|b|^2 in the band (1 perfect, 0 = as bad as predicting nothing)."""
    m = (KR >= 1 / hi) & (KR < 1 / lo)
    return 1 - (np.abs(fa[..., m] - fb[..., m]) ** 2).sum(-1) / (np.abs(fb[..., m]) ** 2).sum(-1)
LO, HI = 90, 260
res = {"lam": lam}
for split in ("train", "val"):
    for T in (6, 12, 24):
        Fr = F(d[f"{split}_{T}_ref"]); Ft = F(d[f"{split}_{T}_truth"]); Ff = F(d[f"{split}_{T}_free"]); Fa = F(d[f"{split}_{T}_all"])
        key = f"{split}_{T}"
        for nm, f in (("ref", Fr), ("truth", Ft), ("free", Ff), ("all", Fa)): res[f"{key}_rad_{nm}"] = radial(psd2(f).reshape(-1, N, N).mean(0))
        coh = np.array([np.abs((Ft[..., m] * np.conj(Fr[..., m])).sum()) / np.sqrt((np.abs(Ft[..., m]) ** 2).sum() * (np.abs(Fr[..., m]) ** 2).sum()) for m in rings])
        res[f"{key}_coh"] = coh
        print(f"\n===== {split}, first {T} h  (band {LO}-{HI} km)")
        print("  wavelength km      : " + " ".join("%7.0f" % l for l in lam[:11]))
        for nm in ("ref", "truth", "free", "all"): print("  PSD %-14s : " % {"ref": "reference 61h", "truth": f"truth {T}h", "free": f"unguided {T}h", "all": f"guided {T}h"}[nm] + " ".join("%7.3f" % v for v in res[f"{key}_rad_{nm}"][:11]))
        print("  coh(truth fit, ref) : " + " ".join("%7.2f" % v for v in coh[:11]))
        print("  rms amplitude mm    : reference %.2f | truth %.2f | unguided %.2f | guided %.2f | guided ensemble mean %.2f" % (brms(Fr, LO, HI), brms(Ft, LO, HI), brms(Ff, LO, HI), brms(Fa, LO, HI), brms(F(d[f"{split}_{T}_all"].mean(1)), LO, HI)))
        f = lambda u: "%.2f at %+4.0f deg (per-sample median %.2f)" % (np.hypot(np.mean(u[0]), np.mean(u[1])), np.degrees(np.arctan2(np.mean(u[1]), np.mean(u[0]))), np.median(np.hypot(*u)))
        print("  net travel          : reference " + f(net(Fr, LO, HI)) + " | truth " + f(net(Ft, LO, HI)) + "\n                        unguided " + f(net(Ff, LO, HI)) + " | guided " + f(net(Fa, LO, HI)))
        # skill against the truth of the same sequence
        Fam = F(d[f"{split}_{T}_all"].mean(1)); Ffm = F(d[f"{split}_{T}_free"].mean(1))
        for tgt, Fx in (("truth fit", Ft), ("reference", Fr)):
            cm_f = corr(Ff, Fx[:, None], LO, HI); cm_a = corr(Fa, Fx[:, None], LO, HI)
            print("  pattern corr vs %-9s: unguided members %.2f, guided members %.2f (per seq %s), guided ensemble mean %.2f, unguided ensemble mean %.2f | skill of guided ensemble mean %.2f" % (
                tgt, cm_f.mean(), cm_a.mean(), np.round(cm_a.mean(1), 2).tolist(), corr(Fam, Fx, LO, HI).mean(), corr(Ffm, Fx, LO, HI).mean(), skill(Fam, Fx, LO, HI).mean()))
            res[f"{key}_corr_free_{tgt[:3]}"] = cm_f; res[f"{key}_corr_all_{tgt[:3]}"] = cm_a; res[f"{key}_corr_allmean_{tgt[:3]}"] = corr(Fam, Fx, LO, HI); res[f"{key}_skill_allmean_{tgt[:3]}"] = skill(Fam, Fx, LO, HI)
        # member-to-member agreement (how much the guidance pins the wave)
        def pair(Fm): return np.mean([corr(Fm[:, i], Fm[:, j], LO, HI).mean() for i in range(Fm.shape[1]) for j in range(i + 1, Fm.shape[1])])
        print("  member-to-member pattern corr: unguided %.2f, guided %.2f" % (pair(Ff), pair(Fa)))
        res[f"{key}_pair"] = np.array([pair(Ff), pair(Fa)])
        res[f"{key}_rms"] = np.array([brms(Fr, LO, HI), brms(Ft, LO, HI), brms(Ff, LO, HI), brms(Fa, LO, HI)])
np.savez(f"{OUT}/sda_spectra.npz", **res)
