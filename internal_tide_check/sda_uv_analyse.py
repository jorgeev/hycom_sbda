"""Internal tide in the ageostrophic velocities of the SBDA sequences (tide_nt_sda_nocap).

    python internal_tide_check/sda_uv_analyse.py <out dir>        # reads sda_uv_amplitudes.npz

The runs observe sea level (AVISO, SWOT), temperature, salinity and wind stress; no velocity is
observed. Two questions, for the unguided control and the guided members, on training and
validation dates, with fits over the first 6 h, 12 h and all 24 h of each sequence:

A. Is the semidiurnal velocity of a sample the velocity of the wave in the SAME sample's sea
   level? Same signatures as ``uv_analyse.py``: coherence with the linear-wave prediction from
   its own sea level (null: sea level of another sequence), the two-term fit
   velocity = a x along + b x across (wave 1, 1; no wave velocity 0, ~0.64), and the rotary ratio.
B. Does guidance bring the velocity closer to the TRUE wave velocity of that date? Band-limited
   pattern correlation and skill against the truth fit and the 61 h reference, next to the same
   numbers for sea level.

A 256-pixel patch is 466 km wide, so the 183 km wave is resolved by only a few Fourier modes;
the main band is 140-260 km.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = sys.argv[1]
d = np.load(f"{OUT}/sda_uv_amplitudes.npz")
DX = 1.8183302; DXM = DX * 1e3; N = 256
WS = 2 * np.pi / (12.4206012 * 3600.0); G0 = 9.81
kx = np.fft.fftfreq(N, DX); KX, KY = np.meshgrid(kx, kx); KR = np.hypot(KX, KY)
yy, xx = np.mgrid[0:N, 0:N]; A = np.stack([np.ones(N * N), xx.ravel(), yy.ravel()], 1); PA = np.linalg.pinv(A)
han = np.outer(np.hanning(N), np.hanning(N)); hn = (han ** 2).mean()
BANDS = [(140, 260), (90, 140), (90, 260)]
BM = [(KR >= 1 / hi) & (KR < 1 / lo) for lo, hi in BANDS]
SPLITS = ("train", "val"); LENS = (6, 12, 24)
SRC = ("ref", "truth", "free", "all")
NAME = {"ref": "61 h reference (real)", "truth": "real, same fit", "free": "unguided control", "all": "guided"}


def F(C):
    sh = C.shape; c = C.reshape(-1, N * N).astype(np.complex128); c = c - (c @ PA.T) @ A.T
    return np.fft.fft2(c.reshape(-1, N, N) * han).reshape(sh)


def terms(eta, f):
    """along, across parts of the linear-wave velocity, each (2, ...) = (C_uag, C_vag)."""
    ex_ = np.gradient(eta, axis=-1) / DXM; ey_ = np.gradient(eta, axis=-2) / DXM
    den = WS ** 2 - f ** 2
    return (np.stack([G0 * -1j * WS * ex_ / den, G0 * -1j * WS * ey_ / den]),
            np.stack([G0 * (WS ** 2 / f) * ey_ / den, -G0 * (WS ** 2 / f) * ex_ / den]))


def rms(f_, m):                                      # rms amplitude of one field in the band
    return np.sqrt(((np.abs(f_) ** 2)[..., m].sum(-1) / (N ** 4 * hn)).mean())


def coh(fa, fb, m):                                  # pooled over everything
    num = (fa[..., m] * np.conj(fb[..., m])).sum(); pa = (np.abs(fa[..., m]) ** 2).sum(); pb = (np.abs(fb[..., m]) ** 2).sum()
    return abs(num) / np.sqrt(pa * pb), num / pb


def pcorr(fa, fb, m, comp=True):
    """Band-limited pattern correlation (real part, so the timing must be right) per sequence
    [and member]. ``comp``: the leading axis holds the two velocity components, pooled."""
    ax = (0, -1) if comp else (-1,)
    num = (fa[..., m] * np.conj(fb[..., m])).sum(ax).real
    return num / np.sqrt((np.abs(fa[..., m]) ** 2).sum(ax) * (np.abs(fb[..., m]) ** 2).sum(ax))


def skill(fa, fb, m, comp=True):
    ax = (0, -1) if comp else (-1,)
    return 1 - (np.abs(fa[..., m] - fb[..., m]) ** 2).sum(ax) / (np.abs(fb[..., m]) ** 2).sum(ax)


def pair(fm, m, comp=True):                          # member-to-member agreement
    K = fm.shape[2 if comp else 1]
    sel = (lambda i: fm[:, :, i]) if comp else (lambda i: fm[:, i])
    return np.mean([pcorr(sel(i), sel(j), m, comp).mean() for i in range(K) for j in range(i + 1, K)])


res = {}
for split in SPLITS:
    lat = d[f"{split}_lat"].astype(np.float64); f = 2 * 7.2921e-5 * np.sin(np.deg2rad(lat))          # (n, N, N)
    fw = ((WS + f) / (WS - f)) ** 2
    print(f"\n################ {split} dates: sequence starts {d[f'{split}_starts'].tolist()}, patch latitude {lat.mean((1, 2)).min():.1f}-{lat.mean((1, 2)).max():.1f}; "
          f"free-wave rotary ratio {fw.min():.1f}-{fw.max():.1f} (mean {fw.mean():.1f}); no-wave b = {1 - ((f / WS) ** 2).mean():.2f}")
    for T in LENS:
        C = {s: d[f"{split}_{T}_{s}"] for s in SRC}
        fq = {s: (f if C[s].ndim == 4 else f[:, None]) for s in SRC}
        FE = {s: F(C[s][0]) for s in SRC}; FV = {s: F(C[s][1:]) for s in SRC}
        TM = {s: [F(t_) for t_ in terms(C[s][0], fq[s])] for s in SRC}; FP = {s: TM[s][0] + TM[s][1] for s in SRC}
        FPnull = F(np.sum(terms(np.roll(C["all"][0], 1, axis=0), fq["all"]), 0))
        FEm = {s: F(C[s][0].mean(1)) for s in ("free", "all")}; FVm = {s: F(C[s][1:].mean(2)) for s in ("free", "all")}
        key = f"{split}_{T}"
        print(f"\n===== {split}, first {T} h")
        for (lo, hi), m in zip(BANDS, BM):
            b = f"{key}_{lo}"
            print(f"  --- {lo}-{hi} km")
            c_, g_ = coh(FV["truth"], FV["ref"], m); ce_, ge_ = coh(FE["truth"], FE["ref"], m)
            print(f"   {T} h fit against the 61 h reference on real data: velocity coherence {c_:.2f} (gain {abs(g_):.2f}); sea level coherence {ce_:.2f} (gain {abs(ge_):.2f})")
            res[f"{b}_fitcoh"] = [float(c_), float(ce_)]
            print("   source                  sea level mm | uag  vag cm/s | predicted cm/s | coherence with own sea level, gain, phase | a (along)  b (across) | rotary | net (east, north)")
            for s in SRC:
                c, g = coh(FV[s], FP[s], m)
                ta, tb = (t_[..., m].ravel() for t_ in TM[s]); y = FV[s][..., m].ravel()
                M = np.array([[np.vdot(ta, ta), np.vdot(ta, tb)], [np.vdot(tb, ta), np.vdot(tb, tb)]])
                a_, b_ = np.linalg.solve(M, np.array([np.vdot(ta, y), np.vdot(tb, y)]))
                rot = (np.abs(FV[s][0] + 1j * FV[s][1]) ** 2)[..., m].sum() / (np.abs(FV[s][0] - 1j * FV[s][1]) ** 2)[..., m].sum()
                P = (np.abs(FV[s]) ** 2).sum(0)[..., m]; ne, nn = (P * (KX[m] / KR[m])).sum() / P.sum(), (P * (KY[m] / KR[m])).sum() / P.sum()
                # per-sequence spread of the coherence
                cs = [coh(FV[s][:, i], FP[s][:, i], m)[0] for i in range(FV[s].shape[1])]
                print(f"   {NAME[s]:22s} {1e3 * rms(FE[s], m):8.2f}     | {1e2 * rms(FV[s][0], m):4.2f} {1e2 * rms(FV[s][1], m):4.2f}     | {1e2 * np.sqrt(rms(FP[s][0], m) ** 2 + rms(FP[s][1], m) ** 2):6.2f}         | "
                      f"{c:.2f} [{min(cs):.2f}-{max(cs):.2f}], {abs(g):.2f}, {np.degrees(np.angle(g)):+5.1f} | {a_.real:+.2f}      {b_.real:+.2f}      | {rot:5.1f}  | ({ne:+.2f}, {nn:+.2f})")
                res[f"{b}_{s}"] = dict(eta_mm=float(1e3 * rms(FE[s], m)), uag=float(1e2 * rms(FV[s][0], m)), vag=float(1e2 * rms(FV[s][1], m)),
                                       coh=float(c), coh_seq=[float(v) for v in cs], gain=float(abs(g)), a=float(a_.real), b=float(b_.real),
                                       rotary=float(rot), net=[float(ne), float(nn)])
            c, _ = coh(FV["all"], FPnull, m); res[f"{b}_null"] = float(c)
            print(f"   {'guided, sea level of another sequence (null)':46s} coherence {c:.2f}")
            # B. skill against the true wave of that date
            for tgt in ("truth", "ref"):
                r = {}
                for nm, comp, Fx, Fm, Ft in (("velocity", True, FV, FVm, FV[tgt]), ("sea level", False, FE, FEm, FE[tgt])):
                    ex = (lambda a: a[:, :, None]) if comp else (lambda a: a[:, None])
                    r[nm] = dict(free=pcorr(Fx["free"], ex(Ft), m, comp), all=pcorr(Fx["all"], ex(Ft), m, comp),
                                 free_mean=pcorr(Fm["free"], Ft, m, comp), all_mean=pcorr(Fm["all"], Ft, m, comp),
                                 skill_mean=skill(Fm["all"], Ft, m, comp), skill_free_mean=skill(Fm["free"], Ft, m, comp),
                                 pair_free=pair(Fx["free"], m, comp), pair_all=pair(Fx["all"], m, comp))
                # velocity implied by the guided sea level through the wave relation, against the true velocity
                r["implied"] = dict(all=pcorr(FP["all"], FV[tgt][:, :, None], m), all_mean=pcorr(F(np.sum(terms(C["all"][0].mean(1), f), 0)), FV[tgt], m))
                print(f"   pattern correlation with the {'real ' + str(T) + ' h fit' if tgt == 'truth' else '61 h reference'}:")
                for nm in ("velocity", "sea level"):
                    q = r[nm]
                    print(f"      {nm:9s}: control members {q['free'].mean():+.2f}, guided members {q['all'].mean():+.2f} (per sequence {np.round(q['all'].mean(1), 2).tolist()}); "
                          f"ensemble mean: control {q['free_mean'].mean():+.2f}, guided {q['all_mean'].mean():+.2f}; skill of the guided mean {q['skill_mean'].mean():+.2f} (control {q['skill_free_mean'].mean():+.2f}); "
                          f"member-to-member: control {q['pair_free']:.2f}, guided {q['pair_all']:.2f}")
                print(f"      velocity implied by the guided sea level (wave relation): members {r['implied']['all'].mean():+.2f}, ensemble mean {r['implied']['all_mean'].mean():+.2f}")
                res[f"{b}_skill_{tgt}"] = {nm: {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in q.items()} for nm, q in r.items()}
json.dump(res, open(f"{OUT}/sda_uv_summary.json", "w"), indent=1)
print("\nwrote", f"{OUT}/sda_uv_summary.json")
