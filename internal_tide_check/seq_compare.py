"""Wave diagnostics of two or more SBDA runs side by side (same sequences, members and observations).

    python internal_tide_check/seq_compare.py <out dir> <label>=<dir> <label>=<dir> [...]

Each <dir> is the output folder of ``run_sequences.sh`` for one run. The first run is the
reference; differences are "run minus reference", paired by sequence, with a 5-95 % range from
a bootstrap over the 8 sequences (4000 resamples). Writes ``seq_compare.json`` and
``fig_seq_compare.png`` to <out dir>.

Numbers, all against the real sequence of the same date and place (the "truth" of the twin):

* sea level, semidiurnal fit: rms amplitude at 90-260 km, power above 220 km relative to real,
  net northward travel, pattern correlation of members and of the ensemble mean;
* ageostrophic velocity, semidiurnal fit at 140-260 km: amplitude, the two-term fit
  velocity = a x along-gradient + b x across-gradient of the sample's own sea level (a free
  wave gives a = b = 1; sea level with no wave velocity gives a = 0, b = 1 - (f/w)^2 = 0.64),
  the clockwise / anticlockwise power ratio, pattern correlation with the real velocity;
* near-inertial: clockwise amplitude, pattern correlation with the real one (whole field and
  with the patch mean removed), timing error of the patch-mean rotation against the 97 h
  reference.

The coherence between a sample's velocity and the prediction from its own sea level is NOT
used: it is 0.86 for a sample with no wave velocity at all, by construction.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = sys.argv[1]
RUNS = [a.split("=", 1) for a in sys.argv[2:]]
LAB = [r[0] for r in RUNS]
WS = 2 * np.pi / (12.4206012 * 3600.0); G0 = 9.81


def set_grid(n, dx):
    """The grid of one run (runs on different grids can be compared: every number is a ratio
    or a correlation inside the run, in bands of physical wavelength)."""
    global DX, DXM, N, KX, KY, KR, A, PA, han
    DX, DXM, N = dx, dx * 1e3, n
    kx = np.fft.fftfreq(N, DX); KX, KY = np.meshgrid(kx, kx); KR = np.hypot(KX, KY)
    yy, xx = np.mgrid[0:N, 0:N]; A = np.stack([np.ones(N * N), xx.ravel(), yy.ravel()], 1); PA = np.linalg.pinv(A)
    han = np.outer(np.hanning(N), np.hanning(N))


set_grid(256, 1.8183302)
band = lambda lo, hi: (KR >= 1 / hi) & (KR < 1 / lo)
SPLITS = ("train", "val"); ROW = {"train": "training dates", "val": "validation dates"}
rng = np.random.default_rng(0); NB = 4000


def F(C):
    sh = C.shape; c = C.reshape(-1, N * N).astype(np.complex128); c = c - (c @ PA.T) @ A.T
    return np.fft.fft2(c.reshape(-1, N, N) * han).reshape(sh)


def boot(fn, n):
    """5, 95 % of fn(index array) over resampled sequences."""
    v = np.array([fn(rng.integers(0, n, n)) for _ in range(NB)])
    return np.percentile(v, [5, 95], axis=0)


def fmt(v, lo_hi=None, p=2):
    s = f"{v:+.{p}f}" if lo_hi is not None else f"{v:.{p}f}"
    return s + (f" [{lo_hi[0]:+.{p}f}, {lo_hi[1]:+.{p}f}]" if lo_hi is not None else "")


def pcorr(fa, fb, m, ax):
    return (fa[..., m] * np.conj(fb[..., m])).sum(ax).real / np.sqrt((np.abs(fa[..., m]) ** 2).sum(ax) * (np.abs(fb[..., m]) ** 2).sum(ax))


def terms(eta, f):
    ex_ = np.gradient(eta, axis=-1) / DXM; ey_ = np.gradient(eta, axis=-2) / DXM; den = WS ** 2 - f ** 2
    return (np.stack([G0 * -1j * WS * ex_ / den, G0 * -1j * WS * ey_ / den]),
            np.stack([G0 * (WS ** 2 / f) * ey_ / den, -G0 * (WS ** 2 / f) * ex_ / den]))


res = {l: {} for l in LAB}
for lab, path in RUNS:
    d = np.load(f"{path}/sda_amplitudes.npz"); u = np.load(f"{path}/sda_uv_amplitudes.npz"); nw = json.load(open(f"{path}/niw_sda_summary.json"))
    set_grid(d["train_24_truth"].shape[-1], float(d["dx_km"]) if "dx_km" in d.files else 1.8183302)
    print(f"[{lab}] {path}: {N} px of {DX:.3f} km ({N * DX:.0f} km)")
    for split in SPLITS:
        r = {}
        # ---- sea level, semidiurnal -----------------------------------------------------------
        for T in (6, 24):
            m = band(90, 260); big = band(220, 470)
            Ft = F(d[f"{split}_{T}_truth"]); n = Ft.shape[0]
            pw = lambda f_, mm: (np.abs(f_) ** 2)[..., mm].sum(-1)
            q = {"n": n, "amp_truth": pw(Ft, m), "big_truth": pw(Ft, big), "north_truth_num": ((np.abs(Ft) ** 2)[..., m] * (KY[m] / KR[m])).sum(-1)}
            for s in ("free", "all"):
                Fs = F(d[f"{split}_{T}_{s}"]); Fm = F(d[f"{split}_{T}_{s}"].mean(1))
                q[f"amp_{s}"] = pw(Fs, m).mean(1); q[f"big_{s}"] = pw(Fs, big).mean(1); q[f"amp_{s}_mean"] = pw(Fm, m)
                q[f"north_{s}_num"] = ((np.abs(Fs) ** 2)[..., m] * (KY[m] / KR[m])).sum(-1).mean(1)
                q[f"corr_{s}"] = pcorr(Fs, Ft[:, None], m, -1).mean(1); q[f"corr_{s}_mean"] = pcorr(Fm, Ft, m, -1)
                K = Fs.shape[1]
                q[f"pair_{s}"] = np.mean([pcorr(Fs[:, i], Fs[:, j], m, -1) for i in range(K) for j in range(i + 1, K)], 0)
            r[f"eta{T}"] = q
        # ---- velocity, semidiurnal, 140-260 km ------------------------------------------------
        lat = u[f"{split}_lat"].astype(np.float64); f = 2 * 7.2921e-5 * np.sin(np.deg2rad(lat))
        for T in (6, 24):
            m = band(140, 260); q = {}
            Ct = u[f"{split}_{T}_truth"]; FVt = F(Ct[1:])
            for s in ("truth", "free", "all"):
                C = u[f"{split}_{T}_{s}"]; fq = f if C.ndim == 4 else f[:, None]
                FV = F(C[1:]); ta, tb = (F(t_)[..., m] for t_ in terms(C[0], fq)); y = FV[..., m]
                red = (0, -1) if C.ndim == 4 else (0, 2, -1)                       # keep the sequence axis
                vd = lambda a_, b_: (np.conj(a_) * b_).sum(red)
                q[f"M_{s}"] = np.stack([np.stack([vd(ta, ta), vd(ta, tb)], -1), np.stack([vd(tb, ta), vd(tb, tb)], -1)], -2)   # (n, 2, 2)
                q[f"rhs_{s}"] = np.stack([vd(ta, y), vd(tb, y)], -1)
                q[f"cw_{s}"] = (np.abs(FV[0] + 1j * FV[1]) ** 2)[..., m].sum(-1); q[f"acw_{s}"] = (np.abs(FV[0] - 1j * FV[1]) ** 2)[..., m].sum(-1)
                q[f"pv_{s}"] = (np.abs(FV) ** 2)[..., m].sum((0, -1)); q[f"pe_{s}"] = (np.abs(F(C[0])) ** 2)[..., m].sum(-1)
                for k in ("cw", "acw", "pv", "pe"):
                    if q[f"{k}_{s}"].ndim == 2:
                        q[f"{k}_{s}"] = q[f"{k}_{s}"].mean(1)
                if s != "truth":
                    q[f"corr_{s}"] = pcorr(FV, FVt[:, :, None], m, (0, -1)).mean(1); q[f"corr_{s}_mean"] = pcorr(F(C[1:].mean(2)), FVt, m, (0, -1))
            r[f"vel{T}"] = q
        # ---- near-inertial ---------------------------------------------------------------------
        w = nw[split]; q = {"cw_truth": np.array(w["truth"]["cw_seq"]), "cw_free": np.array(w["free"]["cw_seq"]), "cw_all": np.array(w["all"]["cw_seq"]),
                            "ratio": {s: (w[s]["cw"] / w[s]["acw"]) ** 2 for s in ("truth", "free", "all")}}
        for tgt in ("truth", "ref"):
            for part, key in (("whole field", "whole"), ("pattern (patch mean removed)", "pattern")):
                z = w[f"skill_{tgt}"][part]
                q[f"{tgt}_{key}_free"] = np.array(z["free"]).mean(1); q[f"{tgt}_{key}_all"] = np.array(z["all"]).mean(1)
                q[f"{tgt}_{key}_free_mean"] = np.array(z["free_mean"]); q[f"{tgt}_{key}_all_mean"] = np.array(z["all_mean"]); q[f"{tgt}_{key}_skill"] = np.array(z["skill"])
            q[f"{tgt}_phase_all"] = np.abs(np.array(w[f"phase_{tgt}"]["all"])); q[f"{tgt}_phase_free"] = np.abs(np.array(w[f"phase_{tgt}"]["free"]))
        r["niw"] = q
        res[lab][split] = r

ref = LAB[0]
out = {}


def line(name, per_seq, p=2, stat=np.mean):
    """per_seq: {label: array over sequences}. Prints value per run and paired difference to the reference."""
    n = len(per_seq[ref]); txt = f"   {name:58s}"; o = {}
    for l in LAB:
        v = stat(per_seq[l]); o[l] = float(v); txt += f" | {l}: {v:.{p}f}"
        if l != ref:
            dv = stat(per_seq[l]) - stat(per_seq[ref]); ci = boot(lambda ix: stat(per_seq[l][ix]) - stat(per_seq[ref][ix]), n)
            txt += f"  (difference {fmt(dv, ci, p)})"; o[f"{l}_minus_{ref}"] = [float(dv), float(ci[0]), float(ci[1])]
    print(txt)
    return o


def ratio_line(name, num, den, p=2, tf=lambda x: x):
    """pooled ratio sum(num) / sum(den) over sequences, bootstrap by resampling sequences."""
    n = len(num[ref]); txt = f"   {name:58s}"; o = {}
    val = lambda l, ix=slice(None): tf(num[l][ix].sum() / den[l][ix].sum())
    for l in LAB:
        v = val(l); ci = boot(lambda ix: val(l, ix), n); o[l] = [float(v), float(ci[0]), float(ci[1])]
        txt += f" | {l}: {v:.{p}f} [{ci[0]:.{p}f}, {ci[1]:.{p}f}]"
    print(txt)
    return o


def ab(l, split, T, s, ix=slice(None)):
    q = res[l][split][f"vel{T}"]
    return np.linalg.solve(q[f"M_{s}"][ix].sum(0), q[f"rhs_{s}"][ix].sum(0)).real


for split in SPLITS:
    o = {}
    R = {l: res[l][split] for l in LAB}
    print(f"\n################ {ROW[split]}  (reference run: {ref}; ranges are 5-95 % over sequences)")
    for T in (6, 24):
        E = {l: R[l][f"eta{T}"] for l in LAB}; t = E[ref]
        print(f"--- sea level, semidiurnal fit over {'the first 6 h' if T == 6 else 'all 24 h'}, 90-260 km")
        sq = np.sqrt
        o[f"eta{T}_amp_free"] = ratio_line("amplitude / real, control members", {l: E[l]["amp_free"] for l in LAB}, {l: E[l]["amp_truth"] for l in LAB}, tf=sq)
        o[f"eta{T}_amp_all"] = ratio_line("amplitude / real, guided members", {l: E[l]["amp_all"] for l in LAB}, {l: E[l]["amp_truth"] for l in LAB}, tf=sq)
        o[f"eta{T}_big_free"] = ratio_line("power above 220 km / real, control members", {l: E[l]["big_free"] for l in LAB}, {l: E[l]["big_truth"] for l in LAB}, p=1)
        o[f"eta{T}_big_all"] = ratio_line("power above 220 km / real, guided members", {l: E[l]["big_all"] for l in LAB}, {l: E[l]["big_truth"] for l in LAB}, p=1)
        o[f"eta{T}_north_truth"] = ratio_line("net northward travel, real", {l: E[l]["north_truth_num"] for l in LAB}, {l: E[l]["amp_truth"] for l in LAB})
        o[f"eta{T}_north_free"] = ratio_line("net northward travel, control members", {l: E[l]["north_free_num"] for l in LAB}, {l: E[l]["amp_free"] for l in LAB})
        o[f"eta{T}_north_all"] = ratio_line("net northward travel, guided members", {l: E[l]["north_all_num"] for l in LAB}, {l: E[l]["amp_all"] for l in LAB})
        for k, nm in (("corr_free", "correlation with the real wave, control members"), ("corr_all", "correlation with the real wave, guided members"),
                      ("corr_all_mean", "correlation with the real wave, guided ensemble mean"), ("pair_all", "member-to-member correlation, guided")):
            o[f"eta{T}_{k}"] = line(nm, {l: E[l][k] for l in LAB})
        V = {l: R[l][f"vel{T}"] for l in LAB}
        print(f"--- ageostrophic velocity, semidiurnal fit over {'the first 6 h' if T == 6 else 'all 24 h'}, 140-260 km")
        for s, nm in (("free", "control members"), ("all", "guided members")):
            o[f"vel{T}_amp_{s}"] = ratio_line(f"amplitude / real, {nm}", {l: V[l][f"pv_{s}"] for l in LAB}, {l: V[l]["pv_truth"] for l in LAB}, tf=sq)
        for s, nm in (("truth", "real"), ("free", "control members"), ("all", "guided members")):
            txt = f"   {'a (along-gradient; wave 1, no wave velocity 0), ' + nm:58s}"; o[f"vel{T}_a_{s}"] = {}
            for l in LAB:
                v = ab(l, split, T, s); n = len(V[l][f"M_{s}"]); ci = boot(lambda ix: ab(l, split, T, s, ix), n)
                txt += f" | {l}: a {v[0]:.2f} [{ci[0, 0]:.2f}, {ci[1, 0]:.2f}], b {v[1]:.2f}"; o[f"vel{T}_a_{s}"][l] = [float(v[0]), float(ci[0, 0]), float(ci[1, 0]), float(v[1])]
            print(txt)
        for s, nm in (("truth", "real"), ("free", "control members"), ("all", "guided members")):
            o[f"vel{T}_rot_{s}"] = ratio_line(f"clockwise / anticlockwise power, {nm}", {l: V[l][f"cw_{s}"] for l in LAB}, {l: V[l][f"acw_{s}"] for l in LAB}, p=1)
        for k, nm in (("corr_free", "correlation with the real velocity, control members"), ("corr_all", "correlation with the real velocity, guided members"),
                      ("corr_all_mean", "correlation with the real velocity, guided ensemble mean")):
            o[f"vel{T}_{k}"] = line(nm, {l: V[l][k] for l in LAB})
    Q = {l: R[l]["niw"] for l in LAB}
    print("--- near-inertial motion, 24 h fit of uag + i vag, whole patch")
    for s, nm in (("free", "control members"), ("all", "guided members")):
        o[f"niw_amp_{s}"] = ratio_line(f"clockwise amplitude / real, {nm}", {l: Q[l][f"cw_{s}"] ** 2 for l in LAB}, {l: Q[l]["cw_truth"] ** 2 for l in LAB}, tf=np.sqrt)
    print("   " + f"{'clockwise / anticlockwise power (real, control, guided)':58s}" + "".join(f" | {l}: {Q[l]['ratio']['truth']:.1f}, {Q[l]['ratio']['free']:.1f}, {Q[l]['ratio']['all']:.1f}" for l in LAB))
    for tgt, tn in (("truth", "real 24 h fit"), ("ref", "97 h reference")):
        for key, kn in (("whole", "whole field"), ("pattern", "patch mean removed")):
            for k, nm in (("free", "control members"), ("all", "guided members"), ("all_mean", "guided ensemble mean"), ("skill", "skill of the guided mean")):
                o[f"niw_{tgt}_{key}_{k}"] = line(f"vs {tn}, {kn}: {nm}", {l: Q[l][f"{tgt}_{key}_{k}"] for l in LAB})
            dd = {l: Q[l][f"{tgt}_{key}_all"] - Q[l][f"{tgt}_{key}_free"] for l in LAB}
            txt = f"   {'vs ' + tn + ', ' + kn + ': guided minus control':58s}"
            for l in LAB:
                ci = boot(lambda ix: dd[l][ix].mean(), len(dd[l])); txt += f" | {l}: {fmt(dd[l].mean(), ci)}, better in {(dd[l] > 0).sum()} of {len(dd[l])}"
                o[f"niw_{tgt}_{key}_gain_{l}"] = [float(dd[l].mean()), float(ci[0]), float(ci[1]), int((dd[l] > 0).sum())]
            print(txt)
        med = lambda a: np.median(a)
        o[f"niw_{tgt}_phase_all"] = line(f"vs {tn}: timing error of the patch mean, guided (deg)", {l: np.median(Q[l][f"{tgt}_phase_all"], 1) for l in LAB}, p=0, stat=med)
        o[f"niw_{tgt}_phase_free"] = line(f"vs {tn}: timing error of the patch mean, control (deg)", {l: np.median(Q[l][f"{tgt}_phase_free"], 1) for l in LAB}, p=0, stat=med)
    out[split] = o
json.dump(out, open(f"{OUT}/seq_compare.json", "w"), indent=1)

# ---- figure: paired per-sequence values, reference run against each other run ---------------
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"; COL = ["#8a8a8a", "#257de0", "#f47230", "#00b894"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
PAN = [("sea level, semidiurnal: correlation of the\nguided ensemble mean with the real wave", lambda r: r["eta24"]["corr_all_mean"], (-0.6, 1)),
       ("velocity, semidiurnal: correlation of the\nguided ensemble mean with the real velocity", lambda r: r["vel24"]["corr_all_mean"], (-0.6, 1)),
       ("near-inertial: correlation of the guided\nensemble mean with the real amplitude", lambda r: r["niw"]["truth_whole_all_mean"], (-0.6, 1)),
       ("sea level, semidiurnal amplitude of guided\nmembers / real, 90-260 km (1 = right)", lambda r: np.sqrt(r["eta24"]["amp_all"] / r["eta24"]["amp_truth"]), (0, 4.2))]
fig, axs = plt.subplots(2, 4, figsize=(15.5, 7.6)); fig.subplots_adjust(top=0.86, bottom=0.07, left=0.06, right=0.985, wspace=0.28, hspace=0.42)
for i, split in enumerate(SPLITS):
    for j, (title, fn, yl) in enumerate(PAN):
        ax = axs[i, j]; vals = [fn(res[l][split]) for l in LAB]
        for k in range(len(vals[0])):
            ax.plot(range(len(LAB)), [v[k] for v in vals], color="#c9c9c9", lw=0.9, zorder=1)
        for x, (v, c) in enumerate(zip(vals, COL)):
            ax.plot(np.full(len(v), x), v, "o", color=c, ms=5, mec="white", mew=0.7, zorder=2)
            ax.plot([x - 0.22, x + 0.22], [v.mean()] * 2, color=c, lw=2.6, zorder=3); ax.text(x + 0.26, v.mean(), f"{v.mean():.2f}", va="center", fontsize=8.5)
        ax.axhline(1 if j == 3 else 0, color=INK, lw=0.9, zorder=0)
        ax.set_xticks(range(len(LAB))); ax.set_xticklabels(LAB); ax.set_xlim(-0.5, len(LAB) - 0.3); ax.set_ylim(*yl)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        if i == 0:
            ax.set_title(title, fontsize=9.5, loc="left")
        if j == 0:
            ax.set_ylabel(ROW[split], fontsize=10, color=INK)
fig.suptitle("Wave diagnostics of the 24 h sequences, method against method on the same 8 sequences (dots: sequences, bar and number: mean)",
             fontsize=11.5, x=0.06, ha="left", y=0.96)
fig.savefig(f"{OUT}/fig_seq_compare.png", dpi=125)
print("\nwrote", f"{OUT}/fig_seq_compare.png")
