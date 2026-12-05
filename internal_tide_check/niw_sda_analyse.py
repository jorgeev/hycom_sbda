"""Near-inertial motion in the SBDA sequences: is it there, and does guidance put it right?

    python internal_tide_check/niw_sda_analyse.py <out dir>       # reads niw_sda_amplitudes.npz

``A_cw`` is the clockwise amplitude at the local inertial frequency from the 24 h fit of
``uag + i vag`` (``niw_sda_compute.py``). Near-inertial motion is mostly larger than a 466 km
patch, so everything here is in physical space on the whole patch (no window, no band).

1. validity of the 24 h fit on real data against the 97 h reference;
2. amplitude, clockwise / anticlockwise power, and the share of the power that is uniform
   over the patch, for real, unguided control and guided sequences;
3. agreement with the real amplitude of the same date (complex pattern correlation: amplitude
   pattern and timing both have to be right), for the whole field, its patch mean and the rest;
4. which rotation period explains most variance (scan), against the local inertial period.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = sys.argv[1]
RUN = sys.argv[2] if len(sys.argv) > 2 else "tide_nt_sda_nocap"      # only used in the figure title
d = np.load(f"{OUT}/niw_sda_amplitudes.npz")
PER = d["periods"]; OMEGA = 7.2921e-5; T = 24; t = np.arange(T) - (T - 1) / 2
SRC = ("truth", "free", "all"); NAME = {"ref": "real, 97 h reference", "truth": "real, 24 h fit", "free": "unguided control", "all": "guided"}
ROW = {"train": "training dates", "val": "validation dates"}
rms = lambda a: 1e2 * np.sqrt((np.abs(a) ** 2).mean())


def pc(a, b):                                        # complex pattern correlation (real part) over the patch
    return (a * np.conj(b)).sum((-1, -2)).real / np.sqrt((np.abs(a) ** 2).sum((-1, -2)) * (np.abs(b) ** 2).sum((-1, -2)))


def sk(a, b):
    return 1 - (np.abs(a - b) ** 2).sum((-1, -2)) / (np.abs(b) ** 2).sum((-1, -2))


res = {}
for split in ("train", "val"):
    lat = d[f"{split}_lat"]; n = lat.shape[0]
    Tin = 2 * np.pi / (2 * OMEGA * np.sin(np.deg2rad(lat.mean((1, 2)))) * 3600.0)
    A = {s: d[f"{split}_{s}"] for s in SRC + ("ref",)}; full = d[f"{split}_nfr"] >= 96
    print(f"\n################ {ROW[split]}: starts {d[f'{split}_starts'].tolist()}, inertial period {Tin.min():.1f}-{Tin.max():.1f} h")
    at, ar = A["truth"][0][full], A["ref"][0][full]
    c = np.abs((at * np.conj(ar)).sum()) / np.sqrt((np.abs(at) ** 2).sum() * (np.abs(ar) ** 2).sum()); g = np.abs((at * np.conj(ar)).sum()) / (np.abs(ar) ** 2).sum()
    print(f"1. 24 h fit against the 97 h reference on real data ({int(full.sum())} sequences with a full reference): coherence {c:.2f}, gain {g:.2f}; "
          f"per sequence correlation {np.round(pc(at, ar), 2).tolist()}")
    print("2. source                  clockwise inertial (cm/s) | anticlockwise | power ratio | uniform share of clockwise power | M2 clockwise (cm/s)")
    r = {"fit_coh": float(c), "fit_gain": float(g), "Tin": Tin.tolist()}
    for s in ("ref",) + SRC:
        a = A[s]; mean = a[0].mean((-1, -2), keepdims=True)
        uni = float((np.abs(mean) ** 2).mean() / (np.abs(a[0]) ** 2).mean())
        print(f"   {NAME[s]:22s} {rms(a[0]):8.2f}                 | {rms(a[1]):6.2f}        | {(rms(a[0]) / rms(a[1])) ** 2:7.1f}     | {uni:6.2f}                           | {rms(a[2]):5.2f}")
        r[s] = dict(cw=float(rms(a[0])), acw=float(rms(a[1])), uniform=uni, m2=float(rms(a[2])),
                    cw_seq=[float(rms(a[0][i])) for i in range(n)])
    print("3. agreement of the clockwise inertial amplitude with the real one of the same date")
    for tgt in ("truth", "ref"):
        b = A[tgt][0]; q = {}
        for part, f_ in (("whole field", lambda a: a), ("pattern (patch mean removed)", lambda a: a - a.mean((-1, -2), keepdims=True))):
            bt = f_(b); cf = pc(f_(A["free"][0]), bt[:, None]); ca = pc(f_(A["all"][0]), bt[:, None])
            fm, am = f_(A["free"][0].mean(1)), f_(A["all"][0].mean(1))
            pr = lambda x: np.mean([pc(f_(x[:, i]), f_(x[:, j])).mean() for i in range(x.shape[1]) for j in range(i + 1, x.shape[1])])
            q[part] = dict(free=cf, all=ca, free_mean=pc(fm, bt), all_mean=pc(am, bt), skill=sk(am, bt), skill_free=sk(fm, bt), pair_free=pr(A["free"][0]), pair_all=pr(A["all"][0]))
            print(f"   vs {NAME[tgt]:20s} {part:29s}: control members {cf.mean():+.2f}, guided members {ca.mean():+.2f} (per sequence {np.round(ca.mean(1), 2).tolist()}); "
                  f"ensemble mean: control {q[part]['free_mean'].mean():+.2f}, guided {q[part]['all_mean'].mean():+.2f}; skill of the guided mean {q[part]['skill'].mean():+.2f} "
                  f"(control {q[part]['skill_free'].mean():+.2f}); member-to-member: control {q[part]['pair_free']:.2f}, guided {q[part]['pair_all']:.2f}")
        # patch mean: amplitude ratio and timing error
        mt = b.mean((-1, -2)); ma = A["all"][0].mean((-1, -2)); mf = A["free"][0].mean((-1, -2))
        ph = lambda m: np.degrees(np.angle(m * np.conj(mt[:, None])))
        print(f"   vs {NAME[tgt]:20s} patch-mean rotation: |guided| / |real| median {np.median(np.abs(ma) / np.abs(mt[:, None])):.2f}, |control| / |real| {np.median(np.abs(mf) / np.abs(mt[:, None])):.2f}; "
              f"phase error, median absolute: guided {np.median(np.abs(ph(ma))):.0f} deg, control {np.median(np.abs(ph(mf))):.0f} deg (90 = no information); "
              f"real patch-mean amplitude {np.round(1e2 * np.abs(mt), 1).tolist()} cm/s")
        r[f"skill_{tgt}"] = {p: {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in qq.items()} for p, qq in q.items()}
        r[f"phase_{tgt}"] = dict(all=ph(ma).tolist(), free=ph(mf).tolist(), amp_true=(1e2 * np.abs(mt)).tolist(), amp_all=(1e2 * np.abs(ma)).tolist(), amp_free=(1e2 * np.abs(mf)).tolist())
    print("4. share of the detrended variance explained by a rotation of a trial period (whole patch), mean over sequences")
    print("   period h            " + " ".join(f"{p:5d}" for p in PER))
    for s in SRC:
        sc = d[f"{split}_scan_{s}"]; m = sc.reshape(-1, len(PER)).mean(0)
        print(f"   {NAME[s]:20s}" + " ".join(f"{v:5.2f}" for v in m) + f"   best {PER[np.argmax(m)]} h")
        r[f"scan_{s}"] = m.tolist()
    bt = PER[np.argmax(d[f"{split}_scan_truth"], -1)]
    print(f"   best period per real sequence {bt.tolist()} against the local inertial period {np.round(Tin, 1).tolist()}")
    res[split] = r
json.dump(res, open(f"{OUT}/niw_sda_summary.json", "w"), indent=1)

# ---- figure ------------------------------------------------------------------------------
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"; REAL, CTRL, GUID, MEAN = INK, "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(15.5, 9.6))
gt = fig.add_gridspec(1, 3, top=0.90, bottom=0.56, left=0.06, right=0.985, wspace=0.24)
gb = fig.add_gridspec(1, 4, top=0.43, bottom=0.07, left=0.06, right=0.985, wspace=0.26)
rng = np.random.default_rng(0)
ax = fig.add_subplot(gt[0, 0])
for j, split in enumerate(("train", "val")):
    for k, (s, col) in enumerate((("truth", REAL), ("free", CTRL), ("all", GUID))):
        v = res[split][s]["cw_seq"]; x0 = j * 4 + k
        ax.plot(x0 + rng.uniform(-0.18, 0.18, len(v)), v, "o", color=col, ms=4, alpha=0.55, mec="none")
        ax.plot([x0 - 0.3, x0 + 0.3], [res[split][s]["cw"]] * 2, color=col, lw=2.5)
ax.set_xticks([1, 5]); ax.set_xticklabels(["training dates", "validation dates"]); ax.set_ylim(0, None)
ax.set_ylabel("clockwise inertial amplitude, rms over the patch (cm/s)")
ax.set_title("how much near-inertial motion (dots: sequences, bar: all)", fontsize=10, loc="left")
for lab, col in (("real", REAL), ("unguided control", CTRL), ("guided", GUID)):
    ax.plot([], [], "s", color=col, label=lab)
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax = fig.add_subplot(gt[0, 1]); ax.axhline(0, color=INK, lw=1)
for j, split in enumerate(("train", "val")):
    q = res[split]["skill_truth"]["whole field"]
    for k, (key, col) in enumerate((("free", CTRL), ("all", GUID), ("all_mean", MEAN))):
        v = np.array(q[key]); v = v.mean(1) if v.ndim == 2 else v; x0 = j * 4 + k
        ax.plot(x0 + rng.uniform(-0.18, 0.18, len(v)), v, "o", color=col, ms=4, alpha=0.55, mec="none")
        ax.plot([x0 - 0.3, x0 + 0.3], [v.mean()] * 2, color=col, lw=2.5)
ax.set_xticks([1, 5]); ax.set_xticklabels(["training dates", "validation dates"]); ax.set_ylim(-1, 1.02)
ax.set_ylabel("pattern correlation with the real amplitude")
ax.set_title("does it match the real near-inertial motion of that date?", fontsize=10, loc="left")
for lab, col in (("control members", CTRL), ("guided members", GUID), ("guided ensemble mean", MEAN)):
    ax.plot([], [], "s", color=col, label=lab)
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax = fig.add_subplot(gt[0, 2])
ax.axhline(90, color=INK2, lw=1); ax.text(6.4, 92, "90 = no information", fontsize=7.5, color=INK2, ha="right", va="bottom")
for j, split in enumerate(("train", "val")):
    for k, (key, col) in enumerate((("free", CTRL), ("all", GUID))):
        v = np.median(np.abs(np.array(res[split]["phase_truth"][key])), 1); x0 = j * 4 + k + 0.5
        ax.plot(x0 + rng.uniform(-0.18, 0.18, len(v)), v, "o", color=col, ms=4, alpha=0.55, mec="none")
        ax.plot([x0 - 0.3, x0 + 0.3], [np.median(np.abs(np.array(res[split]["phase_truth"][key])))] * 2, color=col, lw=2.5)
ax.set_xticks([1, 5]); ax.set_xticklabels(["training dates", "validation dates"]); ax.set_ylim(0, 180); ax.set_yticks([0, 45, 90, 135, 180]); ax.set_xlim(-0.2, 6.5)
ax.set_ylabel("phase error of the patch-mean rotation (degrees)")
ax.set_title("is the timing of the rotation right? (17 degrees = 1 hour)", fontsize=10, loc="left")
for lab, col in (("control members", CTRL), ("guided members", GUID)):
    ax.plot([], [], "s", color=col, label=lab)
ax.legend(frameon=False, fontsize=8, loc="upper left")
for a in fig.axes:
    a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
G1 = np.stack([np.ones(T), t], 1); PG1 = np.linalg.pinv(G1); detr = lambda z: 1e2 * (z - (z @ PG1.T) @ G1.T)
k = 0
for split in ("train", "val"):
    c = np.array(res[split]["skill_truth"]["whole field"]["all_mean"]); order = np.argsort(c)
    for i, tag in ((int(order[-1]), "best"), (int(order[len(c) // 2]), "median")):
        ax = fig.add_subplot(gb[0, k]); k += 1
        zt = detr(d[f"{split}_ts_truth"][i]); za = detr(d[f"{split}_ts_all"][i].mean(0)); zf = detr(d[f"{split}_ts_free"][i])
        for m in range(2):
            ax.plot(zf[m].real, zf[m].imag, color=CTRL, lw=0.9, alpha=0.6)
        ax.plot(zt.real, zt.imag, color=REAL, lw=2); ax.plot(zt.real[0], zt.imag[0], "o", color=REAL, ms=5)
        ax.plot(za.real, za.imag, color=GUID, lw=2); ax.plot(za.real[0], za.imag[0], "o", color=GUID, ms=5)
        lim = 1.15 * max(np.abs(zt).max(), np.abs(za).max(), np.abs(zf[:2]).max()); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.axhline(0, color=GRID, lw=0.8, zorder=0); ax.axvline(0, color=GRID, lw=0.8, zorder=0)
        ax.set_title(f"{ROW[split]}, {tag} sequence (r = {c[i]:+.2f})", fontsize=9, loc="left"); ax.set_xlabel("uag (cm/s)")
        if k == 1:
            ax.set_ylabel("vag (cm/s)")
            ax.plot([], [], color=REAL, lw=2, label="real"); ax.plot([], [], color=GUID, lw=2, label="guided ensemble mean"); ax.plot([], [], color=CTRL, lw=0.9, label="two control members")
            ax.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.text(0.06, 0.475, "Patch-mean ageostrophic velocity over the 24 h of a sequence, mean and trend removed (dot = first hour; a near-inertial wave turns clockwise).",
         fontsize=9.5, color=INK)
fig.suptitle(f"Near-inertial motion in the SBDA sequences ({RUN}, 256-pixel patches, 8 sequences x 8 members)", fontsize=11, x=0.06, ha="left", y=0.965)
fig.savefig(f"{OUT}/fig_niw_sda.png", dpi=125)
print("\nwrote", f"{OUT}/fig_niw_sda.png")
