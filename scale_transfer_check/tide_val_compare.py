"""Training dates against validation dates: semidiurnal sea level and velocity through the video prior.

    python scale_transfer_check/tide_val_compare.py <dir>

Reads ``tide_video[_tag].npz`` and ``tide_uv_video[_tag].npz`` for the tags '' (training
dates), ``val_clamp`` (validation dates, year fraction clipped to the trained range) and
``val_asis`` (validation dates, year fraction as it is). Band 140-250 km. Prints skill,
amplitude kept and pattern correlation per noise level and writes ``fig_tide_train_val.png``.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = sys.argv[1]
K = 1                                                                  # 140-250 km
SETS = [("", "training dates", "#257de0"), ("_val_clamp", "validation dates, year fraction clipped", "#f47230"),
        ("_val_asis", "validation dates, year fraction as is", "#00b894")]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
N = 256; HN = (np.outer(np.hanning(N), np.hanning(N)) ** 2).mean()
rng = np.random.default_rng(0)


def boot(per_e, per_t):
    b = [1 - per_e[i].sum(0) / per_t[i].sum(0) for i in (rng.integers(0, len(per_t), len(per_t)) for _ in range(500))]
    return np.percentile(np.array(b), [5, 95], axis=0)


R = {}
for tag, name, col in SETS:
    fe, fv = os.path.join(D, f"tide_video{tag}.npz"), os.path.join(D, f"tide_uv_video{tag}.npz")
    if not (os.path.exists(fe) and os.path.exists(fv)):
        continue
    e = np.load(fe, allow_pickle=True); v = np.load(fv, allow_pickle=True); sig = e["sigmas"]
    for var in ("native", "mean2"):
        fr = e[f"tiles_{var}"][:, 0]; frames = np.unique(fr)
        pt = e[f"pt_{var}"][:, K]; ed = e[f"ed_{var}"][:, :, K]; pd = e[f"pd_{var}"][:, :, K]
        tv = v[f"t_v_{var}"][:, :, K].sum(1); dv = v[f"d_v_{var}"][:, :, :, K].sum(2); de = v[f"d_e_{var}"][:, :, :, K].sum(2)
        R[(tag, var)] = dict(
            sig=sig,
            eta=dict(amp=1e3 * np.sqrt(pt.mean() / (N ** 4 * HN)), skill=1 - ed.sum(0) / pt.sum(), noisy=1 - e[f"en_{var}"][:, :, K].sum(0) / pt.sum(),
                     kept=np.sqrt(pd.sum(0) / pt.sum()), corr=e[f"xd_re_{var}"][:, :, K].sum(0) / np.sqrt(pd.sum(0) * pt.sum()),
                     ci=boot(np.stack([ed[fr == f].sum(0) for f in frames]), np.stack([pt[fr == f].sum() for f in frames]))),
            vel=dict(amp=1e2 * np.sqrt(v[f"t_v_{var}"][:, :, K].mean(0) / (N ** 4 * HN)), skill=1 - de.sum(0) / tv.sum(),
                     noisy=1 - v[f"n_e_{var}"][:, :, :, K].sum((0, 2)) / tv.sum(), kept=np.sqrt(dv.sum(0) / tv.sum()),
                     corr=v[f"d_x_{var}"][:, :, :, K].sum((0, 2)).real / np.sqrt(dv.sum(0) * tv.sum()),
                     ci=boot(np.stack([de[fr == f].sum(0) for f in frames]), np.stack([tv[fr == f].sum() for f in frames]))))

have = [s for s in SETS if (s[0], "native") in R]
for var, vname in (("native", "native 1.8 km tiles"), ("mean2", "2x block-mean tiles")):
    for q, qname in (("eta", "sea level"), ("vel", "velocity")):
        print(f"\n===== {qname}, {vname}, 140-250 km: skill [5-95 %] / amplitude kept / correlation of the denoised window   (noisy-input skill)")
        print("  true amplitude: " + "; ".join(f"{name}: {np.round(R[(tag, var)][q]['amp'], 2)} {'mm' if q == 'eta' else 'cm/s (uag, vag)'}" for tag, name, _ in have))
        print("   sigma | " + " | ".join(f"{name:38s}" for _, name, _ in have))
        for si, s_ in enumerate(R[(have[0][0], var)]["sig"]):
            print(f"  {s_:6g} | " + " | ".join(
                f"{r['skill'][si]:+.2f} [{r['ci'][0, si]:+.2f},{r['ci'][1, si]:+.2f}] / {r['kept'][si]:.2f} / {r['corr'][si]:+.2f} ({r['noisy'][si]:+8.2f})"
                for r in (R[(tag, var)][q] for tag, _, _ in have)))

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.6), sharex=True, sharey=True)
fig.subplots_adjust(top=0.90, bottom=0.08, left=0.075, right=0.985, wspace=0.08, hspace=0.20)
for i, (q, qname) in enumerate((("eta", "sea level"), ("vel", "ageostrophic velocity"))):
    for j, (var, vname) in enumerate((("native", "native 1.8 km tiles"), ("mean2", "2x block-mean tiles"))):
        ax = axs[i, j]; ax.axhline(0, color=INK2, lw=1); ax.axhline(1, color=INK2, lw=1)
        for tag, name, col in have:
            r = R[(tag, var)][q]; sig = R[(tag, var)]["sig"]
            ax.fill_between(sig, np.clip(r["ci"][0], -0.6, None), np.clip(r["ci"][1], -0.6, None), color=col, alpha=0.16, lw=0)
            ax.plot(sig, np.clip(r["skill"], -0.6, None), "o-", color=col, lw=2, ms=4, label=name)
        r = R[(have[0][0], var)][q]
        ax.plot(sig, np.clip(r["noisy"], -0.6, None), "--", color=INK2, lw=1.2, label="same fit on the noisy input (training dates)")
        ax.set_xscale("log"); ax.set_ylim(-0.55, 1.05); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_title(f"{qname}, {vname}", fontsize=10, loc="left")
        if i == 1:
            ax.set_xlabel("noise level sigma (model units)")
        if j == 0:
            ax.set_ylabel("skill of the semidiurnal amplitude (1 = exact)")
axs[0, 1].legend(frameon=False, fontsize=8, loc="upper right")
fig.suptitle("Internal tide through the video prior, 140-250 km: training dates against validation dates (values below -0.55 are clipped)",
             fontsize=11, x=0.075, ha="left", y=0.965)
fig.savefig(os.path.join(D, "fig_tide_train_val.png"), dpi=130)
print("\nwrote", os.path.join(D, "fig_tide_train_val.png"))
