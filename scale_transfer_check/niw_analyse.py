"""Read the near-inertial readout of niw_compute.py: native pair (native and 2x tiles) and the 2x fine-tuned pair.

    python scale_transfer_check/niw_analyse.py <niw_video.npz> <niw_video_<tag>.npz> <out dir>

Per noise level and wavelength group, three cases (native pair on native tiles = target, native pair
on 2x tiles, fine-tuned pair on 2x tiles):

* kept     1 + sum Re<w_d' - w_t', w_ni'> / sum |w_ni'|^2: share of the near-inertial rotation within
           the window that the denoised window keeps (1 = all, 0 = none; regression, so noise does not lower it)
* corr     correlation of the denoised within-window velocity change w_d' with w_ni' (the truth's own
           value is printed: other fast motion, e.g. the tide, lowers it)
* skill    1 - sum |w_d' - w_t'|^2 / sum |w_t'|^2, all fast motion in the window
* kept0    as kept, for the instantaneous near-inertial velocity (window mean included)
and for the noisy input its correlation (how much the noise hides the wave).
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAT, FT, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
a, b = np.load(NAT, allow_pickle=True), np.load(FT, allow_pickle=True)
sig = a["sigmas"]; assert np.array_equal(sig, b["sigmas"]) and np.array_equal(a["tiles_mean2"], b["tiles_mean2"])
for k in ("ni", "t_v", "t_x"):
    assert np.allclose(a[f"{k}_mean2"], b[f"{k}_mean2"])
E = a["edges_km"]
GROUPS = [("> 250 km", [0, 1]), ("140-250 km", [2]), ("70-140 km", [3]), ("25-70 km", [4])]
_m = json.loads(str(b["meta"])); step = _m.get("step_small")
if _m.get("step_large", step) != step:
    step = f"small {step}, large {_m['step_large']}"
CASES = [("native prior, native tiles (target)", a, "native", "#257de0", "o-"),
         ("native prior, 2x tiles", a, "mean2", "#f47230", "s--"),
         (f"fine-tuned prior (step {step}), 2x tiles", b, "mean2", "#00b894", "D-")]


def metrics(z, v, g):
    s = lambda k: z[f"{k}_{v}"][..., g].sum(-1).sum(0)          # sum over tiles and bands of the group
    ni, ni0, tv, tx = s("ni"), s("ni0"), s("t_v"), s("t_x")
    return {"kept": 1 + s("d_xe") / ni, "corr": s("d_x") / np.sqrt(s("d_v") * ni), "corr_t": tx / np.sqrt(tv * ni),
            "corr_n": s("n_x") / np.sqrt(s("n_v") * ni), "skill": 1 - s("d_e") / tv, "kept0": 1 + s("d_xe0") / ni0,
            "share": 1 - (tv - 2 * tx + ni) / tv}


lines = []
for gname, g in GROUPS:
    lines.append(f"\n== {gname} ==")
    for lab, z, v, *_ in CASES:
        m = metrics(z, v, g)
        lines.append(f"  {lab}: truth corr with near-inertial {m['corr_t']:.2f}, near-inertial share of the window's velocity change {m['share']:.2f}")
        lines.append("    sigma   " + " ".join(f"{s:6g}" for s in sig))
        for k in ("kept", "kept0", "corr", "corr_n", "skill"):
            lines.append(f"    {k:7s} " + " ".join(f"{x:6.2f}" for x in m[k]))
txt = "\n".join(lines); print(txt)
open(os.path.join(OUT, "tables_niw.txt"), "w").write(txt + "\n")

INK2, GRID = "#666666", "#e3e3e3"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(2, 3, figsize=(14, 8.2))
fig.subplots_adjust(left=0.06, right=0.98, top=0.85, bottom=0.08, hspace=0.45, wspace=0.25)
for r, (key, ylab) in enumerate((("kept", "near-inertial rotation kept"), ("corr", "correlation with the near-inertial change"))):
    for cidx, (gname, g) in enumerate(GROUPS[:3]):
        ax = axs[r, cidx]
        for lab, z, v, col, st in CASES:
            m = metrics(z, v, g)
            ax.plot(sig, m[key], st, color=col, lw=2, ms=5, mec="white", mew=0.8, label=lab)
            if key == "corr":
                ax.axhline(m["corr_t"], color=col, lw=0.8, ls=":")
                if v == "mean2" and z is a:
                    ax.plot(sig, m["corr_n"], ":", color=INK2, lw=1.2, label="noisy 2x input")
        ax.set_xscale("log"); ax.set_xticks(sig); ax.set_xticklabels([f"{s:g}" for s in sig]); ax.minorticks_off()
        ax.axvline(0.5, color="#b5b5b5", lw=1, ls=":"); ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_ylim(0, 1.15 if key == "kept" else 1.0); ax.axhline(1 if key == "kept" else 0, color="#b5b5b5", lw=1)
        ax.set_xlabel("noise level sigma"); ax.set_ylabel(ylab)
        ax.set_title(f"{'ab'[r]}{cidx + 1}. {gname}", loc="left", fontsize=10)
h, l = axs[1, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.935))
fig.suptitle("Near-inertial waves through one denoiser call: rotation of (uag, vag) within the 6-hour window, against a 97 h fit "
             "of the real record (16 training-date windows)", fontsize=10.5, y=0.985)
fig.text(0.5, 0.012, "Top: share of the true near-inertial rotation the denoised window keeps (regression). Bottom: correlation "
         "of the denoised velocity change with it; dotted horizontal lines: the truth's own value (other fast motion lowers it).",
         ha="center", fontsize=8, color=INK2)
lab = os.path.basename(FT).split("ft2x_s")[-1].removesuffix(".npz"); p = os.path.join(OUT, f"fig_niw_step{lab}.png"); fig.savefig(p, dpi=130, facecolor="white"); print("wrote", p)
