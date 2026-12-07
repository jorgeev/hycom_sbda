"""Progress of the 2x fine-tune across tested snapshots: sea-level penalty and internal-tide skill.

    python scale_transfer_check/ft2x_progress.py <native dir> <ft eval dir> <out.png> <label> [<label> ...]

``<ft eval dir>/step<label>/`` holds the merged files of ``ft2x_merge.py`` (label = step, or <small>_l<large>).
Panels: sea-level transfer penalty P (as ft2x_figure.py), tide skill at 140-250 km in sea level and in
velocity, with the native pair on native tiles (target) and on 2x tiles for reference.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dctn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiles import cut  # noqa: E402

NAT, EV, OUT = sys.argv[1:4]; LABS = sys.argv[4:]
ld = lambda d, b: np.load(os.path.join(d, b), allow_pickle=True)
dn = ld(NAT, "denoise_video.npz"); sig = dn["sigmas"]
x = ld(NAT, "inputs/inputs_video.npz")["x"]


def spec(tiles, var):
    acc, n = 0.0, 0
    for f, b, q, y0, x0 in tiles:
        acc = acc + (dctn(cut(x[f], y0, x0, var, q)[:, 0].astype(np.float64), type=2, norm="ortho", axes=(-2, -1)) ** 2).sum(0)
        n += x.shape[1]
    return acc / n


S = {v: spec(dn[f"tiles_{v}"], v) for v in ("native", "mean2")}
em = {v: np.array([(S[v] * s * s / (S[v] + s * s)).mean() for s in sig]) for v in S}
A_nat = em["native"] / dn["mse_native"][:, :, 0].mean(0)
P = lambda d: A_nat / (em["mean2"] / d["mse_mean2"][:, :, 0].mean(0))
eta = lambda t, v: 1 - t[f"ed_{v}"].sum(0)[:, 1] / t[f"pt_{v}"].sum(0)[1]
vel = lambda u, v: 1 - u[f"d_e_{v}"].sum((0, 2))[:, 1] / u[f"t_v_{v}"].sum((0, 1))[1]
tn, un = ld(NAT, "tide_video.npz"), ld(NAT, "tide_uv_video.npz")
ref = {"target": (np.ones_like(sig), eta(tn, "native"), vel(un, "native")),
       "n2x": (P(dn), eta(tn, "mean2"), vel(un, "mean2"))}
ft = []
for lab in LABS:
    d = os.path.join(EV, f"step{lab}")
    ft.append((lab, (P(ld(d, "denoise_video.npz")), eta(ld(d, "tide_video.npz"), "mean2"), vel(ld(d, "tide_uv_video.npz"), "mean2"))))


def name(lab):
    s, _, l = lab.partition("_l")
    return f"step {s}" if not l else f"small {s}, large {l}"


INK2, GRID = "#666666", "#e3e3e3"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
greens = plt.cm.Greens(np.linspace(0.35, 0.95, len(ft)))
fig, axs = plt.subplots(1, 3, figsize=(16, 5.4))
fig.subplots_adjust(left=0.05, right=0.99, top=0.8, bottom=0.12, wspace=0.25)
titles = ("a. Sea-level transfer penalty P (1 = native prior on native tiles)", "b. Internal tide in sea level, 140-250 km",
          "c. Internal tide in velocity, 140-250 km")
ylabs = ("P", "skill of the semidiurnal amplitude", "skill of the semidiurnal velocity")
for k, ax in enumerate(axs):
    ax.plot(sig, ref["target"][k], "o-", color="#257de0", lw=2.2, ms=5, label="native prior, native tiles (target)")
    ax.plot(sig, ref["n2x"][k], "s--", color="#f47230", lw=1.8, ms=4, label="native prior, 2x tiles")
    for (lab, v), col in zip(ft, greens):
        ax.plot(sig, v[k], "D-", color=col, lw=1.6, ms=3.5, label=f"fine-tuned, {name(lab)}")
    ax.set_xscale("log"); ax.set_xticks(sig); ax.set_xticklabels(["" if abs(s - 0.65) < 1e-6 else f"{s:g}" for s in sig])
    ax.minorticks_off(); ax.axvline(0.5, color="#b5b5b5", lw=1, ls=":"); ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("noise level sigma"); ax.set_ylabel(ylabs[k]); ax.set_title(titles[k], loc="left", fontsize=10)
axs[0].set_yscale("log"); axs[0].set_yticks([0.5, 1, 2, 4, 8]); axs[0].set_yticklabels(["0.5", "1", "2", "4", "8"]); axs[0].set_ylim(0.35, 12)
axs[0].axhspan(0.35, 1.25, color="#eef6ee", zorder=0)
axs[1].set_ylim(-3.2, 1.05); axs[1].axhline(0, color="#b5b5b5", lw=1); axs[2].set_ylim(0.3, 1.02)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.93))
fig.suptitle("Video prior fine-tuned on the 2x grid: tested snapshots (dark = later). Sigma <= 0.5 uses the small expert, "
             "sigma > 0.5 the large one (dotted line).", fontsize=11, y=0.99)
fig.savefig(OUT, dpi=140, facecolor="white"); print("wrote", OUT)
