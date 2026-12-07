"""One figure: the 2x fine-tuned pair against the native pair, from one denoiser call per tile.

    python scale_transfer_check/ft2x_figure.py <native dir> <ft dir> <tag> <out.png>

``<native dir>`` holds the native pair's ``denoise_video.npz``, ``tide_video.npz``, ``tide_uv_video.npz`` and
``inputs/inputs_video.npz``; ``<ft dir>`` the fine-tuned pair's ``*_<tag>.npz`` (mean2 tiles, same tiles,
noise and sigmas). Three cases throughout: native pair on native tiles (the target), native pair on the 2x
block-mean tiles, fine-tuned pair on the same 2x tiles. Panels: sea-level transfer penalty P (as in
denoise_analyse.py), sea-level power kept by wavelength at sigma 0.5, and the skill of the semidiurnal
internal tide at 140-250 km in sea level and in velocity (as in tide_analyse.py / tide_uv_analyse.py).
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dctn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiles import cut  # noqa: E402

NAT, FT, TAG, OUT = sys.argv[1:5]
DXN = 1.8183302
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
CASES = [("nat", "native prior, native tiles (1.8 km; target)", "#257de0", "o-"),
         ("n2x", "native prior, 2x tiles (3.6 km)", "#f47230", "s--"),
         ("ft", None, "#00b894", "D-")]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})

ld = lambda d, b, t="": np.load(os.path.join(d, f"{b}{t}.npz"), allow_pickle=True)
dn, df = ld(NAT, "denoise_video"), ld(FT, "denoise_video", f"_{TAG}")
meta = json.loads(str(df["meta"]))
step = meta.get("step_small", meta.get("step"))
if meta.get("step_large", step) != step:
    step = f"small {step}, large {meta['step_large']}"
CASES[2] = ("ft", f"fine-tuned prior (step {step}), 2x tiles", "#00b894", "D-")
sig = dn["sigmas"]
assert np.array_equal(sig, df["sigmas"]) and np.array_equal(dn["tiles_mean2"], df["tiles_mean2"])

# --- transfer penalty of sea level (channel 0), as denoise_analyse.py, all frames together
x = np.load(os.path.join(NAT, "inputs", "inputs_video.npz"), allow_pickle=True)["x"]


def spec(tiles, var):
    acc, n = 0.0, 0
    for f, b, q, y0, x0 in tiles:
        acc = acc + (dctn(cut(x[f], y0, x0, var, q)[:, 0].astype(np.float64), type=2, norm="ortho", axes=(-2, -1)) ** 2).sum(0)
        n += x.shape[1]
    return acc / n


S = {v: spec(dn[f"tiles_{v}"], v) for v in ("native", "mean2")}
em = {v: np.array([(S[v] * s * s / (S[v] + s * s)).mean() for s in sig]) for v in S}
A_nat = em["native"] / dn["mse_native"][:, :, 0].mean(0)
P = {"n2x": A_nat / (em["mean2"] / dn["mse_mean2"][:, :, 0].mean(0)),
     "ft": A_nat / (em["mean2"] / df["mse_mean2"][:, :, 0].mean(0))}

# --- power kept by wavelength at sigma 0.5, sea level
k5 = int(np.argmin(np.abs(sig - 0.5)))
bp = np.asarray(dn["band_px"], float)
keep = {"nat": dn["band_den_native"][:, k5, 0].sum(0) / dn["band_truth_native"][:, 0].sum(0),
        "n2x": dn["band_den_mean2"][:, k5, 0].sum(0) / dn["band_truth_mean2"][:, 0].sum(0),
        "ft": df["band_den_mean2"][:, k5, 0].sum(0) / df["band_truth_mean2"][:, 0].sum(0)}
km = {"nat": bp * DXN, "n2x": bp * 2 * DXN, "ft": bp * 2 * DXN}

# --- tide skill, 140-250 km (band index 1)
tn, tf = ld(NAT, "tide_video"), ld(FT, "tide_video", f"_{TAG}")
un, uf = ld(NAT, "tide_uv_video"), ld(FT, "tide_uv_video", f"_{TAG}")
eta = {"nat": 1 - tn["ed_native"].sum(0) / tn["pt_native"].sum(0), "n2x": 1 - tn["ed_mean2"].sum(0) / tn["pt_mean2"].sum(0),
       "ft": 1 - tf["ed_mean2"].sum(0) / tf["pt_mean2"].sum(0)}
eta_n = {"nat": 1 - tn["en_native"].sum(0) / tn["pt_native"].sum(0), "2x": 1 - tn["en_mean2"].sum(0) / tn["pt_mean2"].sum(0)}
vel = {"nat": 1 - un["d_e_native"].sum((0, 2)) / un["t_v_native"].sum((0, 1)),
       "n2x": 1 - un["d_e_mean2"].sum((0, 2)) / un["t_v_mean2"].sum((0, 1)),
       "ft": 1 - uf["d_e_mean2"].sum((0, 2)) / uf["t_v_mean2"].sum((0, 1))}
B = 1

fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.6))
fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.08, hspace=0.42, wspace=0.22)


def logx(ax):
    ax.set_xscale("log"); ax.set_xticks(sig); ax.set_xticklabels(["" if abs(s - 0.65) < 1e-6 else f"{s:g}" for s in sig]); ax.minorticks_off()
    ax.set_xlabel("noise level sigma (prior-std units)"); ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.axvline(0.5, color="#b5b5b5", lw=1, ls=":")


ax = axs[0, 0]
for c, lab, col, st in CASES[1:]:
    ax.plot(sig, P[c], st, color=col, lw=2, ms=5, mec="white", mew=0.8, label=lab)
ax.axhline(1, color=CASES[0][2], lw=2, label=CASES[0][1] + " (= 1)")
ax.axhspan(0, 1.25, color="#eef6ee", zorder=0)
ax.text(19, 0.55, "viable: P <= 1.25", fontsize=8.5, color=INK2, ha="right")
logx(ax); ax.set_yscale("log"); ax.set_yticks([0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.5", "1", "2", "4", "8"])
ax.set_ylim(0.5, 12); ax.set_ylabel("transfer penalty P (sea level)")
ax.set_title("a. Sea level: how much worse than the native prior on native tiles", loc="left", fontsize=10)

ax = axs[0, 1]
for c, lab, col, st in CASES:
    ax.plot(km[c], keep[c], st, color=col, lw=2, ms=5, mec="white", mew=0.8, label=lab)
ax.axhline(1, color="#b5b5b5", lw=1)
ax.set_xscale("log"); ax.invert_xaxis(); ax.set_xticks([500, 200, 100, 50, 20, 10]); ax.set_xticklabels(["500", "200", "100", "50", "20", "10"])
ax.minorticks_off(); ax.set_xlabel("wavelength (km)"); ax.set_ylim(0, 1.8); ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_ylabel("power of the denoised field / truth")
ax.set_title(f"b. Sea-level power kept at sigma {sig[k5]:g}, by wavelength", loc="left", fontsize=10)

for ax, val, ttl, ylab in ((axs[1, 0], eta, "c. Internal tide in sea level, 140-250 km", "skill of the semidiurnal amplitude (1 = exact)"),
                           (axs[1, 1], vel, "d. Internal tide in velocity, 140-250 km", "skill of the semidiurnal velocity (1 = exact)")):
    for c, lab, col, st in CASES:
        ax.plot(sig, val[c][:, B], st, color=col, lw=2, ms=5, mec="white", mew=0.8, label=lab)
    if val is eta:
        ax.plot(sig, eta_n["2x"][:, B], ":", color=INK2, lw=1.2, label="fit on the noisy 2x input alone")
    logx(ax); ax.axhline(0, color="#b5b5b5", lw=1); ax.set_ylim(-1.2 if val is eta else 0, 1.02)
    ax.set_ylabel(ylab); ax.set_title(ttl, loc="left", fontsize=10)

h, l = axs[1, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.935))
fig.suptitle("Video prior fine-tuned on 2x block-mean fields: one denoiser call per tile "
             "(96 tiles of 931 km, 16 training-date windows; same noise for every case)", fontsize=11, y=0.985)
fig.text(0.5, 0.012, "Dotted vertical line: switch between the two experts (sigma 0.5). Native tiles: 384 tiles of 466 km from the same "
         "windows. Skill = 1 - |fit of the denoised window - fit of the truth|^2 / |fit of the truth|^2.",
         ha="center", fontsize=8, color=INK2)
fig.savefig(OUT, dpi=140, facecolor="white")
print("wrote", OUT)
