"""Maps in longitude / latitude of the near-inertial motion in the SBDA sequences.

    python internal_tide_check/niw_sda_maps.py <out dir>     # after niw_sda_compute.py and niw_sda_analyse.py

``A_cw`` is the clockwise inertial amplitude of ``uag + i vag`` from the 24 h fit. Two kinds of map:

* ``fig_niw_maps_{train,val}.png``: colour = amplitude ``|A_cw|``, arrows = the near-inertial
  velocity at the middle of the sequence. Columns: real, guided ensemble mean, one guided
  member, one unguided member; rows: four sequences from the best to the worst agreement.
  Arrows pointing the same way as in the real map mean the timing is right.
* ``fig_niw_maps_time.png``: the near-inertial velocity ``A_cw e^{-i f t}`` at hours 0, 6, 12
  and 18 for the best training and the best validation sequence, real against guided mean
  (colour = eastward component); the arrows turn clockwise by about 100 degrees per panel.
"""
import datetime as dt
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = sys.argv[1]
RUN = sys.argv[2] if len(sys.argv) > 2 else "tide_nt_sda_nocap"      # run folder under aws_runs/runs
ROOT = f"aws_runs/runs/{RUN}/s0090000_l0090000"
d = np.load(f"{OUT}/niw_sda_amplitudes.npz"); S = json.load(open(f"{OUT}/niw_sda_summary.json"))
from grid import N
OMEGA = 7.2921e-5; Q = max(2, round(22 * N / 256)); q0 = Q // 2
INK, INK2 = "#191919", "#666666"; ROW = {"train": "training dates", "val": "validation dates"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
GEO = {}
for split in ("train", "val"):
    z = np.load(f"{ROOT}/{split}/hat_s3/samples_sda_video_256_free.npz", allow_pickle=True)
    GEO[split] = (z["lon"].astype(float), z["lat"].astype(float), z["time_unix"][:, 0])
    assert np.array_equal(z["starts"], d[f"{split}_starts"])


def panel(ax, lon, lat, col, vec, vmax, cmap, vmin=0.0, scale=None):
    im = ax.pcolormesh(lon, lat, col, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    sl = (slice(q0, None, Q), slice(q0, None, Q))
    ax.quiver(lon[sl], lat[sl], vec.real[sl], vec.imag[sl], color=INK, angles="uv", scale=scale, scale_units="width", width=0.0045, headwidth=3.6)
    ax.set_aspect(1 / np.cos(np.deg2rad(lat.mean()))); ax.tick_params(length=2, labelsize=7.5)
    ax.set_xlim(lon.min(), lon.max()); ax.set_ylim(lat.min(), lat.max())
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


date = lambda u: dt.datetime.fromtimestamp(float(u), dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
for split in ("train", "val"):
    lonA, latA, t0 = GEO[split]
    A = {s: 1e2 * d[f"{split}_{s}"][0] for s in ("truth", "free", "all")}                      # cm/s
    c = np.array(S[split]["skill_truth"]["whole field"]["all_mean"]); cm = np.array(S[split]["skill_truth"]["whole field"]["all"]); order = np.argsort(c)[::-1]
    rows = [int(order[j]) for j in np.linspace(0, len(order) - 1, 4).round().astype(int)]      # 0, 2, 5, 7 of eight
    fig, axs = plt.subplots(4, 4, figsize=(14.2, 13.6)); fig.subplots_adjust(top=0.925, bottom=0.04, left=0.055, right=0.925, wspace=0.10, hspace=0.24)
    for r, i in enumerate(rows):
        lon, lat = lonA[i], latA[i]
        cols = [("real", A["truth"][i]), (f"guided ensemble mean, r = {c[i]:+.2f}", A["all"][i].mean(0)),
                (f"one guided member, r = {cm[i, 0]:+.2f}", A["all"][i, 0]), ("one unguided member", A["free"][i, 0])]
        vmax = np.percentile(np.abs(cols[0][1]), 99.5); scale = 9 * vmax
        for k, (title, a) in enumerate(cols):
            im = panel(axs[r, k], lon, lat, np.abs(a), a, vmax, "YlGnBu", scale=scale)
            axs[r, k].set_title(title, fontsize=8.5, loc="left")
            if k:
                axs[r, k].set_yticklabels([])
        axs[r, 0].set_ylabel(f"start {date(t0[i])}\nlatitude", fontsize=8)
        bb = axs[r, 3].get_position(); cb = fig.colorbar(im, cax=fig.add_axes([0.935, bb.y0, 0.008, bb.height])); cb.set_label("clockwise inertial amplitude (cm/s)", fontsize=7.5); cb.outline.set_visible(False)
    for k in range(4):
        axs[3, k].set_xlabel("longitude")
    fig.suptitle(f"Near-inertial motion on {ROW[split]}: amplitude (colour) and velocity at the middle of the 24 h sequence (arrows).\n"
                 "Four sequences from the best to the worst agreement of the guided ensemble mean with the real field. No velocity is observed.",
                 fontsize=10.5, x=0.055, ha="left", y=0.985)
    fig.savefig(f"{OUT}/fig_niw_maps_{split}.png", dpi=110); plt.close(fig)
    print("wrote", f"{OUT}/fig_niw_maps_{split}.png", "sequences", rows, "r", np.round(c[rows], 2).tolist())

# ---- time evolution: best sequence of each split ------------------------------------------
HRS = (0, 6, 12, 18)
fig, axs = plt.subplots(4, 4, figsize=(14.2, 13.6)); fig.subplots_adjust(top=0.925, bottom=0.04, left=0.055, right=0.925, wspace=0.10, hspace=0.24)
r = 0
for split in ("train", "val"):
    lonA, latA, t0 = GEO[split]
    c = np.array(S[split]["skill_truth"]["whole field"]["all_mean"]); i = int(np.argmax(c)); lon, lat = lonA[i], latA[i]
    f = 2 * OMEGA * np.sin(np.deg2rad(lat.mean(1, keepdims=True))) * 3600.0                      # per row, rad per hour
    for name, a in ((f"{ROW[split]}, real", 1e2 * d[f"{split}_truth"][0][i]), (f"{ROW[split]}, guided ensemble mean (r = {c[i]:+.2f})", 1e2 * d[f"{split}_all"][0][i].mean(0))):
        if name.endswith("real"):
            vmax = np.percentile(np.abs(a), 99.5)
        for k, h in enumerate(HRS):
            w = a * np.exp(-1j * f * (h - 11.5))
            im = panel(axs[r, k], lon, lat, w.real, w, vmax, "RdBu_r", vmin=-vmax, scale=9 * vmax)
            axs[r, k].set_title(f"hour {h}", fontsize=8.5, loc="left")
            if k:
                axs[r, k].set_yticklabels([])
        axs[r, 0].set_ylabel(f"{name}\nstart {date(t0[i])}\nlatitude", fontsize=8)
        bb = axs[r, 3].get_position(); cb = fig.colorbar(im, cax=fig.add_axes([0.935, bb.y0, 0.008, bb.height])); cb.set_label("eastward near-inertial velocity (cm/s)", fontsize=7.5); cb.outline.set_visible(False)
        r += 1
for k in range(4):
    axs[3, k].set_xlabel("longitude")
fig.suptitle("Near-inertial velocity through the day, from the 24 h fit: best training sequence (top two rows) and best validation sequence (bottom two).\n"
             "Arrows = velocity, colour = its eastward component. The arrows turn clockwise, about 100 degrees between panels.", fontsize=10.5, x=0.055, ha="left", y=0.985)
fig.savefig(f"{OUT}/fig_niw_maps_time.png", dpi=110)
print("wrote", f"{OUT}/fig_niw_maps_time.png")
