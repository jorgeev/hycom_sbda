"""Tables and figure of the scale-transfer check.

    python scale_transfer_check/denoise_analyse.py <dir>

``<dir>`` holds ``denoise_single.npz`` / ``denoise_video.npz`` (from ``denoise_compute.py``) and
``inputs/inputs_<prior>.npz`` (from ``pack_inputs.py``).

A raw error ratio between subsampled and native tiles is not interpretable: the two kinds of tile
have different variance and spectra. Each error is therefore divided by a linear anchor computed
from the tiles themselves. With ``S(k)`` the mean squared DCT coefficient of a tile population
(orthonormal DCT, so white noise of variance sigma^2 has ``S = sigma^2``):

* ``E_match = mean_k S sigma^2 / (S + sigma^2)``: the best filter that is diagonal in the DCT
  basis and knows that population's own spectrum;
* ``E_mis = mean_k [S_sub (1 - G)^2 + sigma^2 G^2]``, ``G = S_nat / (S_nat + sigma^2)``: the
  native population's filter applied to subsampled tiles (a prior with fixed pixel statistics).

``A = E_match / MSE_net`` is the prior's advantage over the matched linear filter.
``P = A_native / A_sub`` is the transfer penalty; ``P_lin = E_mis / E_match(sub)`` is what a
fixed-scale linear prior would pay. Decision rule, set before the run (sigma 0.05 to 5):
P <= 1.25 on every channel: the shortcut is viable; P >= 2 on sea level: it is not.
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

D = sys.argv[1]
LO, HI = 0.05, 5.0
SUBS = ("mean2", "skip2")
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
COL = {"native": "#257de0", "mean2": "#f47230", "skip2": "#00b894"}
NAME = {"native": "native 1.8 km", "mean2": "2x block mean", "skip2": "2x every 2nd pixel"}
rng = np.random.default_rng(0)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def spectra(x, tiles, var, frames):
    """Mean squared orthonormal-DCT coefficient per channel over the tiles of ``frames``: (C, 256, 256)."""
    acc, cnt = 0.0, 0
    for f, b, q, y0, x0 in tiles:
        if f not in frames:
            continue
        acc = acc + (dctn(cut(x[f], y0, x0, var, q).astype(np.float64), type=2, norm="ortho", axes=(-2, -1)) ** 2).sum(0)
        cnt += x.shape[1]
    return acc / cnt


def analyse(prior):
    r = np.load(os.path.join(D, f"denoise_{prior}.npz"), allow_pickle=True)
    z = np.load(os.path.join(D, "inputs", f"inputs_{prior}.npz"), allow_pickle=True)
    x = z["x"]; names = json.loads(str(r["vars"])); sig = r["sigmas"]; meta = json.loads(str(r["meta"]))
    split = z["split"].astype(str)
    groups = {g: set(np.where(split == g)[0].tolist()) for g in sorted(set(split))}
    sel = (sig >= LO) & (sig <= HI)
    res = {"sig": sig, "names": names, "groups": {}, "band_px": r["band_px"], "meta": meta}
    print(f"\n{'=' * 100}\n{prior} prior: step {meta.get('step', meta.get('step_small'))}, sigma_data {meta['sigma_data']}, "
          f"{len(r['tiles_native'])} native / {len(r['tiles_mean2'])} subsampled tiles, channels {names}")
    for g, frames in groups.items():
        fr = np.array(sorted(frames))
        S = {v: spectra(x, r[f"tiles_{v}"], v, frames) for v in ("native",) + SUBS}
        em = {v: np.array([(S[v] * s * s / (S[v] + s * s)).mean((1, 2)) for s in sig]) for v in S}       # (nsig, C)
        mis = {v: np.array([(S[v] * (1 - S["native"] / (S["native"] + s * s)) ** 2
                             + s * s * (S["native"] / (S["native"] + s * s)) ** 2).mean((1, 2)) for s in sig]) for v in SUBS}
        per = {}                                                                                           # frame -> mean MSE
        for v in S:
            t = r[f"tiles_{v}"]; m = r[f"mse_{v}"]
            per[v] = np.stack([m[t[:, 0] == f].mean(0) for f in fr])                                       # (nframe, nsig, C)
        mse = {v: per[v].mean(0) for v in S}
        A = {v: em[v] / mse[v] for v in S}
        P = {v: A["native"] / A[v] for v in SUBS}
        Plin = {v: mis[v] / em[v] for v in SUBS}
        boot = {v: [] for v in SUBS}
        for _ in range(500):
            i = rng.integers(0, len(fr), len(fr))
            for v in SUBS:
                boot[v].append((em["native"] / per["native"][i].mean(0)) / (em[v] / per[v][i].mean(0)))
        ci = {v: np.percentile(np.array(boot[v]), [5, 95], axis=0) for v in SUBS}
        tr = {v: r[f"band_den_{v}"][np.isin(r[f"tiles_{v}"][:, 0], fr)].sum(0)
              / r[f"band_truth_{v}"][np.isin(r[f"tiles_{v}"][:, 0], fr)].sum(0)[None] for v in S}          # (nsig, C, band)
        res["groups"][g] = dict(mse=mse, A=A, P=P, Plin=Plin, ci=ci, tr=tr, var={v: S[v].mean((1, 2)) for v in S})
        print(f"\n--- {prior}, {g} dates ({len(fr)} frames). Tile variance per channel (model units): "
              + "; ".join(f"{v} {np.round(S[v].mean((1, 2)), 2).tolist()}" for v in S))
        for ci_, ch in enumerate(names):
            print(f"\n  {ch}:  sigma | MSE native   mean2  raw ratio | advantage over linear: native  mean2  skip2 |"
                  f" penalty P mean2 [5-95%]   skip2 | linear-prior penalty mean2")
            for si, s in enumerate(sig):
                print(f"       {s:6g} | {mse['native'][si, ci_]:.3e} {mse['mean2'][si, ci_]:.3e} "
                      f"{mse['mean2'][si, ci_] / mse['native'][si, ci_]:6.2f} | {A['native'][si, ci_]:27.2f} {A['mean2'][si, ci_]:6.2f} "
                      f"{A['skip2'][si, ci_]:6.2f} | {P['mean2'][si, ci_]:9.2f} [{ci['mean2'][0, si, ci_]:.2f}-{ci['mean2'][1, si, ci_]:.2f}] "
                      f"{P['skip2'][si, ci_]:7.2f} | {Plin['mean2'][si, ci_]:8.2f}")
        print(f"\n  summary, sigma {LO:g}-{HI:g}: penalty P per channel (geometric mean, and range over sigma)")
        for v in SUBS:
            print(f"    {v}: " + "; ".join(f"{ch} {np.exp(np.log(P[v][sel, k]).mean()):.2f} ({P[v][sel, k].min():.2f}-{P[v][sel, k].max():.2f})"
                                             for k, ch in enumerate(names)))
        print("    linear-prior penalty P_lin (mean2): " + "; ".join(
            f"{ch} {np.exp(np.log(Plin['mean2'][sel, k]).mean()):.2f}" for k, ch in enumerate(names)))
        worst = P["mean2"][sel].max(0); ssh = np.exp(np.log(P["mean2"][sel, 0]).mean())
        verdict = ("viable (P <= 1.25 everywhere)" if worst.max() <= 1.25 else
                   "not viable without fine-tuning (P >= 2 on sea level)" if ssh >= 2 else "marginal")
        print(f"    decision rule -> {verdict}")
        sd = meta["sigma_data"]; wgt = (sig ** 2 + sd ** 2) / (sig * sd) ** 2
        print("  sanity, native: weighted MSE (training-loss units) per sigma "
              + ", ".join(f"{s:g}: {w * m:.3f}" for s, w, m in zip(sig, wgt, mse["native"].mean(1)))
              + f";  MSE/sigma^2 at sigma {sig[0]:g}: {mse['native'][0].mean() / sig[0] ** 2:.3f}")
        if prior == "single":                 # training draws ln(sigma) ~ N(0, 1.8); flat beyond the ladder's ends
            u = np.linspace(-6 * 1.8, 6 * 1.8, 4001); pdf = np.exp(-0.5 * (u / 1.8) ** 2); pdf /= pdf.sum()
            est = float((pdf * np.exp(np.interp(u, np.log(sig), np.log(wgt * mse["native"].mean(1))))).sum())
            print(f"  sanity, native: training-loss estimate over the training sigma distribution {est:.3f} "
                  f"(logged validation loss 0.22-0.24 at this step)")
        k = int(np.argmin(np.abs(sig - 0.5)))
        print(f"  power of the denoised field / power of the truth at sigma {sig[k]:g}, {names[0]}, by pixel wavelength "
              f"{r['band_px'].tolist()} px:")
        for v in S:
            print(f"    {v:6s} " + " ".join(f"{a:6.2f}" for a in tr[v][k, 0]))
    return res


R = {p: analyse(p) for p in ("single", "video") if os.path.exists(os.path.join(D, f"denoise_{p}.npz"))}

# ---- figure -------------------------------------------------------------------------------
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402


def plain_log(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks)); axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


rows = [(p, g) for p in R for g in R[p]["groups"]]
TITLE = {"single": "single-frame prior", "video": "video prior (two experts)"}
GNAME = {"train": "training dates", "val": "validation dates"}
fig, axes = plt.subplots(len(rows), 3, figsize=(15.5, 3.9 * len(rows)), squeeze=False)
for ri, (p, g) in enumerate(rows):
    res = R[p]; G = res["groups"][g]; sig = res["sig"]; names = res["names"]
    ax = axes[ri, 0]
    for v in ("native",) + SUBS:
        ax.plot(sig, G["A"][v][:, 0], "o-", color=COL[v], lw=2, ms=4, label=NAME[v])
    ax.axhline(1, color=INK2, lw=1)
    ax.set_xscale("log"); ax.set_yscale("log"); plain_log(ax.yaxis, [0.2, 0.5, 1, 2, 5, 10]); ax.set_ylim(0.2, 12)
    ax.set_xlabel("noise level sigma (model units)")
    ax.set_ylabel("advantage over the matched linear filter (1 = equal)"); ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title(f"{TITLE[p]}, {GNAME.get(g, g)}: {names[0]}", fontsize=10, loc="left")
    ax = axes[ri, 1]
    ax.axhspan(0.7, 1.25, color="#eaf6ee", zorder=0); ax.axhline(2, color=INK2, lw=1, ls=":"); ax.axhline(1, color=INK2, lw=1)
    for k in range(1, len(names)):
        ax.plot(sig, G["P"]["mean2"][:, k], "-", color="#a8a8a8", lw=1.2)
    ax.fill_between(sig, G["ci"]["mean2"][0, :, 0], G["ci"]["mean2"][1, :, 0], color=COL["mean2"], alpha=0.2, lw=0)
    ax.plot(sig, G["P"]["mean2"][:, 0], "o-", color=COL["mean2"], lw=2, ms=4)
    ax.plot(sig, G["Plin"]["mean2"][:, 0], "--", color=INK2, lw=1.2)
    ax.set_xscale("log"); ax.set_yscale("log"); plain_log(ax.yaxis, [1, 1.25, 2, 5, 10]); ax.set_ylim(0.7, 12)
    ax.set_xlim(sig[0] * 0.8, sig[-1] * 60)
    xl = sig[-1] * 1.25
    ax.text(xl, G["P"]["mean2"][-1, 0], names[0], fontsize=8, va="center", color=INK)
    ax.text(xl, min(G["Plin"]["mean2"][-1, 0], G["P"]["mean2"][-1, 0] / 1.3), f"{names[0]}, fixed-scale linear prior",
            fontsize=7.5, va="center", color=INK2)
    ax.text(xl, 0.86, "other six channels", fontsize=7.5, va="center", color=INK2)
    ax.text(sig[0], 0.73, "at or below 1.25: transfers (rule)", fontsize=7.5, color=INK2, va="bottom")
    ax.text(sig[0], 2.06, "2: not viable (rule)", fontsize=7.5, color=INK2, va="bottom")
    ax.set_xlabel("noise level sigma (model units)"); ax.set_ylabel("transfer penalty P, 2x block mean")
    ax.set_title("penalty by channel (band: 5-95 % over frames)", fontsize=10, loc="left")
    ax = axes[ri, 2]
    k = int(np.argmin(np.abs(sig - 0.5))); px = res["band_px"]
    for v in ("native",) + SUBS:
        ax.plot(px, G["tr"][v][k, 0], "o-", color=COL[v], lw=2, ms=4, label=NAME[v])
    ax.axhline(1, color=INK2, lw=1)
    ax.set_xscale("log", base=2); ax.set_xticks(px); ax.set_xticklabels([str(int(a)) for a in px]); ax.invert_xaxis()
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yscale("log"); plain_log(ax.yaxis, [0.1, 0.2, 0.5, 1, 2]); ax.set_ylim(0.1, 2.5)
    ax.set_xlabel("pixel wavelength (pixels)"); ax.set_ylabel("power of denoised field / power of truth")
    ax.set_title(f"what the prior keeps at sigma {sig[k]:g}: {names[0]}", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
for ax in axes.ravel():
    ax.grid(color=GRID, lw=0.6, which="major"); ax.set_axisbelow(True)
fig.suptitle("Do the current priors transfer to 2x-subsampled fields? One denoiser call per tile, real fields", fontsize=11, x=0.01, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(D, "fig_scale_transfer.png"), dpi=130)
print("\nwrote", os.path.join(D, "fig_scale_transfer.png"))
