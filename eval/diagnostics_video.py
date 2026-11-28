"""Generated video windows against real ones: spatial and temporal statistics.

    python -m eval.diagnostics_video --samples <dir|samples_video_<size>.npz> --out <dir> \
        [--floor-from <real-only file of another split>] [--n-boot 200] [--block-days 5]

Reads a file written by ``eval.gen_video`` and writes into ``--out``:

    summary.json   every scalar: value, 90 % interval, and the same statistic
                   for real-vs-real when --floor-from is given
    report.md      the tables, with how to read them
    fig1_window_*.png  fig2_spectra.png  fig3_decorrelation.png
    fig4_temporal.png  fig5_crosschannel.png  fig6_cycles.png

Conventions
* Everything is computed on NORMALISED anomalies (the file's units); only the
  quantities that mix channels physically (EKE, the rotation of the velocity,
  the SST tendency) are scaled by ``std``.
* A ratio is generated / real; 1 is right. The interval is a block bootstrap
  over ``--block-days`` blocks of windows, drawn separately for the two sides.
* ``floor`` is the same statistic for the real windows of ``--floor-from``
  (normally the train split) against the real windows of this file. A generated
  ratio that sits inside the spread of real-vs-real is not a detectable defect:
  the validation period is 36 days, a handful of independent mesoscale states.
* The six frames of a window are one sample of the slow field. Dispersion
  numbers therefore pool frames inside a window and resample WINDOWS.
* Geostrophic EKE comes from the SSH channel's anomaly and ageostrophic EKE
  from uag/vag; they are reported separately and not summed, because with a
  tide-free SSH channel (``ssh_nt``) the two are not complements of one
  velocity (the stored uag was derived from the full SSH).

New-layer rule: this file imports ``eval.kernels`` and ``eval.kernels_video``
from ``eval/`` and nothing else there.

    python -m eval.diagnostics_video --selftest
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import kernels as K
from . import kernels_video as KV

# copied from eval/diagnostics.py (that module is not imported by this layer)
UNITS = {"ssh": "m", "ssh_nt": "m", "sst": "degC", "sss": "psu", "uag": "m/s",
         "vag": "m/s", "tau_x": "N/m2", "tau_y": "N/m2"}
GRAD_ERODE_PX = 6
PATCH_BORDER_PX = 16
BANDS = [("10-40 km", 10.0, 40.0), ("40-150 km", 40.0, 150.0),
         ("150-300 km", 150.0, 300.0), ("300-450 km", 300.0, 450.0),
         ("450-900 km", 450.0, 900.0)]
SSH_NAMES = ("ssh_nt", "ssh")
# degrees per solar hour (diffusion/tides.py); K1 stands for the diurnal band:
# 36 days cannot separate it from S1 / P1
TIDE_SPEED = {"M2": 28.9841042, "K1": 15.0410686}
TIDE_EPOCH = 1483232400.0


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
class WindowSet:
    """A set of windows ``x (M, T, C, H, W)`` with what the statistics need."""

    def __init__(self, name, x, mask, lat, time_unix, lon_mean, pos, member,
                 block_days, t0):
        self.name = name
        self.x = x
        self.mask = np.asarray(mask) > 0.5
        self.lat = lat
        self.time = np.asarray(time_unix, dtype=np.float64)
        self.lon_mean = np.asarray(lon_mean, dtype=np.float64)
        self.pos = np.asarray(pos)
        self.member = np.asarray(member)
        self.m, self.t, self.c, self.h, self.w = x.shape
        self.groups = np.floor((self.time[:, 0] - t0) / (86400.0 * block_days)).astype(int)
        self.blocks = KV.block_members(self.groups)


class VideoSamples:
    def __init__(self, path: str, block_days: float = 5.0):
        if os.path.isdir(path):
            cands = sorted(f for f in os.listdir(path)
                           if f.startswith("samples_video_") and f.endswith(".npz"))
            if len(cands) != 1:
                raise SystemExit(f"{path}: expected one samples_video_*.npz, found {cands}")
            path = os.path.join(path, cands[0])
        self.path = path
        z = np.load(path)
        self.vars = json.loads(str(z["vars"]))
        self.size = str(z["size"])
        self.split = str(z["split"])
        self.meta = json.loads(str(z["meta"]))
        self.std = z["std"].astype(np.float64)
        self.dx_m = float(z["dx_m"])
        self.dx_km = self.dx_m / 1000.0
        self.truth = z["truth_norm"]
        self.gen = z["gen_norm"] if "gen_norm" in z.files else None
        self.mask, self.lat = z["mask"], z["lat"]
        self.time, self.pos = z["time_unix"], z["pos"]
        self.lon_mean = z["lon"].reshape(z["lon"].shape[0], -1).mean(axis=1)
        self.block_days = block_days
        self.n, self.t, self.c, self.h, self.w = self.truth.shape
        self.k = 0 if self.gen is None else self.gen.shape[1]
        self.full = self.size == "full"
        self.border = 0 if self.full else PATCH_BORDER_PX

    def idx(self, v):
        return self.vars.index(v) if v in self.vars else None

    def real_set(self, t0=None) -> WindowSet:
        t0 = float(self.time.min()) if t0 is None else t0
        return WindowSet(f"real ({self.split})", self.truth, self.mask, self.lat,
                         self.time, self.lon_mean, self.pos, np.zeros(self.n, int),
                         self.block_days, t0)

    def gen_set(self) -> WindowSet:
        k = self.k
        rep = lambda a: np.repeat(a, k, axis=0)
        x = self.gen.reshape(self.n * k, self.t, self.c, self.h, self.w)
        return WindowSet("generated", x, rep(self.mask), rep(self.lat), rep(self.time),
                         rep(self.lon_mean), rep(self.pos), np.tile(np.arange(k), self.n),
                         self.block_days, float(self.time.min()))

    def title(self) -> str:
        m = self.meta
        if "prior" not in m:
            return f"real windows, {self.split} split, size {self.size}"
        p, s = m["prior"], m["sampler"]
        return (f"steps small {p['step_small']} / large {p['step_large']}, switch "
                f"{p['sigma_divide']:g}, {s['sampler']} ({s['nfe']} calls), "
                f"{self.n} windows x {self.k} members, size {self.size}, {self.split}")


# ---------------------------------------------------------------------------
# per-window statistics (the expensive pass, once per set)
# ---------------------------------------------------------------------------
def psd_tile_for(h: int, w: int) -> int:
    for t in (512, 256, 128, 64, 32):
        if t <= min(h, w):
            return t
    return min(h, w)


def window_stats(ws: WindowSet, S: VideoSamples, log=print) -> dict:
    m, t, c, h, w = ws.x.shape
    b = S.border
    tile = psd_tile_for(h, w)
    st = {"tile": tile}
    interior = np.zeros((h, w), bool)
    interior[b:h - b or None, b:w - b or None] = True
    mean = np.empty((m, c)); msq = np.empty((m, c)); incr = np.empty((m, c))
    frame_ms = np.empty((m, t, c)); second = np.empty((m, c, c))
    eke_geo = np.full(m, np.nan); eke_ageo = np.full(m, np.nan)
    rot_c = np.zeros(m, complex); rot_p = np.zeros(m)
    dsst = np.full((m, t - 1), np.nan); hour_ang = np.zeros((m, t - 1))
    i_ssh = next((S.idx(v) for v in SSH_NAMES if S.idx(v) is not None), None)
    i_u, i_v, i_sst = S.idx("uag"), S.idx("vag"), S.idx("sst")
    for i in range(m):
        sm = ws.mask[i] & interior
        xi = ws.x[i].astype(np.float64)                      # (T, C, H, W)
        v = xi[:, :, sm]                                     # (T, C, P)
        mean[i] = v.mean(axis=(0, 2))
        msq[i] = (v ** 2).mean(axis=(0, 2))
        frame_ms[i] = (v ** 2).mean(axis=2)
        incr[i] = ((v[1:] - v[:-1]) ** 2).mean(axis=(0, 2))
        flat = v.transpose(1, 0, 2).reshape(c, -1)
        second[i] = flat @ flat.T / flat.shape[1]
        gm = K.erode_mask(ws.mask[i], GRAD_ERODE_PX) & interior
        if i_ssh is not None and gm.any():
            acc = 0.0
            for f in range(t):
                ug, vg = K.geostrophic_uv(xi[f, i_ssh] * S.std[i_ssh], S.dx_m, ws.lat[i])
                acc += K.eke(ug, vg)[gm].mean()
            eke_geo[i] = acc / t
        if i_u is not None and i_v is not None:
            u, vv = xi[:, i_u] * S.std[i_u], xi[:, i_v] * S.std[i_v]
            if gm.any():
                eke_ageo[i] = K.eke(u, vv)[:, gm].mean()
            cc, pp = KV.rotary_pieces(u[None], vv[None], sm)
            rot_c[i], rot_p[i] = cc[0], pp[0]
        if i_sst is not None:
            dsst[i] = (v[1:, i_sst] - v[:-1, i_sst]).mean(axis=1) * S.std[i_sst]
            mid = 0.5 * (ws.time[i, 1:] + ws.time[i, :-1])
            hour_ang[i] = 2 * np.pi * np.mod(mid + ws.lon_mean[i] * 240.0, 86400.0) / 86400.0
    st.update(mean=mean, msq=msq, incr=incr, frame_ms=frame_ms, second=second,
              eke_geo=eke_geo, eke_ageo=eke_ageo, rot_c=rot_c, rot_p=rot_p,
              dsst=dsst, hour_ang=hour_ang)
    # spectra and decorrelation, one channel at a time (memory)
    psd, dnum, dden = [], [], []
    for ci in range(c):
        mask2d = ws.mask[0] if S.full else None
        d = KV.decorrelation(ws.x[:, :, ci], mask2d, S.dx_km, tile=tile)
        psd.append(d["psd"]); dnum.append(d["num"]); dden.append(d["den"])
        st["k"], st["lags"] = d["k"], d["lags"]
    st["psd"] = np.stack(psd, axis=1)                         # (M, C, nk)
    st["dnum"] = np.stack(dnum, axis=1)                       # (M, C, L, nk)
    st["dden"] = np.stack(dden, axis=1)
    log(f"[diag] {ws.name}: {m} windows, PSD tile {tile} px "
        f"({tile * S.dx_km:.0f} km), {len(ws.blocks)} bootstrap blocks")
    return st


# ---------------------------------------------------------------------------
# scalars: each is f(stats, idx) -> value; ratios are formed afterwards
# ---------------------------------------------------------------------------
def _std(st, i, c):
    return np.sqrt(max(st["msq"][i, c].mean() - st["mean"][i, c].mean() ** 2, 0.0))


def _corr(st, i):
    mu = st["mean"][i].mean(axis=0)
    cov = st["second"][i].mean(axis=0) - np.outer(mu, mu)
    d = np.sqrt(np.clip(np.diag(cov), 1e-30, None))
    return cov / np.outer(d, d)


def _band(st, spec, lo, hi):
    return KV.band_mean(st["k"], spec, lo, hi)


def _D(st, i, c, lag):
    return st["dnum"][i, c, lag].mean(axis=0) / st["dden"][i, c, lag].mean(axis=0)


def single_set_scalars(S: VideoSamples, st: dict) -> dict:
    """name -> f(idx): statistics of ONE set (their gen/real ratio comes later)."""
    out = {}
    # A tile holds no wavelength longer than itself: the first radial bin (twice
    # the tile) is window leakage, so bands stop at the tile span and a band is
    # reported only if at least one resolved bin falls inside it.
    tile_km = st["tile"] * S.dx_km * 1.001
    lam = 1.0 / st["k"]
    bands = [(n, lo, min(hi, tile_km)) for n, lo, hi in BANDS
             if np.any((lam >= lo) & (lam <= min(hi, tile_km)))]
    for c, v in enumerate(S.vars):
        out[f"std/{v}"] = lambda i, c=c: _std(st, i, c)
        out[f"mean_sd/{v}"] = lambda i, c=c: st["mean"][i, c].std()
        out[f"incr_std/{v}"] = lambda i, c=c: np.sqrt(st["incr"][i, c].mean())
        for name, lo, hi in bands:
            out[f"psd {name}/{v}"] = lambda i, c=c, lo=lo, hi=hi: float(
                _band(st, np.median(st["psd"][i, c], axis=0), lo, hi))
        for name, lo, hi in bands[:2]:
            out[f"D1 {name}/{v}"] = lambda i, c=c, lo=lo, hi=hi: float(
                _band(st, _D(st, i, c, 0), lo, hi))
        lo, hi = bands[0][1], bands[0][2]
        out[f"flicker {bands[0][0]}/{v}"] = lambda i, c=c, lo=lo, hi=hi: float(
            _band(st, _D(st, i, c, 1) / _D(st, i, c, 0), lo, hi))
        out[f"edge/{v}"] = lambda i, c=c: float(
            np.sqrt(st["frame_ms"][i][:, [0, -1], c].mean())
            / np.sqrt(st["frame_ms"][i][:, 1:-1, c].mean()))
    if np.isfinite(st["eke_geo"]).any():
        out["eke_geostrophic"] = lambda i: float(np.nanmean(st["eke_geo"][i]))
    if np.isfinite(st["eke_ageo"]).any():
        out["eke_ageostrophic"] = lambda i: float(np.nanmean(st["eke_ageo"][i]))
    return out


def rotary(st, i, dt=3600.0):
    return KV.rotary_rate(st["rot_c"][i], st["rot_p"][i], dt)


def diurnal(st, i):
    y = st["dsst"][i].ravel()
    ok = np.isfinite(y)
    f = KV.harmonic_fit(y[ok], st["hour_ang"][i].ravel()[ok][:, None])
    return float(f["amp"][0]), float(f["phase"][0]), float(f["r2"])


def bootstrap_pair(fa, fb, A: WindowSet, B: WindowSet, combine, n_boot, seed, ci=0.9):
    """``(value, lo, hi)`` of ``combine(fa(idxA), fb(idxB))`` with blocks of the
    two sets resampled independently."""
    value = combine(fa(np.arange(A.m)), fb(np.arange(B.m)))
    if n_boot <= 0:
        return float(value), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        v = combine(fa(KV.resample_blocks(A.blocks, rng)), fb(KV.resample_blocks(B.blocks, rng)))
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < 10:
        return float(value), float("nan"), float("nan")
    a = 100.0 * (1.0 - ci) / 2.0
    lo, hi = np.percentile(vals, [a, 100.0 - a])
    return float(value), float(lo), float(hi)


def compare(S, A: WindowSet, sa: dict, B: WindowSet, sb: dict, n_boot: int, seed=0) -> dict:
    """Scalars of set A against reference set B: name -> {value, lo, hi}."""
    out = {}
    fa, fb = single_set_scalars(S, sa), single_set_scalars(S, sb)
    ratio = lambda x, y: x / y if y else float("nan")
    for name in fa:
        v, lo, hi = bootstrap_pair(fa[name], fb[name], A, B, ratio, n_boot, seed)
        out[f"ratio {name}"] = {"value": v, "lo": lo, "hi": hi,
                                "a": float(fa[name](np.arange(A.m))),
                                "b": float(fb[name](np.arange(B.m)))}
    frob = lambda ia, ib: float(np.linalg.norm(_corr(sa, ia) - _corr(sb, ib)))
    # No interval: a distance is non-negative, so resampling only ever inflates
    # it. Its yardstick is the same distance between two sets of real windows.
    out["corr_frobenius"] = {"value": frob(np.arange(A.m), np.arange(B.m))}
    if sa["rot_p"].sum() > 0:
        for tag, ws, st in (("a", A, sa), ("b", B, sb)):
            rate, coh = rotary(st, np.arange(ws.m))
            rng = np.random.default_rng(seed)
            rs = [rotary(st, KV.resample_blocks(ws.blocks, rng))[0] for _ in range(n_boot)]
            out[f"rotary_rate_{tag}"] = {
                "value": rate, "coherence": coh,
                "lo": float(np.percentile(rs, 5)) if rs else float("nan"),
                "hi": float(np.percentile(rs, 95)) if rs else float("nan")}
        out["minus_f"] = {"value": float(-K.coriolis(float(np.mean(B.lat))))}
    if np.isfinite(sa["dsst"]).any():
        aa, pa, ra = diurnal(sa, np.arange(A.m))
        ab, pb, rb = diurnal(sb, np.arange(B.m))
        dph = np.angle(np.exp(1j * (pa - pb))) * 24.0 / (2 * np.pi)
        out["sst_diurnal"] = {"amp_a": aa, "amp_b": ab, "amp_ratio": aa / max(ab, 1e-30),
                              "phase_diff_h": float(dph), "r2_a": ra, "r2_b": rb,
                              "peak_hour_b": float(np.mod(pb * 24 / (2 * np.pi), 24))}
    return out


# ---------------------------------------------------------------------------
# tidal cycles: per-pixel harmonic maps at fixed positions
# ---------------------------------------------------------------------------
def tide_maps(S: VideoSamples, ws: WindowSet, min_samples: int = 36) -> dict:
    """``{(pos, member): z (2 vars, J, h, w)}`` complex M2 / K1 amplitudes of
    uag, vag (physical units) from a per-pixel fit across windows and frames."""
    iu, iv = S.idx("uag"), S.idx("vag")
    if iu is None or iv is None:
        return {}
    out = {}
    keys = sorted({(int(p[0]), int(p[1]), int(k)) for p, k in zip(ws.pos, ws.member)})
    for y0, x0, k in keys:
        sel = np.flatnonzero((ws.pos[:, 0] == y0) & (ws.pos[:, 1] == x0) & (ws.member == k))
        if sel.size * ws.t < min_samples:
            continue
        hours = (ws.time[sel].ravel() - TIDE_EPOCH) / 3600.0
        ph = np.stack([np.deg2rad(np.mod(hours * s, 360.0)) for s in TIDE_SPEED.values()], 1)
        # one intercept per window: the slow field of a window is a constant
        # over its six frames and much larger than the tide
        grp = np.repeat(np.arange(sel.size), ws.t)
        z = []
        for ci in (iu, iv):
            y = ws.x[sel][:, :, ci].reshape(-1, ws.h, ws.w).astype(np.float64) * S.std[ci]
            z.append(KV.harmonic_fit(y, ph, groups=grp)["z"])
        out[(y0, x0, k)] = np.stack(z)
    return out


def tide_match(maps_a: dict, maps_b: dict, border: int) -> dict:
    """Average pattern match of A's maps against B's at the same position."""
    res = {}
    for j, name in enumerate(TIDE_SPEED):
        rows = []
        for (y0, x0, _k), za in maps_a.items():
            ref = [zb for (yy, xx, _), zb in maps_b.items() if (yy, xx) == (y0, x0)]
            if not ref:
                continue
            zb = np.mean(ref, axis=0)
            sl = (slice(border, za.shape[-2] - border or None),
                  slice(border, za.shape[-1] - border or None))
            a = np.concatenate([za[0, j][sl].ravel(), za[1, j][sl].ravel()])
            b = np.concatenate([zb[0, j][sl].ravel(), zb[1, j][sl].ravel()])
            rows.append(KV.complex_pattern_match(a, b))
        if rows:
            res[name] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            res[name]["n_maps"] = len(rows)
    return res


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def fig_window(S: VideoSamples, out: str, i: int):
    rows = 2 * S.c
    fig, axes = plt.subplots(rows, S.t, figsize=(2.1 * S.t, 1.85 * rows), squeeze=False)
    for c, v in enumerate(S.vars):
        lim = float(np.percentile(np.abs(S.truth[i, :, c]), 99.5)) or 1.0
        for r, (arr, lab) in enumerate(((S.truth[i, :, c], "real"),
                                        (S.gen[i, 0, :, c], "gen"))):
            for f in range(S.t):
                ax = axes[2 * c + r, f]
                ax.imshow(arr[f], cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower")
                ax.set_xticks([]); ax.set_yticks([])
                if f == 0:
                    ax.set_ylabel(f"{v}\n{lab}", fontsize=7)
                if c == 0 and r == 0:
                    ax.set_title(f"frame {f}", fontsize=8)
    fig.suptitle(f"window {i} (start step {S.meta.get('n') and int(np.load(S.path)['starts'][i])}), "
                 f"normalised anomaly, real colour limits\n{S.title()}", fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(out, f"fig1_window_{i}.png"), dpi=110)
    plt.close(fig)


def _grid(n, ncol=4, size=(3.6, 3.0)):
    nrow = -(-n // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(size[0] * ncol, size[1] * nrow),
                             squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    return fig, axes.ravel()


def fig_spectra(S, sg, sr, sf, out):
    fig, axes = _grid(S.c + 1)
    lam = 1.0 / sr["k"]
    rax = axes[S.c]
    rax.axis("on")
    for c, v in enumerate(S.vars):
        ax = axes[c]
        for st, col, lab in ((sr, "k", "real"), (sg, "crimson", "generated"),
                             (sf, "tab:blue", "real, other split")):
            if st is None:
                continue
            p = st["psd"][:, c]
            ax.fill_between(lam, np.percentile(p, 25, 0), np.percentile(p, 75, 0),
                            color=col, alpha=0.15, lw=0)
            ax.plot(lam, np.median(p, 0), color=col, lw=1.4, label=lab)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
        ax.axvline(2 * S.dx_km, color="0.5", ls=":", lw=1)
        ax.set_title(v, fontsize=9); ax.set_xlabel("wavelength [km]", fontsize=7)
        ax.tick_params(labelsize=6); ax.grid(alpha=0.25, which="both", lw=0.4)
        if c == 0:
            ax.legend(fontsize=6, frameon=False)
        rax.plot(lam, np.median(sg["psd"][:, c], 0) / np.median(sr["psd"][:, c], 0),
                 lw=1.2, label=v)
    rax.axhline(1, color="k", lw=1); rax.set_xscale("log"); rax.set_yscale("log")
    rax.invert_xaxis(); rax.set_ylim(0.1, 10); rax.legend(fontsize=6, ncol=2, frameon=False)
    rax.set_title("generated / real", fontsize=9); rax.set_xlabel("wavelength [km]", fontsize=7)
    rax.grid(alpha=0.25, which="both", lw=0.4); rax.tick_params(labelsize=6)
    fig.suptitle("Spatial spectra of the frames  --  " + S.title(), fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(out, "fig2_spectra.png"), dpi=120)
    plt.close(fig)


def fig_decorrelation(S, sg, sr, sf, out):
    fig, axes = _grid(S.c + 1)
    lam = 1.0 / sr["k"]
    allw = lambda st: np.arange(st["dnum"].shape[0])
    last = len(sr["lags"]) - 1
    fax = axes[S.c]
    fax.axis("on")
    for c, v in enumerate(S.vars):
        ax = axes[c]
        for st, col, lab in ((sr, "k", "real"), (sg, "crimson", "generated"),
                             (sf, "tab:blue", "real, other split")):
            if st is None:
                continue
            ax.plot(lam, _D(st, allw(st), c, 0), color=col, lw=1.4, label=f"{lab}, 1 h")
            ax.plot(lam, _D(st, allw(st), c, last), color=col, lw=1.0, ls="--",
                    label=f"{lab}, {int(sr['lags'][last])} h")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
        ax.set_title(v, fontsize=9); ax.set_xlabel("wavelength [km]", fontsize=7)
        ax.set_ylabel("D = 1 - lag correlation", fontsize=7)
        ax.tick_params(labelsize=6); ax.grid(alpha=0.25, which="both", lw=0.4)
        if c == 0:
            ax.legend(fontsize=5.5, frameon=False)
        fax.plot(lam, _D(sg, allw(sg), c, 1) / _D(sg, allw(sg), c, 0), lw=1.2, label=v)
        fax.plot(lam, _D(sr, allw(sr), c, 1) / _D(sr, allw(sr), c, 0), lw=0.8, ls=":",
                 color=fax.lines[-1].get_color())
    fax.axhline(4, color="k", lw=0.8); fax.axhline(1, color="k", lw=0.8, ls="--")
    fax.set_xscale("log"); fax.invert_xaxis(); fax.set_ylim(0.5, 4.5)
    fax.set_title("D(2 h) / D(1 h): 4 smooth, 1 flicker\n(solid generated, dotted real)",
                  fontsize=8)
    fax.legend(fontsize=6, ncol=2, frameon=False); fax.tick_params(labelsize=6)
    fax.set_xlabel("wavelength [km]", fontsize=7); fax.grid(alpha=0.25, which="both", lw=0.4)
    fig.suptitle("How fast each scale changes between frames  --  " + S.title(), fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(out, "fig3_decorrelation.png"), dpi=120)
    plt.close(fig)


def fig_temporal(S, res, sg, sr, out):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    x = np.arange(S.c)
    for ax, key, ttl in ((axes[0], "ratio incr_std/", "hourly increment std, gen / real"),
                         (axes[1], "ratio std/", "std, gen / real")):
        vals = [res["gen"][key + v] for v in S.vars]
        val = np.array([d["value"] for d in vals])
        err = np.array([[d["value"] - d["lo"], d["hi"] - d["value"]] for d in vals]).T
        ax.bar(x, val, color="crimson", alpha=0.75, yerr=np.nan_to_num(err), capsize=3)
        if "floor" in res:
            fl = [res["floor"][key + v]["value"] for v in S.vars]
            ax.plot(x, fl, "s", color="tab:blue", ms=5, label="real other split / real")
            ax.legend(fontsize=7, frameon=False)
        ax.axhline(1, color="k", lw=1); ax.set_xticks(x)
        ax.set_xticklabels(S.vars, rotation=45, fontsize=8); ax.set_title(ttl, fontsize=9)
    ax = axes[2]
    for st, ls, lab in ((sr, "-", "real"), (sg, "--", "generated")):
        prof = np.sqrt(st["frame_ms"].mean(axis=0))            # (T, C)
        for c, v in enumerate(S.vars):
            ax.plot(prof[:, c] / prof[:, c].mean(), ls=ls, color=f"C{c}", lw=1.2,
                    label=v if ls == "-" else None)
    ax.set_title("RMS per frame index / window mean\n(solid real, dashed generated)", fontsize=9)
    ax.set_xlabel("frame"); ax.legend(fontsize=6, ncol=2, frameon=False)
    ax = axes[3]
    lags = sr["lags"]
    for c, v in enumerate(S.vars):
        for st, ls in ((sr, "-"), (sg, "--")):
            i = np.arange(st["dnum"].shape[0])
            rho = [1.0 - float(_band(st, _D(st, i, c, li), 40.0, 150.0))
                   for li in range(len(lags))]
            ax.plot(lags, rho, ls=ls, color=f"C{c}", lw=1.2, label=v if ls == "-" else None)
    ax.set_title("lag correlation, 40-150 km\n(solid real, dashed generated)", fontsize=9)
    ax.set_xlabel("lag [h]"); ax.legend(fontsize=6, ncol=2, frameon=False)
    fig.suptitle("Temporal statistics  --  " + S.title(), fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(out, "fig4_temporal.png"), dpi=120)
    plt.close(fig)


def fig_cross(S, sg, sr, out):
    cg, cr = _corr(sg, np.arange(sg["mean"].shape[0])), _corr(sr, np.arange(sr["mean"].shape[0]))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (mat, ttl, lim) in zip(axes, ((cr, "real", 1.0), (cg, "generated", 1.0),
                                          (cg - cr, "generated - real", 0.5))):
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_xticks(range(S.c)); ax.set_xticklabels(S.vars, rotation=45, fontsize=8)
        ax.set_yticks(range(S.c)); ax.set_yticklabels(S.vars, fontsize=8)
        ax.set_title(f"channel correlation, {ttl}", fontsize=10)
        for a in range(S.c):
            for b in range(S.c):
                ax.text(b, a, f"{mat[a, b]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(mat[a, b]) > 0.55 * lim else "black")
        fig.colorbar(im, ax=ax, fraction=0.045)
    fig.suptitle("Cross-channel structure (all frames pooled)  --  " + S.title(), fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(out, "fig5_crosschannel.png"), dpi=120)
    plt.close(fig)


def fig_cycles(S, sg, sr, maps_g, maps_r, out):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.3))
    ax = axes[0]
    for st, col, lab in ((sr, "k", "real"), (sg, "crimson", "generated")):
        hr = (st["hour_ang"].ravel() * 24 / (2 * np.pi))
        y = st["dsst"].ravel()
        ok = np.isfinite(y)
        if not ok.any():
            continue
        bins = np.arange(0, 25, 2)
        which = np.digitize(hr[ok], bins) - 1
        med = [np.mean(y[ok][which == b]) if np.any(which == b) else np.nan
               for b in range(len(bins) - 1)]
        ax.plot(bins[:-1] + 1, med, "o-", color=col, label=lab)
    ax.axhline(0, color="0.5", lw=0.8); ax.set_xlabel("local solar hour")
    ax.set_ylabel("mean SST increment [degC/h]"); ax.legend(fontsize=7, frameon=False)
    ax.set_title("diurnal cycle of the SST tendency", fontsize=9)
    key_r = next(iter(maps_r), None)
    key_g = next((kk for kk in maps_g if key_r and kk[:2] == key_r[:2]), None)
    if key_r is not None and key_g is not None:
        ar, ag = np.abs(maps_r[key_r][0, 0]), np.abs(maps_g[key_g][0, 0])
        lim = float(np.percentile(ar, 99))
        for ax, a, ttl in ((axes[1], ar, "real"), (axes[2], ag, "generated")):
            im = ax.imshow(a, origin="lower", vmin=0, vmax=lim, cmap="viridis")
            ax.set_title(f"M2 amplitude of uag [m/s], {ttl}\nposition {key_r[:2]}", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([]); fig.colorbar(im, ax=ax, fraction=0.045)
        dphi = np.degrees(np.angle(maps_g[key_g][0, 0] * np.conj(maps_r[key_r][0, 0])))
        im = axes[3].imshow(dphi, origin="lower", vmin=-180, vmax=180, cmap="twilight")
        axes[3].set_title("M2 phase of uag, generated - real [deg]", fontsize=9)
        axes[3].set_xticks([]); axes[3].set_yticks([])
        fig.colorbar(im, ax=axes[3], fraction=0.045)
    else:
        for ax in axes[1:]:
            ax.axis("off")
        axes[1].text(0, 0.5, "no tidal maps: too few windows per position\n"
                             "(needs fixed positions, e.g. --positions lattice)", fontsize=9)
    fig.suptitle("Cycles the model is told about  --  " + S.title(), fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(out, "fig6_cycles.png"), dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def _cell(d, floor=None):
    if d is None or not np.isfinite(d.get("value", np.nan)):
        return "-"
    s = f"{d['value']:.2f}"
    if np.isfinite(d.get("lo", np.nan)):
        s += f" [{d['lo']:.2f}, {d['hi']:.2f}]"
    if floor is not None and np.isfinite(floor.get("value", np.nan)):
        s += f" (floor {floor['value']:.2f})"
    return s


def write_report(S, res, sg, out):
    g, fl = res["gen"], res.get("floor")
    f_ = lambda key: fl.get(key) if fl else None
    L = [f"# Video prior evaluation\n", f"{S.title()}\n", f"File: `{S.path}`\n",
         "Ratios are generated / real, 1 = right; brackets are a 90 % block-bootstrap "
         f"interval ({S.block_days:g}-day blocks); `floor` is the same ratio for real "
         "windows of another split against these real windows. The other split is "
         "another period: it holds the seasonal contrast between the two periods as "
         "well as sampling noise.\n"]
    groups = [("Variance and large-scale spread",
               [("std", "ratio std/"), ("spread of the window mean", "ratio mean_sd/")]),
              ("Spatial spectra (frame-mean PSD)",
               [(n, f"ratio psd {n}/") for n, _, _ in BANDS]),
              ("Temporal",
               [("hourly increment std", "ratio incr_std/"),
                ("D(1 h), 10-40 km", "ratio D1 10-40 km/"),
                ("D(1 h), 40-150 km", "ratio D1 40-150 km/"),
                ("edge / middle frames", "ratio edge/")])]
    for title, cols in groups:
        cols = [(n, k) for n, k in cols if any((k + v) in g for v in S.vars)]
        if not cols:
            continue
        L.append(f"\n## {title}\n")
        L.append("| variable | " + " | ".join(n for n, _ in cols) + " |")
        L.append("|---|" + "---|" * len(cols))
        for v in S.vars:
            L.append(f"| {v} | " + " | ".join(_cell(g.get(k + v), f_(k + v))
                                               for _, k in cols) + " |")
    fk = f"ratio flicker {BANDS[0][0]}/"
    L.append("\n## Flicker: D(2 h) / D(1 h) at 10-40 km (4 = smooth evolution, 1 = frame noise)\n")
    L.append("| variable | generated | real |")
    L.append("|---|---|---|")
    for v in S.vars:
        d = g.get(fk + v)
        if d:
            L.append(f"| {v} | {d['a']:.2f} | {d['b']:.2f} |")
    L.append("\n## Energetics, coupling, cycles\n")
    for key, lab in (("ratio eke_geostrophic", "geostrophic EKE (from the SSH channel)"),
                     ("ratio eke_ageostrophic", "ageostrophic EKE (uag, vag)")):
        if key in g:
            L.append(f"- {lab}: {_cell(g[key], f_(key))}")
    L.append(f"- channel-correlation error (Frobenius, 0 = right): "
             f"{_cell(g['corr_frobenius'], f_('corr_frobenius'))}")
    if "rotary_rate_a" in g:
        ra, rb = g["rotary_rate_a"], g["rotary_rate_b"]
        L.append(f"- rotation of the velocity increments: generated {ra['value']:.2e} rad/s "
                 f"[{ra['lo']:.2e}, {ra['hi']:.2e}] (coherence {ra['coherence']:.2f}), real "
                 f"{rb['value']:.2e} [{rb['lo']:.2e}, {rb['hi']:.2e}] (coherence "
                 f"{rb['coherence']:.2f}); -f = {g['minus_f']['value']:.2e}")
    if "sst_diurnal" in g:
        d = g["sst_diurnal"]
        L.append(f"- diurnal SST tendency: amplitude ratio {d['amp_ratio']:.2f}, phase "
                 f"difference {d['phase_diff_h']:+.1f} h (real peak warming at "
                 f"{d['peak_hour_b']:.1f} h local, r2 real {d['r2_b']:.2f}, generated "
                 f"{d['r2_a']:.2f})")
    for name, d in (res.get("tides") or {}).items():
        fd = (res.get("tides_floor") or {}).get(name)
        s = (f"- {name} in uag/vag (per-pixel fit, {d['n_maps']} maps): amplitude ratio "
             f"{d['amp_ratio']:.2f}, pattern coherence {d['coh']:.2f}, phase "
             f"{d['phase_deg']:+.0f} deg")
        if fd:
            s += (f"; real-vs-real ceiling: amplitude {fd['amp_ratio']:.2f}, coherence "
                  f"{fd['coh']:.2f}")
        L.append(s)
    L.append("\n## How to read this\n")
    L.append("- A ratio whose interval contains 1 is not a detectable defect with this "
             "many windows. The floor shows how far two real periods differ from each "
             "other in the same statistic; a generated ratio on the floor's side of 1 "
             "may be the model following its training period.\n"
             "- `spread of the window mean` is the std across windows of the "
             "window-and-frame mean: the largest scale a window holds. It was the "
             "main defect of the single-frame priors.\n"
             "- `D(1 h)` above 1 means that scale changes too fast from frame to "
             "frame; with a flicker value near 1 it is frame noise, near 4 it is "
             "evolution that is merely too quick.\n"
             "- The tidal and diurnal lines test whether the calendar and tidal-phase "
             "inputs are used. Coherence is bounded by the real-vs-real ceiling, "
             "which is set by how many windows each position has.\n")
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def run(samples: str, out: str, floor_from: str | None = None, n_boot: int = 200,
        block_days: float = 5.0, figs: bool = True, log=print) -> dict:
    os.makedirs(out, exist_ok=True)
    S = VideoSamples(samples, block_days)
    if S.gen is None:
        raise SystemExit(f"{S.path} holds real windows only; nothing to evaluate")
    G, R = S.gen_set(), S.real_set()
    sg, sr = window_stats(G, S, log), window_stats(R, S, log)
    res = {"gen": compare(S, G, sg, R, sr, n_boot)}
    maps_g, maps_r = tide_maps(S, G), tide_maps(S, R)
    res["tides"] = tide_match(maps_g, maps_r, S.border)
    sf = None
    if floor_from:
        F_ = VideoSamples(floor_from, block_days)
        if F_.vars != S.vars or (F_.h, F_.w) != (S.h, S.w):
            raise SystemExit(f"{F_.path} does not match {S.path} (variables or size)")
        if not np.allclose(F_.std, S.std, rtol=1e-6):
            raise SystemExit(f"{F_.path} was normalised with other statistics than {S.path}")
        Fs = F_.real_set()
        sf = window_stats(Fs, S, log)
        res["floor"] = compare(S, Fs, sf, R, sr, n_boot)
        res["tides_floor"] = tide_match(tide_maps(S, Fs), maps_r, S.border)
        res["floor_file"] = F_.path
    res["meta"] = {"samples": S.path, "title": S.title(), "vars": S.vars, "size": S.size,
                   "n": S.n, "k": S.k, "t": S.t, "block_days": block_days, "n_boot": n_boot,
                   "blocks_gen": len(G.blocks), "blocks_real": len(R.blocks),
                   "psd_tile_px": sr["tile"], "gen_meta": S.meta}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    write_report(S, res, sg, out)
    if figs:
        for i in range(min(2, S.n)):
            fig_window(S, out, i)
        fig_spectra(S, sg, sr, sf, out)
        fig_decorrelation(S, sg, sr, sf, out)
        fig_temporal(S, res, sg, sr, out)
        fig_cross(S, sg, sr, out)
        fig_cycles(S, sg, sr, maps_g, maps_r, out)
    log(f"[diag] wrote {out}/summary.json, report.md" + (", figures" if figs else ""))
    return res


# ---------------------------------------------------------------------------
# selftest: a synthetic file whose generated side is, or is not, like the real one
# ---------------------------------------------------------------------------
def _synthetic(path, n=30, k=2, t=6, s=64, defect=False, seed=0, real_only=False,
               t_start=1.4962e9):
    rng = np.random.default_rng(seed)
    names = ["ssh_nt", "sst", "sss", "uag", "vag", "tau_x", "tau_y"]
    c = len(names)
    dx_m, lat0 = 1800.0, 35.0
    f = float(K.coriolis(lat0))
    time = t_start + 3600.0 * (25.0 * np.arange(n)[:, None] + np.arange(t)[None, :])
    hours = (time - TIDE_EPOCH) / 3600.0
    p_m2 = np.deg2rad(np.mod(hours * TIDE_SPEED["M2"], 360.0))
    yy, xx = np.mgrid[0:s, 0:s] / s
    tide_amp = 0.6 * (1.0 + 0.5 * np.sin(2 * np.pi * xx))
    tide_pha = 2 * np.pi * yy
    lon0 = -60.0
    sol = 2 * np.pi * np.mod(time + lon0 * 240.0, 86400.0) / 86400.0

    def draw(rng, m_time, m_m2, m_sol, scale=1.0, flick=0.0):
        m = m_time.shape[0]
        x = np.empty((m, t, c, s, s), np.float32)
        tt = np.arange(t)[None, :, None, None]
        for ci in range(c):
            base = np.stack([KV._smooth_field(s, 3.0, rng) for _ in range(m)])
            drift = np.stack([KV._smooth_field(s, 3.0, rng) for _ in range(m)])
            x[:, :, ci] = scale * (base[:, None] + 0.04 * tt * drift[:, None])
        # sst: a diurnal tendency on top (integrated: a cos in solar time)
        x[:, :, 1] += (0.15 * np.sin(m_sol))[:, :, None, None]
        # uag, vag: inertial rotation + a clockwise M2 circle with a spatial
        # pattern. The inertial part is kept small: with 30 windows it is the
        # noise of the tidal fit (as it will be in the ocean -- see the
        # real-vs-real ceiling in the report).
        a = 0.2 * np.stack([KV._smooth_field(s, 2.0, rng) for _ in range(m)])
        ph = rng.uniform(0, 2 * np.pi, (m, 1, 1, 1))
        ang = -f * 3600.0 * tt + ph
        tide = m_m2[:, :, None, None] - tide_pha
        x[:, :, 3] += scale * a[:, None] * np.cos(ang) + tide_amp * np.cos(tide)
        x[:, :, 4] += scale * a[:, None] * np.sin(ang) - tide_amp * np.sin(tide)
        if flick:
            x += flick * rng.standard_normal(x.shape).astype(np.float32)
        return x

    truth = draw(rng, time, p_m2, sol)
    rep = lambda a: np.repeat(a, k, axis=0)
    payload = dict(
        vars=json.dumps(names), size=str(s), split="val", truth_norm=truth,
        labels=np.zeros((n, t, 0), np.float32), sod=np.mod(time, 86400.0).astype(np.float32),
        doy=np.zeros((n, t), np.float32), lon=np.full((n, s, s), lon0, np.float32),
        starts=np.arange(n) * 25, time_unix=time, pos=np.zeros((n, 2), np.int64),
        mask=np.ones((n, s, s), np.float32), lat=np.full((n, s, s), lat0, np.float32),
        std=np.array([0.26, 0.73, 0.063, 0.175, 0.159, 0.22, 0.2]),
        is_log=np.zeros(c, bool), clim_ref=np.zeros((c, s, s), np.float32),
        mask_full=np.ones((s, s), np.float32), lat_full=np.full((s, s), lat0, np.float32),
        dx_m=np.float64(dx_m), config_small=json.dumps({}), config_large=json.dumps(None))
    meta = {"n": n, "split": "val", "real_only": real_only}
    if not real_only:
        gen = draw(rng, rep(time), rep(p_m2), rep(sol), scale=0.7 if defect else 1.0,
                   flick=0.05 if defect else 0.0)
        payload["gen_norm"] = gen.reshape(n, k, t, c, s, s)
        meta.update({"k": k, "prior": {"step_small": 1, "step_large": 1, "sigma_divide": 0.5},
                     "sampler": {"sampler": "synthetic", "nfe": 0}})
    np.savez(path, meta=json.dumps(meta), **payload)


def _selftest() -> None:
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        good = os.path.join(tmp, "good", "samples_video_64.npz")
        bad = os.path.join(tmp, "bad", "samples_video_64.npz")
        floor = os.path.join(tmp, "floor", "samples_video_64.npz")
        for p in (good, bad, floor):
            os.makedirs(os.path.dirname(p))
        _synthetic(good, defect=False, seed=0)
        _synthetic(bad, defect=True, seed=0)
        _synthetic(floor, seed=5, real_only=True, t_start=1.4962e9 - 40 * 86400.0)
        quiet = lambda *a, **k: None

        r = run(os.path.dirname(good), os.path.join(tmp, "og"),
                floor_from=os.path.dirname(floor), n_boot=100, log=quiet)
        g = r["gen"]
        names = ["ssh_nt", "sst", "sss", "uag", "vag", "tau_x", "tau_y"]
        # 42 ratios of one process against itself: all near 1, and most of the
        # 90 % intervals contain 1. Not all: the largest-scale band of a 64 px
        # tile is two wavenumber bins, and 42 intervals miss a few by design.
        dev, covered = [], 0
        for v in names:
            for key in ("ratio std/", "ratio incr_std/", "ratio psd 10-40 km/",
                        "ratio psd 40-150 km/", "ratio D1 10-40 km/", "ratio edge/"):
                d = g[key + v]
                assert 0.6 < d["value"] < 1.6, (key + v, d)
                dev.append(abs(d["value"] - 1))
                covered += d["lo"] <= 1.0 <= d["hi"]
        worst = max(dev)
        assert np.median(dev) < 0.05 and covered >= 0.7 * len(dev), (np.median(dev), covered)
        assert abs(g["ratio eke_ageostrophic"]["value"] - 1) < 0.2
        assert abs(g["ratio eke_geostrophic"]["value"] - 1) < 0.25
        # independent channels: the distance is sampling noise, as for real-vs-real
        assert g["corr_frobenius"]["value"] < 1.5 * r["floor"]["corr_frobenius"]["value"] + 0.1
        assert "floor" in r and abs(r["floor"]["ratio std/sst"]["value"] - 1) < 0.2
        d = g["sst_diurnal"]
        assert abs(d["amp_ratio"] - 1) < 0.1 and abs(d["phase_diff_h"]) < 0.5, d
        # the synthetic SST carries 0.15 sin(solar angle) (normalised): its
        # tendency peaks at solar hour 0
        assert min(d["peak_hour_b"], 24 - d["peak_hour_b"]) < 1.0, d
        m2 = r["tides"]["M2"]
        assert abs(m2["amp_ratio"] - 1) < 0.1 and m2["coh"] > 0.95 and abs(m2["phase_deg"]) < 5, m2
        assert r["tides_floor"]["M2"]["coh"] > 0.95
        ra, rb = g["rotary_rate_a"]["value"], g["rotary_rate_b"]["value"]
        assert ra < 0 and rb < 0 and abs(ra / rb - 1) < 0.1, (ra, rb)
        for f in ("summary.json", "report.md", "fig1_window_0.png", "fig2_spectra.png",
                  "fig3_decorrelation.png", "fig4_temporal.png", "fig5_crosschannel.png",
                  "fig6_cycles.png"):
            assert os.path.getsize(os.path.join(tmp, "og", f)) > 0, f
        print(f"[ok] generated = real process: 42 ratios, median |r - 1| "
              f"{np.median(dev):.3f}, worst {worst:.2f}, {covered} intervals contain 1; "
              f"M2 coherence {m2['coh']:.2f}, diurnal amplitude ratio "
              f"{d['amp_ratio']:.2f}, rotation {ra:.2e} vs {rb:.2e} rad/s; "
              "summary, report and 7 figures written")

        r2 = run(os.path.dirname(bad), os.path.join(tmp, "ob"), n_boot=50, figs=False,
                 log=quiet)
        g2 = r2["gen"]
        sd = g2["ratio std/ssh_nt"]
        assert sd["value"] < 0.8 and sd["hi"] < 1.0, sd
        fl = g2["ratio flicker 10-40 km/ssh_nt"]
        assert fl["a"] < 2.0 and fl["b"] > 3.5, fl
        assert g2["ratio incr_std/sss"]["value"] > 1.2
        print(f"[ok] a defective generated side is caught: std ratio {sd['value']:.2f} "
              f"[{sd['lo']:.2f}, {sd['hi']:.2f}], flicker {fl['a']:.2f} against "
              f"{fl['b']:.2f} real, increment std x{g2['ratio incr_std/sss']['value']:.1f}")
    print("diagnostics_video selftest passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples")
    ap.add_argument("--out")
    ap.add_argument("--floor-from", default=None)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--block-days", type=float, default=5.0)
    ap.add_argument("--no-figs", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    else:
        if not a.samples or not a.out:
            ap.error("--samples and --out are required")
        run(a.samples, a.out, a.floor_from, a.n_boot, a.block_days, not a.no_figs)
