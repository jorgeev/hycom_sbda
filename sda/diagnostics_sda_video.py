"""Score an assimilated sequence ensemble: skill, time from the pass, persistence.

    python -m sda.diagnostics_sda_video --samples <arm>/samples_sda_video_256.npz \
        --control <arm>/samples_sda_video_256_free.npz --out <arm>/figs_sda_video_256
    python -m sda.diagnostics_sda_video --samples <..._free.npz> --out <dir>    # prior only

Reads the files of ``sda.assimilate_video``. Everything is in units of each
channel's prior std (normalised anomalies), on ocean pixels at least 16 px
from the patch edge.

With a control (same sampler and seeds, guidance off):

* **skill** per channel: RMSE of the ensemble mean, the same after removing the
  mean over the scored pixels, spread, spread-skill ratio (1 = calibrated,
  with the (K+1)/K factor), fair CRPS; ``skill = 1 - RMSE / RMSE_control``.
  Sequences are few, so every skill comes with its range over sequences and
  the number of sequences where it is positive, not a p-value.
* **by hour** of the sequence.
* **by time from a pass**: for each pass of the ``--pass-term`` (SWOT) and each
  frame, the error on that pass's pixels. How far in time a pass helps is what
  the prior's temporal structure has to deliver; blended 6-hour windows are
  expected to carry it about one window length (``diffusion/video_sequence.py``).
* **observation misfit** per term, in units of its error std: members,
  ensemble mean, control members, and the truth itself (near 1 = the assumed
  std matches the truth's own misfit; members far below 1 = over-fitting).

Always (control or not):

* **persistence**: correlation over the scored pixels between frames ``d`` hours
  apart, for members and for the truth, on the full field and on the parts
  above and below a wavelength of about 75 km.
* **hourly increments**: their std relative to the truth's, by frame, and by
  position relative to the window starts (the seams of the blended prior).

Writes ``summary_sda_video.json``, ``report_sda_video.md`` and figures.

    python -m sda.diagnostics_sda_video --selftest
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage

from eval.kernels_cond import crps_ensemble, spread_skill_ratio
from sda import obs_video as OV
from sda.case_video import case_terms

BORDER_PX = 16
SPLIT_SIGMA_PX = 5.5            # Gaussian low-pass; half power at a wavelength of ~75 km
LAGS = (1, 2, 3, 6, 9, 12, 18, 23)
COL = {"truth": "#222222", "guided": "#1f6fd0", "control": "#d9730d"}
_JSON = ("vars", "terms", "term_label", "obs_spec", "meta", "config_small", "config_large")


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_samples(path: str) -> dict:
    if os.path.isdir(path):
        raise SystemExit(f"{path} is a folder; give the samples_sda_video_*.npz file")
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    for k in _JSON:
        if k in out:
            out[k] = json.loads(str(d[k]))
    out["size"], out["split"] = str(d["size"]), str(d["split"])
    out["path"] = path
    return out


def score_mask(z: dict, i: int, border: int = BORDER_PX) -> np.ndarray:
    m = z["mask"][i] > 0.5
    h, w = m.shape
    if border > 0 and 2 * border < min(h, w):
        inner = np.zeros_like(m)
        inner[border:h - border, border:w - border] = True
        m = m & inner
    return m


def lowpass(x: np.ndarray, mask: np.ndarray, sigma_px: float = SPLIT_SIGMA_PX) -> np.ndarray:
    """Normalised Gaussian low-pass over the last two axes (land gets no weight)."""
    m = mask.astype(np.float64)
    sig = (0,) * (x.ndim - 2) + (sigma_px, sigma_px)
    num = ndimage.gaussian_filter(x * m, sig, mode="constant")
    den = ndimage.gaussian_filter(m, (sigma_px, sigma_px), mode="constant")
    return num / np.maximum(den, 1e-6)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def skill_arrays(gen: np.ndarray, truth: np.ndarray, m: np.ndarray) -> dict:
    """Per frame and channel for one sequence: ``gen (K, L, C, H, W)``."""
    g = gen[..., m].astype(np.float64)                    # (K, L, C, P)
    t = truth[..., m].astype(np.float64)                  # (L, C, P)
    k = g.shape[0]
    mean = g.mean(0)
    err = mean - t
    out = {"mse": (err ** 2).mean(-1),
           "mse_dm": ((err - err.mean(-1, keepdims=True)) ** 2).mean(-1),
           "var": (g.var(0, ddof=1) if k > 1 else np.zeros_like(mean)).mean(-1),
           "mse_member": ((g - t[None]) ** 2).mean((0, -1))}
    out["crps"] = (crps_ensemble(g, t).mean(-1) if k > 1 else np.abs(err).mean(-1))
    return out


def lag_correlation(x: np.ndarray, m: np.ndarray, lags=LAGS) -> np.ndarray:
    """``(len(lags), C)``: correlation over pixels between frames ``d`` apart,
    averaged over frame pairs (and members). ``x (..., L, C, H, W)``."""
    v = x[..., m].astype(np.float64)                      # (..., L, C, P)
    v = v - v.mean(-1, keepdims=True)
    n = np.sqrt((v ** 2).sum(-1))
    length = v.shape[-3]
    out = np.full((len(lags), v.shape[-2]), np.nan)
    for j, d in enumerate(lags):
        if d >= length:
            continue
        num = (v[..., d:, :, :] * v[..., :-d, :, :]).sum(-1)
        den = n[..., d:, :] * n[..., :-d, :]
        r = num / np.maximum(den, 1e-30)
        out[j] = r.reshape(-1, r.shape[-1]).mean(0)
    return out


def increment_std(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    """``(L - 1, C)``: std over pixels (and members) of the hourly increment."""
    v = x[..., m].astype(np.float64)
    d = v[..., 1:, :, :] - v[..., :-1, :, :]
    d = np.moveaxis(d, (-3, -2), (0, 1))                  # (L-1, C, ..., P)
    return np.sqrt((d ** 2).reshape(d.shape[0], d.shape[1], -1).mean(-1))


def pass_curves(z: dict, i: int, gen: np.ndarray, ctrl: np.ndarray | None, term: str,
                m: np.ndarray, ch: int) -> list[dict]:
    """For each pass of ``term`` in sequence ``i``: squared error of the ensemble
    mean on the pass's pixels (and elsewhere), per frame."""
    out = []
    truth = z["truth_norm"][i][:, ch]
    for s in case_terms(z, i, "cpu", names=[term]):
        if s.frame < 0 or s.n == 0:
            continue
        on = s.term.mask.numpy() & m
        off = m & ~on
        if on.sum() < 50:
            continue
        row = {"frame": int(s.frame), "n_on": int(on.sum())}
        for name, g in (("guided", gen), ("control", ctrl)):
            if g is None:
                continue
            err = g[:, :, ch].mean(0) - truth                               # (L, H, W)
            dm = lambda e, mm: e[:, mm] - e[:, mm].mean(-1, keepdims=True)  # per-frame offset out
            row[name + "_on"] = (err[:, on] ** 2).mean(-1)
            row[name + "_off"] = (err[:, off] ** 2).mean(-1)
            row[name + "_on_dm"] = (dm(err, on) ** 2).mean(-1)
        out.append(row)
    return out


def obs_fit(z: dict, i: int, gen: np.ndarray, ctrl: np.ndarray | None) -> dict:
    """Per YAML term: sums of squared normalised misfit (members, mean, control, truth)."""
    terms = case_terms(z, i, "cpu")
    truth = torch.from_numpy(z["truth_norm"][i])[None].float()
    g = torch.from_numpy(gen).float()
    c = torch.from_numpy(ctrl).float() if ctrl is not None else None
    acc: dict = {}
    with torch.no_grad():
        for s in terms:
            a = acc.setdefault(s.name, {"n": 0, "members": 0.0, "mean": 0.0, "control": 0.0,
                                        "truth": 0.0, "std_norm": s.term.std_norm})
            y, sd = s.term.y_norm, s.term.std_norm
            a["n"] += s.n
            a["members"] += float((((s.apply(g) - y) / sd) ** 2).mean(0).sum())
            a["mean"] += float((((s.apply(g.mean(0, keepdim=True))[0] - y) / sd) ** 2).sum())
            a["truth"] += float((((s.apply(truth)[0] - y) / sd) ** 2).sum())
            if c is not None:
                a["control"] += float((((s.apply(c) - y) / sd) ** 2).mean(0).sum())
    return acc


# ---------------------------------------------------------------------------
# the analysis
# ---------------------------------------------------------------------------
def analyse(z: dict, zc: dict | None, pass_term: str = "ssh_swot") -> dict:
    names = z["vars"]
    n_seq, k, length, c = z["gen_norm"].shape[:4]
    sda = z["meta"].get("sda", {})
    guided = sda.get("guidance", "on") == "on" and zc is not None
    has_obs = "term_of" in z and bool((z["term_of"] >= 0).any())
    stride = int(sda.get("stride", 3))
    sk = {a: [] for a in ("guided", "control")}
    lagc = {a: [] for a in ("truth", "guided", "control")}
    lagc_lo = {a: [] for a in lagc}
    lagc_hi = {a: [] for a in lagc}
    inc = {a: [] for a in lagc}
    passes, fits = [], []
    for i in range(n_seq):
        m = score_mask(z, i)
        truth = z["truth_norm"][i]
        sets = {"truth": truth, ("guided" if guided else "control"): z["gen_norm"][i]}
        if guided:
            sets["control"] = zc["gen_norm"][i]
        for a, x in sets.items():
            lagc[a].append(lag_correlation(x, m))
            lo = lowpass(x.astype(np.float64), z["mask"][i] > 0.5)
            lagc_lo[a].append(lag_correlation(lo, m))
            lagc_hi[a].append(lag_correlation(x - lo, m))
            inc[a].append(increment_std(x, m))
            if a != "truth":
                sk[a].append(skill_arrays(x, truth, m))
        if has_obs and pass_term in [t["name"] for t in z["terms"] if t]:
            ch = next(t["channel"] for t in z["terms"] if t and t["name"] == pass_term)
            for row in pass_curves(z, i, z["gen_norm"][i] if guided else None,
                                   (zc["gen_norm"][i] if guided else z["gen_norm"][i]),
                                   pass_term, m, ch):
                row["seq"] = i
                passes.append(row)
        if has_obs and guided:
            fits.append(obs_fit(z, i, z["gen_norm"][i], zc["gen_norm"][i]))

    res: dict = {"vars": names, "n_seq": int(n_seq), "k": int(k), "seq_len": int(length),
                 "stride": stride, "guided": bool(guided), "lags": list(LAGS),
                 "samples": z["path"], "control": zc["path"] if zc else None,
                 "sda": {kk: v for kk, v in sda.items() if kk not in ("case_meta", "trace")}}

    def stack(lst, key):
        return np.stack([d[key] for d in lst])                # (N, L, C)

    arms = [a for a in ("guided", "control") if sk[a]]
    res["skill"] = {}
    for a in arms:
        mse, var = stack(sk[a], "mse"), stack(sk[a], "var")
        res["skill"][a] = {
            "rmse": np.sqrt(mse.mean((0, 1))).tolist(),
            "rmse_dm": np.sqrt(stack(sk[a], "mse_dm").mean((0, 1))).tolist(),
            "rmse_member": np.sqrt(stack(sk[a], "mse_member").mean((0, 1))).tolist(),
            "spread": np.sqrt(var.mean((0, 1))).tolist(),
            "ssr": [spread_skill_ratio(float(var[..., ci].mean()), float(mse[..., ci].mean()), k)
                    for ci in range(c)],
            "crps": stack(sk[a], "crps").mean((0, 1)).tolist(),
            "rmse_by_frame": np.sqrt(mse.mean(0)).tolist(),
            "spread_by_frame": np.sqrt(var.mean(0)).tolist(),
            "rmse_by_seq": np.sqrt(mse.mean(1)).tolist()}
    if guided:
        g, cc = res["skill"]["guided"], res["skill"]["control"]
        per = 1.0 - np.array(g["rmse_by_seq"]) / np.array(cc["rmse_by_seq"])   # (N, C)
        res["skill"]["vs_control"] = {
            "skill": (1.0 - np.array(g["rmse"]) / np.array(cc["rmse"])).tolist(),
            "skill_dm": (1.0 - np.array(g["rmse_dm"]) / np.array(cc["rmse_dm"])).tolist(),
            "crpss": (1.0 - np.array(g["crps"]) / np.array(cc["crps"])).tolist(),
            "skill_seq_min": per.min(0).tolist(), "skill_seq_max": per.max(0).tolist(),
            "n_positive": (per > 0).sum(0).tolist()}

    for name, dct in (("persistence", lagc), ("persistence_large", lagc_lo),
                      ("persistence_small", lagc_hi)):
        res[name] = {a: np.mean(v, 0).tolist() for a, v in dct.items() if v}
    res["increments"] = {}
    t_inc = np.mean(inc["truth"], 0)                          # (L-1, C)
    for a in ("guided", "control"):
        if inc[a]:
            r = np.mean(inc[a], 0) / np.maximum(t_inc, 1e-12)
            # increment l -> l+1; "seam" = the step into a frame where a window starts
            phase = (np.arange(length - 1) + 1) % stride
            res["increments"][a] = {
                "ratio_by_frame": r.tolist(), "ratio": r.mean(0).tolist(),
                "ratio_by_phase": [r[phase == p].mean(0).tolist() for p in range(stride)]}

    if passes:
        off = np.arange(-(length - 1), length)
        acc = {key: np.zeros(off.size) for key in ("guided_on", "control_on", "guided_off",
                                                   "control_off", "guided_on_dm",
                                                   "control_on_dm")}
        cnt = np.zeros(off.size)
        for row in passes:
            for f in range(length):
                j = f - row["frame"] + length - 1
                cnt[j] += 1
                for key in acc:
                    if key in row:
                        acc[key][j] += row[key][f]
        ok = cnt > 0
        res["by_lag"] = {"hours": off[ok].tolist(), "n_passes": cnt[ok].tolist(),
                         "pass_term": pass_term, "n_pass_total": len(passes),
                         **{key: np.sqrt(v[ok] / cnt[ok]).tolist() for key, v in acc.items()
                            if any(key in row for row in passes)}}
    if fits:
        tot: dict = {}
        for f in fits:
            for nm, a in f.items():
                t = tot.setdefault(nm, {kk: 0.0 for kk in a})
                for kk, v in a.items():
                    t[kk] = v if kk == "std_norm" else t[kk] + v
        res["obs_fit"] = {nm: {"n": int(a["n"]), "std_norm": a["std_norm"],
                               **{kk: float(np.sqrt(a[kk] / max(a["n"], 1)))
                                  for kk in ("members", "mean", "control", "truth")}}
                          for nm, a in tot.items() if a["n"] > 0}
    return res


# ---------------------------------------------------------------------------
# report and figures
# ---------------------------------------------------------------------------
def _fmt(v, nd=2):
    return "n/a" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def report(res: dict) -> str:
    names, c = res["vars"], len(res["vars"])
    s = res["sda"]
    lines = ["# Assimilation of sequences with the video prior", "",
             f"{res['n_seq']} sequences x {res['k']} members, {res['seq_len']} hourly frames; "
             f"{s.get('windows', '?')} windows at stride {s.get('stride', '?')} "
             f"({s.get('blend', '?')}); gamma x{s.get('gamma_scale', '?')}; "
             f"terms {s.get('terms') or 'all'}.", "",
             "Units: each channel's prior std. Scored on ocean pixels at least "
             f"{BORDER_PX} px from the patch edge.", ""]
    if res["guided"]:
        g, cc, v = res["skill"]["guided"], res["skill"]["control"], res["skill"]["vs_control"]
        lines += ["## Skill against the truth", "",
                  "| channel | RMSE | control | skill | range over sequences | "
                  "sequences better | skill, mean removed | spread / skill | CRPS skill |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for ci, nm in enumerate(names):
            lines.append(
                f"| {nm} | {_fmt(g['rmse'][ci])} | {_fmt(cc['rmse'][ci])} | "
                f"{_fmt(v['skill'][ci])} | {_fmt(v['skill_seq_min'][ci])} to "
                f"{_fmt(v['skill_seq_max'][ci])} | {v['n_positive'][ci]} of {res['n_seq']} | "
                f"{_fmt(v['skill_dm'][ci])} | {_fmt(g['ssr'][ci])} | {_fmt(v['crpss'][ci])} |")
        lines += ["", "Skill = 1 - RMSE / RMSE of the control (same sampler and seeds, no "
                  "observations). Spread / skill: 1 is a calibrated ensemble.", ""]
    else:
        lines += ["No guided file: the sections below describe the prior alone.", ""]
    if "by_lag" in res and res["guided"]:
        b = res["by_lag"]
        hrs = np.array(b["hours"])
        lines += [f"## Error on the pixels of a {b['pass_term']} pass, by time from the pass",
                  "", f"{b['n_pass_total']} passes. RMSE of the ensemble mean, "
                  "the channel the pass observes.", "",
                  "| hours from the pass | passes | guided | control | skill | "
                  "guided, mean removed | elsewhere: guided | elsewhere: control |",
                  "|---|---|---|---|---|---|---|---|"]
        for d in (0, 1, 2, 3, 6, 9, 12):
            sel = np.abs(hrs) == d
            if not sel.any():
                continue
            w = np.array(b["n_passes"])[sel]
            av = lambda key: float(np.sqrt((np.array(b[key])[sel] ** 2 * w).sum() / w.sum()))
            lines.append(f"| {d} | {int(w.sum())} | {_fmt(av('guided_on'))} | "
                         f"{_fmt(av('control_on'))} | "
                         f"{_fmt(1 - av('guided_on') / av('control_on'))} | "
                         f"{_fmt(av('guided_on_dm'))} | {_fmt(av('guided_off'))} | "
                         f"{_fmt(av('control_off'))} |")
        lines.append("")
    if "obs_fit" in res:
        lines += ["## Observation misfit, in units of each term's error std", "",
                  "| term | observations | truth | members | ensemble mean | control |",
                  "|---|---|---|---|---|---|"]
        for nm, a in res["obs_fit"].items():
            lines.append(f"| {nm} | {a['n']} | {_fmt(a['truth'])} | {_fmt(a['members'])} | "
                         f"{_fmt(a['mean'])} | {_fmt(a['control'])} |")
        lines += ["", "Truth near 1: the assumed error std matches the truth's own misfit. "
                  "Members well below the truth's value: the ensemble fits the "
                  "observations more closely than the truth does.", ""]
    lines += ["## Persistence: correlation between frames d hours apart", ""]
    for title, key in (("Full field", "persistence"),
                       ("Wavelengths above about 75 km", "persistence_large"),
                       ("Wavelengths below about 75 km", "persistence_small")):
        p = res[key]
        arms = [a for a in ("truth", "guided", "control") if a in p]
        lines += [f"**{title}**", "", "| channel | set | " + " | ".join(f"{d} h" for d in res["lags"]) + " |",
                  "|---|---|" + "---|" * len(res["lags"])]
        for ci, nm in enumerate(names):
            for a in arms:
                row = np.array(p[a])[:, ci]
                lines.append(f"| {nm} | {a} | " + " | ".join(_fmt(x) for x in row) + " |")
        lines.append("")
    lines += ["## Hourly increments: std relative to the truth", "",
              "| channel | set | all steps | " + " | ".join(
                  ("step into a window start" if p == 0 else f"{p} h after one")
                  for p in range(res["stride"])) + " |",
              "|---|---|---|" + "---|" * res["stride"]]
    for ci, nm in enumerate(names):
        for a, d in res["increments"].items():
            lines.append(f"| {nm} | {a} | {_fmt(d['ratio'][ci])} | "
                         + " | ".join(_fmt(d["ratio_by_phase"][p][ci]) for p in range(res["stride"]))
                         + " |")
    lines += ["", "A ratio that is larger on the step into a window start than elsewhere "
              "is a seam of the blended prior.", ""]
    return "\n".join(lines)


def figures(res: dict, z: dict, zc: dict | None, out: str, n_panels: int = 2) -> None:
    names, c, length = res["vars"], len(res["vars"]), res["seq_len"]
    cols = min(c, 4)
    rows = int(np.ceil(c / cols))
    hrs = np.arange(length)
    if res["skill"]:
        fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.0 * rows), squeeze=False)
        for ci, nm in enumerate(names):
            ax = axes[ci // cols][ci % cols]
            for a in ("guided", "control"):
                if a in res["skill"]:
                    ax.plot(hrs, np.array(res["skill"][a]["rmse_by_frame"])[:, ci],
                            color=COL[a], lw=2, label=f"{a}: error")
                    ax.plot(hrs, np.array(res["skill"][a]["spread_by_frame"])[:, ci],
                            color=COL[a], lw=1, ls=":", label=f"{a}: spread")
            ax.set_title(nm, fontsize=10)
            ax.set_xlabel("hour of the sequence")
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.25, lw=0.4)
        axes[0][0].set_ylabel("RMSE of the ensemble mean (prior std)")
        axes[0][0].legend(fontsize=7, frameon=False)
        for j in range(c, rows * cols):
            axes[j // cols][j % cols].axis("off")
        fig.suptitle("Error and spread by hour", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_skill_by_hour.png"), dpi=120)
        plt.close(fig)
    if "by_lag" in res:
        b = res["by_lag"]
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for a in ("guided", "control"):
            if a + "_on" in b:
                ax.plot(b["hours"], b[a + "_on"], color=COL[a], lw=2, marker="o", ms=3,
                        label=f"{a}, on the pass's pixels")
                ax.plot(b["hours"], b[a + "_off"], color=COL[a], lw=1, ls="--",
                        label=f"{a}, elsewhere")
        ax.axvline(0, color="#888888", lw=0.8)
        ax.set_xlabel(f"hours from the {b['pass_term']} pass")
        ax.set_ylabel("RMSE of the ensemble mean (prior std)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25, lw=0.4)
        ax.legend(fontsize=8, frameon=False)
        ax.set_title(f"How far in time a pass helps ({b['n_pass_total']} passes)", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_skill_by_lag.png"), dpi=120)
        plt.close(fig)
    fig, axes = plt.subplots(2, cols, figsize=(4.2 * cols, 6.0), squeeze=False)
    for r, (key, title) in enumerate((("persistence_large", "above ~75 km"),
                                      ("persistence_small", "below ~75 km"))):
        for ci in range(cols):
            ax = axes[r][ci]
            for a in ("truth", "guided", "control"):
                if a in res[key]:
                    ax.plot(res["lags"], np.array(res[key][a])[:, ci], color=COL[a], lw=2,
                            marker="o", ms=3, label=a)
            ax.set_title(f"{names[ci]}, {title}", fontsize=10)
            ax.set_xlabel("hours apart")
            ax.set_ylim(-0.1, 1.02)
            ax.grid(alpha=0.25, lw=0.4)
        axes[r][0].set_ylabel("correlation between frames")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle("Persistence of the fields", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_persistence.png"), dpi=120)
    plt.close(fig)
    if res["increments"]:
        fig, axes = plt.subplots(1, cols, figsize=(4.2 * cols, 3.2), squeeze=False)
        for ci in range(cols):
            ax = axes[0][ci]
            for a, d in res["increments"].items():
                ax.plot(np.arange(1, length), np.array(d["ratio_by_frame"])[:, ci],
                        color=COL[a], lw=2, label=a)
            for s0 in range(res["stride"], length - 1, res["stride"]):
                ax.axvline(s0, color="#bbbbbb", lw=0.6)
            ax.axhline(1, color=COL["truth"], lw=0.8)
            ax.set_title(names[ci], fontsize=10)
            ax.set_xlabel("hour (grey: a window starts)")
            ax.grid(alpha=0.25, lw=0.4)
        axes[0][0].set_ylabel("hourly increment std / truth")
        axes[0][0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_increments.png"), dpi=120)
        plt.close(fig)
    # panels: truth, ensemble mean, one member, spread at a few hours
    gen = z["gen_norm"]
    for i in range(min(n_panels, gen.shape[0])):
        pf = sorted({int(f) for f in z["term_frame"][i] if f >= 0}
                    & {int(z["term_frame"][i][m]) for m in range(z["term_of"].shape[1])
                       if z["term_of"][i, m] >= 0
                       and z["terms"][int(z["term_of"][i, m])]["name"] == "ssh_swot"}
                    ) if "term_of" in z else []
        hours = sorted(set([0, length // 2, length - 1] + pf[:2]))
        for ci in [j for j in range(c) if names[j] in ("ssh_nt", "ssh", "sst")][:2]:
            tr = z["truth_norm"][i][:, ci]
            vmax = float(np.percentile(np.abs(tr), 99))
            sets = [("truth", tr), ("ensemble mean", gen[i][:, :, ci].mean(0)),
                    ("member 0", gen[i][0, :, ci])]
            if zc is not None:
                sets.append(("control mean", zc["gen_norm"][i][:, :, ci].mean(0)))
            fig, axes = plt.subplots(len(sets) + 1, len(hours),
                                     figsize=(2.6 * len(hours), 2.6 * (len(sets) + 1)),
                                     squeeze=False)
            for r, (lab, arr) in enumerate(sets):
                for q, hh in enumerate(hours):
                    axes[r][q].imshow(arr[hh], origin="lower", cmap="RdBu_r", vmin=-vmax,
                                      vmax=vmax)
                    axes[r][q].set_xticks([]); axes[r][q].set_yticks([])
                    if r == 0:
                        axes[r][q].set_title(f"hour {hh}" + (" (pass)" if hh in pf else ""),
                                             fontsize=9)
                axes[r][0].set_ylabel(lab, fontsize=9)
            sp = gen[i][:, :, ci].std(0)
            for q, hh in enumerate(hours):
                axes[-1][q].imshow(sp[hh], origin="lower", cmap="viridis", vmin=0,
                                   vmax=max(float(np.percentile(sp, 99)), 1e-6))
                axes[-1][q].set_xticks([]); axes[-1][q].set_yticks([])
            axes[-1][0].set_ylabel("spread", fontsize=9)
            fig.suptitle(f"{names[ci]}, sequence {i} (normalised anomaly)", fontsize=10)
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"panel_seq{i}_{names[ci]}.png"), dpi=110)
            plt.close(fig)


def run(samples: str, control: str | None, out: str, pass_term: str = "ssh_swot",
        figs: bool = True) -> dict:
    z = load_samples(samples)
    zc = load_samples(control) if control else None
    if zc is not None:
        if (zc["gen_norm"].shape[0] != z["gen_norm"].shape[0]
                or not np.array_equal(zc["starts"], z["starts"])
                or not np.array_equal(zc["pos"], z["pos"])):
            raise SystemExit("the control holds other sequences than the guided file")
    res = analyse(z, zc, pass_term)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary_sda_video.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(out, "report_sda_video.md"), "w") as f:
        f.write(report(res))
    if figs:
        figures(res, z, zc, out)
    print(f"[diag-sda-video] wrote {out}/report_sda_video.md, summary_sda_video.json"
          + (", figures" if figs else ""))
    return res


# ---------------------------------------------------------------------------
# selftest
# ---------------------------------------------------------------------------
def _selftest() -> int:
    import tempfile
    from sda import assimilate_video as AV
    from sda.case_video import _fake_case, _fake_world
    ok = True

    def check(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    print("[sda.diagnostics_sda_video] selftest")
    # kernels on exact inputs
    rng = np.random.default_rng(0)
    m = np.ones((24, 24), bool)
    fr = [rng.standard_normal((48, 48))]
    for _ in range(11):
        fr.append(0.9 * fr[-1] + np.sqrt(1 - 0.81) * rng.standard_normal((48, 48)))
    x = np.stack(fr)[:, None]                                              # (12, 1, H, W)
    m = np.ones((48, 48), bool)
    r = lag_correlation(x, m, lags=(1, 3))
    check(abs(r[0, 0] - 0.9) < 0.03 and abs(r[1, 0] - 0.729) < 0.05,
          f"lag correlation of an AR(1) sequence: {r[0, 0]:.2f} at 1 h, {r[1, 0]:.2f} at 3 h")
    m = np.ones((24, 24), bool)
    x = x[:, :, :24, :24]
    y = np.cumsum(np.ones((6, 1, 24, 24)) * 0.5 + 0 * x[:6], axis=0)
    check(np.allclose(increment_std(y, m), 0.5), "increment std of a uniform ramp")
    sm = np.zeros((2, 40, 40), bool)
    sm[:, 16:24, 16:24] = True
    check(score_mask({"mask": np.ones((1, 40, 40), np.float32)}, 0)[16:24, 16:24].all()
          and not score_mask({"mask": np.ones((1, 40, 40), np.float32)}, 0)[:16].any(),
          "scored pixels leave a 16 px rim")

    rho = 0.9
    world = _fake_world(0, rho)
    prior = AV._GaussPrior(world["cfg"], rho)
    ap = AV.build_parser()
    with tempfile.TemporaryDirectory() as tmp:
        case = _fake_case(2, 24, rho=rho, terms=["sst_sat", "ssh_swot", "sst_l4", "sss_known"])
        pc = os.path.join(tmp, "case.npz")
        np.savez(pc, **{kk: (json.dumps(v) if kk in ("vars", "config", "obs_spec", "terms",
                                                     "term_label", "meta") else v)
                        for kk, v in case.items()})
        b = ["--case", pc, "--k", "6", "--precision", "fp32", "--out-dir", tmp,
             "--max-batch", "12"]
        quiet = lambda *_: None
        g = AV.run(ap.parse_args(b), prior, case, pc, torch.device("cpu"), log=quiet)
        f = AV.run(ap.parse_args(b + ["--guidance", "off"]), prior, case, pc,
                   torch.device("cpu"), log=quiet)
        out = os.path.join(tmp, "figs")
        res = run(g, f, out)
        names = res["vars"]
        v = res["skill"]["vs_control"]
        i_sss, i_sst, i_ssh = names.index("sss"), names.index("sst"), names.index("ssh_nt")
        check(v["skill"][i_sss] > 0.95 and v["n_positive"][i_sss] == 2,
              f"a channel observed everywhere: skill {v['skill'][i_sss]:.2f}, in both sequences")
        check(0.3 < v["skill"][i_sst] < 0.95, f"partly observed sst: skill {v['skill'][i_sst]:.2f}")
        check(abs(res["skill"]["control"]["rmse"][i_ssh] - np.sqrt(1 + 1 / 6)) < 0.12,
              "control RMSE is that of an uninformed ensemble mean, sqrt(1 + 1/K)")
        check(0.7 < res["skill"]["control"]["ssr"][i_ssh] < 1.3,
              f"control spread / skill near 1 ({res['skill']['control']['ssr'][i_ssh]:.2f})")
        bl = res["by_lag"]
        hrs = np.array(bl["hours"])
        at = lambda key, d: float(np.array(bl[key])[hrs == d][0])
        check(bl["n_pass_total"] == 4 and at("guided_on_dm", 0) < 0.6 * at("control_on", 0)
              and at("guided_on", 12) > at("guided_on_dm", 0),
              f"by time from the pass: on-pass error {at('guided_on_dm', 0):.2f} at the pass "
              f"(control {at('control_on', 0):.2f}), {at('guided_on', 12):.2f} twelve hours away")
        of = res["obs_fit"]
        check(of["sst_sat"]["truth"] < 0.2 and of["sss_known"]["members"] < 3
              and of["sss_known"]["control"] > 20,
              "observation misfit: guided members within a few error stds, control far")
        pt = np.array(res["persistence"]["truth"])[0]
        pg = np.array(res["persistence"]["control"])[0]
        check(np.all(np.abs(pt - rho) < 0.05) and np.all(np.abs(pg - rho) < 0.08),
              f"persistence at 1 h: truth {pt.mean():.2f}, control {pg.mean():.2f} (process {rho})")
        check(abs(res["increments"]["control"]["ratio"][i_ssh] - 1.0) < 0.15
              and len(res["increments"]["control"]["ratio_by_phase"]) == 3,
              "hourly increments of the control match the truth's; reported by window phase")
        files = set(os.listdir(out))
        want = {"summary_sda_video.json", "report_sda_video.md", "fig_skill_by_hour.png",
                "fig_skill_by_lag.png", "fig_persistence.png", "fig_increments.png"}
        check(want <= files and any(p.startswith("panel_seq0_") for p in files),
              f"report, summary and figures written ({len(files)} files)")
        res2 = run(f, None, os.path.join(tmp, "prior"), figs=False)
        check(not res2["guided"] and "control" in res2["persistence"]
              and "vs_control" not in res2["skill"],
              "a control alone gives the prior's persistence and increments (the unguided gate)")
        rep = open(os.path.join(out, "report_sda_video.md")).read()
        check("hours from the pass" in rep and "Persistence" in rep, "report has its sections")
    print(f"[sda.diagnostics_sda_video] {'OK' if ok else 'FAILED'}")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--samples")
    ap.add_argument("--control", default=None)
    ap.add_argument("--out")
    ap.add_argument("--pass-term", default="ssh_swot")
    ap.add_argument("--no-figs", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        raise SystemExit(_selftest())
    if not (a.samples and a.out):
        ap.error("--samples and --out are required")
    run(a.samples, a.control, a.out, a.pass_term, figs=not a.no_figs)


if __name__ == "__main__":
    main()
