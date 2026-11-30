"""Build an assimilation case for the video prior: sequences of hourly frames.

    python -m sda.case_video --config diffusion/configs/video_gulfstream_tide_nt_large.yaml \
        --obs sda/configs/gs_video_obs.yaml --out-dir <dir> [--n 4] [--seq-len 24] \
        [--split val] [--size 256] [--place-on ssha_swot] [--cache-dir aws_runs/runs/cache]
    -> <dir>/case_video_256.npz

One case entry is a SEQUENCE: ``seq_len`` consecutive hourly frames at one
crop, starting at ``--start-hour`` UTC (00:00, so that a 24 h sequence holds
exactly the day a daily-mean product averages). It holds the normalised truth,
the networks' calendar inputs for every frame, two climatology fields (first
and last frame), and every observation term that carries data, each with the
weights that say which frames it sees (``sda.obs_video``).

Sequences are chosen among the UTC days of the split whose ``--place-on``
product (SWOT swaths) has at least ``--min-passes`` passes, spread evenly over
the split; the crop is placed where the passes cover most of the patch.

Truth frames come from ``LazyVideoDataset`` (frames on demand, statistics only
from the climatology cache the experts were trained with). Observation
products are read straight from the store through a second dataset descriptor
(``--obs-dataset``), because the datasets only read model channels.

The builder prints, per term, the misfit of the truth itself,
``rms(y - A(truth))`` against the assumed error std. That number is how the
stds of the YAML are set: a term whose assumed error is below the truth's own
misfit makes the ensemble fit representation error as if it were signal. For a
term with ``detide`` it prints the misfit both ways.

    python -m sda.case_video --selftest
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time

import numpy as np
import torch

from diffusion.data import evaluate_climatology, ocean_patch_positions
from sda import obs as O
from sda import obs_video as OV

CASE_VIDEO_KEYS = (
    "vars", "truth_norm", "labels", "sod", "doy", "lon", "starts", "time_unix", "pos",
    "mask", "lat", "std", "is_log", "clim_first", "clim_last", "clim_ref", "mask_full",
    "lat_full", "dx_m", "size", "split", "config", "obs_spec", "terms", "term_of",
    "term_w", "term_frame", "term_label", "y_grid", "obs_mask", "meta")
_JSON_KEYS = ("vars", "config", "obs_spec", "terms", "term_label", "meta")


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def load_video_cfg(config: str | None = None, ckpt: str | None = None,
                   cache_dir: str | None = None, dataset: str | None = None):
    """The experts' config from a YAML or from a checkpoint, caches re-rooted."""
    if config:
        from diffusion.config import load_config
        cfg = load_config(config)
    elif ckpt:
        from diffusion.sample import config_from_ckpt
        from diffusion.sample_video import resolve_ckpt
        sd = torch.load(resolve_ckpt(ckpt), map_location="cpu", weights_only=False)
        cfg = config_from_ckpt(sd["config"])
        del sd
    else:
        raise SystemExit("pass --config or --ckpt")
    if dataset:
        cfg.dataset = dataset
    if cache_dir:
        for k in ("clim_cache", "norm_cache"):
            setattr(cfg, k, os.path.join(cache_dir, os.path.basename(getattr(cfg, k))))
    return cfg


# ---------------------------------------------------------------------------
# which sequences, where
# ---------------------------------------------------------------------------
def sequence_starts(ds, seq_len: int, *, start_hour: int = 0, skip_tail: int = 24
                    ) -> np.ndarray:
    """Base steps at ``start_hour`` UTC from which ``seq_len`` frames fit the split."""
    valid = np.asarray(ds.valid_days, dtype=np.int64)        # starts of whole windows
    t = int(ds.T)
    if valid.size == 0:
        return valid
    last_ok = int(valid.max()) + t - 1 - int(skip_tail)      # last frame a sequence may use
    hour = np.mod(ds.t_unix[valid], 86400.0)
    cand = valid[np.abs(hour - 3600.0 * start_hour) < 1.0]
    vset = set(valid.tolist())
    keep = [int(s) for s in cand
            if (s + seq_len - 1) <= last_ok and (s + seq_len - t) in vset
            and abs((ds.t_unix[s + seq_len - 1] - ds.t_unix[s]) - 3600.0 * (seq_len - 1)) < 1.0]
    return np.asarray(keep, dtype=np.int64)


class StoreReader:
    """Frames of store products by TIME, with a small cache (a product frame
    serves as observation and as mask, and a daily one serves many hours)."""

    def __init__(self, spec, keep: int = 64):
        self.spec = spec
        self._cache: dict = {}
        self._keep = keep

    def times(self, var: str) -> np.ndarray:
        return np.asarray(self.spec.family.times(self.spec.cadence_of(var)), dtype=np.float64)

    def index(self, var: str, t_product: float, match: str = "exact") -> int:
        tv = self.times(var)
        if tv.size == 0:
            return -1
        k = int(np.argmin(np.abs(tv - t_product)))
        if match == "exact" and abs(tv[k] - t_product) > 1.0:
            return -1
        return k

    def frame(self, var: str, k: int) -> np.ndarray | None:
        if k < 0:
            return None
        key = (var, int(k))
        if key not in self._cache:
            if len(self._cache) >= self._keep:
                self._cache.pop(next(iter(self._cache)))
            fr = self.spec.family.take(self.spec.cadence_of(var), var, np.array([int(k)]))[0]
            self._cache[key] = np.asarray(fr, dtype=np.float32)
        return self._cache[key]

    def at(self, var: str, t_product: float, match: str = "exact") -> np.ndarray | None:
        return self.frame(var, self.index(var, t_product, match))


def pass_footprints(reader: StoreReader, var: str, t_frames: np.ndarray,
                    min_frac: float = 0.0) -> dict:
    """``{frame index: (NY, NX) bool}`` for the frames where ``var`` has data on
    more than ``min_frac`` of the domain."""
    out = {}
    for i, t in enumerate(t_frames):
        fr = reader.at(var, float(t))
        if fr is None:
            continue
        fin = np.isfinite(fr)
        if fin.mean() > min_frac:
            out[i] = fin
    return out


def place_on_passes(ocean: np.ndarray, patch: int, ocean_frac: float, passes: dict,
                    seed, min_cov: float = 0.10, stride: int | None = None):
    """A crop corner under the passes: among the ocean lattice, prefer corners
    where MORE passes cover at least ``min_cov`` of the patch, then the largest
    covered fraction; draw among the corners within 10 % of the best.
    Returns ``((y0, x0), {frame: fraction of the patch})``."""
    lat = np.asarray(ocean_patch_positions(ocean, patch, stride or max(patch // 8, 1),
                                           ocean_frac), dtype=np.int64)
    if lat.size == 0:
        raise ValueError(f"no {patch}x{patch} crop reaches ocean_frac {ocean_frac}")
    y0, x0 = lat[:, 0], lat[:, 1]
    fracs = {}
    for f, fin in passes.items():
        c = np.zeros((fin.shape[0] + 1, fin.shape[1] + 1), np.int64)
        c[1:, 1:] = fin.astype(np.int64).cumsum(0).cumsum(1)
        n = c[y0 + patch, x0 + patch] - c[y0, x0 + patch] - c[y0 + patch, x0] + c[y0, x0]
        fracs[f] = n / float(patch * patch)
    if not fracs:
        j = int(np.random.default_rng(seed).integers(len(lat)))
        return (int(y0[j]), int(x0[j])), {}
    stack = np.stack(list(fracs.values()))                       # (passes, corners)
    n_good = (stack >= min_cov).sum(axis=0)
    total = stack.sum(axis=0)
    best = n_good == n_good.max()
    pool = np.flatnonzero(best & (total >= 0.9 * total[best].max()))
    j = int(np.random.default_rng(seed).choice(pool))
    return (int(y0[j]), int(x0[j])), {int(f): float(v[j]) for f, v in fracs.items()}


# ---------------------------------------------------------------------------
# truth for a sequence
# ---------------------------------------------------------------------------
def read_sequence(ds, start: int, seq_len: int, ysl: slice, xsl: slice) -> dict:
    """Truth and network inputs for ``seq_len`` frames from ``ds.window`` (public
    API): whole windows laid end to end, the last one flush with the end."""
    t = int(ds.T)
    offs = list(range(0, seq_len - t + 1, t))
    if offs[-1] != seq_len - t:
        offs.append(seq_len - t)
    out = None
    for o in offs:
        it = ds.window(int(start) + o, ysl, xsl)
        if out is None:
            out = {"target": np.zeros((seq_len,) + tuple(it["target"].shape[1:]), np.float32),
                   "labels": np.zeros((seq_len, it["labels"].shape[1]), np.float32),
                   "sod": np.zeros(seq_len, np.float32), "doy": np.zeros(seq_len, np.float32),
                   "lon": it["lon"].numpy(), "mask": it["mask"][0].numpy()}
        for k in ("target", "labels", "sod", "doy"):
            out[k][o:o + t] = it[k].numpy()
    return out


# ---------------------------------------------------------------------------
# the build
# ---------------------------------------------------------------------------
def _term_static(t: O.ObsTerm, cfg: dict) -> dict:
    return dict(name=t.name, var=t.var, channel=t.channel, kind=t.kind, std_norm=t.std_norm,
                gamma=t.gamma, sigma_px=t.sigma_px, demean=t.demean, anomaly=t.anomaly,
                y_source=t.y_source, time=cfg.get("time", "each"),
                detide=bool(cfg.get("detide", False)), cfg=cfg)


def build_case_video(cfg, ds, spec_obs, obs_spec: dict, starts, positions, size: int, *,
                     seq_len: int = 24, seed: int = 0, term_names: list[str] | None = None,
                     include_optional: bool = False, min_day_frames: int = 12,
                     log=print) -> dict:
    """``starts (N,)`` base steps and ``positions (N, 2)`` crop corners -> the case."""
    patch = int(size)
    hw = (patch, patch)
    target = list(cfg.target)
    c = len(target)
    n_seq = len(starts)
    tcfgs = O.select_terms(obs_spec, term_names)
    if term_names is None and include_optional:
        tcfgs = tcfgs + list(obs_spec["optional_terms"])
    defaults = dict(obs_spec.get("defaults", {}))
    tide_vars = list(defaults.get("tide_vars", ["ssh", "ssh_nt"]))
    names = [t["name"] for t in tcfgs]
    reader = StoreReader(spec_obs)
    dx_km = float(spec_obs.dx_m()) / 1000.0
    lat_full = np.asarray(spec_obs.family.coord("coords/lat"), dtype=np.float32)
    if lat_full.ndim == 1:
        lat_full = np.broadcast_to(lat_full[:, None], (ds.NY, ds.NX)).copy()
    ocean_full = np.asarray(ds.ocean) > 0.5
    std = np.array([ds.stats[v][1] for v in target], np.float64)
    is_log = np.array([bool(ds.stats[v][2]) for v in target])
    std_t = torch.from_numpy(std.astype(np.float32))

    cols = {k: [] for k in ("truth_norm", "labels", "sod", "doy", "lon", "mask", "lat",
                            "time_unix", "clim_first", "clim_last")}
    live_all, static = [], {}
    clim_err, clim_drift = np.zeros(c), np.zeros(c)
    acc ={nm: {"ss": 0.0, "n": 0, "ss_alt": 0.0, "n_alt": 0} for nm in names}
    t0 = time.time()
    for i, (start, (y0, x0)) in enumerate(zip(starts, positions)):
        start = int(start)
        ysl, xsl = slice(int(y0), int(y0) + patch), slice(int(x0), int(x0) + patch)
        seq = read_sequence(ds, start, seq_len, ysl, xsl)
        frames = start + np.arange(seq_len)
        t_unix = np.asarray(ds.t_unix[frames], dtype=np.float64)
        ends = [np.stack([evaluate_climatology(ds.stats[v][0], float(ds.doy_ang[f]))[ysl, xsl]
                          for v in target]).astype(np.float32)
                for f in (frames[0], frames[-1])]
        ocean = torch.from_numpy(seq["mask"] > 0.5)
        clim_seq = OV.frame_clim(torch.from_numpy(ends[0]), torch.from_numpy(ends[1]), seq_len)
        # two fields stand for the whole sequence: how far is the middle frame off?
        mid = seq_len // 2
        exact = np.stack([evaluate_climatology(ds.stats[v][0], float(ds.doy_ang[frames[mid]]))[ysl, xsl]
                          for v in target])
        err = np.abs(clim_seq[mid].numpy() - exact).reshape(c, -1).max(axis=1) / std
        drift = np.abs(ends[1] - ends[0]).reshape(c, -1).max(axis=1) / std
        clim_err = np.maximum(clim_err, err)
        clim_drift = np.maximum(clim_drift, drift)
        truth = torch.from_numpy(seq["target"])
        plans = OV.plan_seq_terms(tcfgs, t_unix, min_day_frames=min_day_frames)

        def frames_for(p, detide=None):
            out = {}
            need = O.store_vars_needed({"terms": [p.cfg], "optional_terms": []})
            do_detide = bool(p.cfg.get("detide", False)) if detide is None else detide
            for sv in need:
                fr = reader.at(sv, p.t_product, p.match)
                if fr is None:
                    out[sv] = None
                    continue
                fr = fr[ysl, xsl]
                if do_detide and np.isfinite(fr).any():
                    full = reader.at(tide_vars[0], p.t_product, "exact")
                    nt = reader.at(tide_vars[1], p.t_product, "exact")
                    if full is None or nt is None:
                        raise ValueError(f"term {p.name}: detide needs {tide_vars} at the "
                                         "frame's hour")
                    fr = OV.detide_frame(fr, full[ysl, xsl], nt[ysl, xsl]).astype(np.float32)
                out[sv] = fr
            return out

        kw = dict(ocean=ocean, clim_seq=clim_seq, std=std_t, is_log=list(is_log), dx_km=dx_km,
                  target=target, truth_norm=truth)
        terms = OV.build_seq_terms(plans, defaults, frames_for=frames_for,
                                   rng=np.random.default_rng([seed, start]), **kw)
        for s, p in zip(terms, plans):
            static.setdefault(s.name, _term_static(s.term, p.cfg))
        # the truth's own misfit, per YAML term (store-sourced terms only)
        with torch.no_grad():
            for s in terms:
                if s.n and s.term.y_source.startswith("store:"):
                    r = s.term.y_norm - s.apply(truth[None])[0]
                    acc[s.name]["ss"] += float((r ** 2).sum())
                    acc[s.name]["n"] += s.n
            alt_plans = [p for p in plans if "detide" in p.cfg]
            if alt_plans:
                alt = OV.build_seq_terms(
                    alt_plans, defaults,
                    frames_for=lambda p: frames_for(p, not bool(p.cfg.get("detide"))),
                    rng=np.random.default_rng([seed, start, 1]), **kw)
                for s in alt:
                    if s.n:
                        r = s.term.y_norm - s.apply(truth[None])[0]
                        acc[s.name]["ss_alt"] += float((r ** 2).sum())
                        acc[s.name]["n_alt"] += s.n
        live_all.append([s for s in terms if s.n > 0])
        for k, v in (("truth_norm", seq["target"]), ("labels", seq["labels"]),
                     ("sod", seq["sod"]), ("doy", seq["doy"]), ("lon", seq["lon"]),
                     ("mask", seq["mask"].astype(np.float32)), ("lat", lat_full[ysl, xsl]),
                     ("time_unix", t_unix), ("clim_first", ends[0]), ("clim_last", ends[1])):
            cols[k].append(v)
        if i == 0:
            log("[case] terms of the first sequence:\n" + OV.describe(terms, hw))
        log(f"  [case] sequence {i + 1}/{n_seq}: start step {start} "
            f"({np.datetime64(int(t_unix[0]), 's')}), corner ({int(y0)}, {int(x0)}), "
            f"{len(live_all[-1])} terms with data  {time.time() - t0:6.1f}s")

    m_max = max((len(l) for l in live_all), default=0)
    y_grid = np.full((n_seq, m_max) + hw, np.nan, np.float32)
    obs_mask = np.zeros((n_seq, m_max) + hw, bool)
    term_of = np.full((n_seq, m_max), -1, np.int64)
    term_w = np.zeros((n_seq, m_max, seq_len), np.float32)
    term_frame = np.full((n_seq, m_max), -1, np.int64)
    labels = []
    for i, live in enumerate(live_all):
        labels.append([s.label for s in live])
        for m, s in enumerate(live):
            y_grid[i, m] = s.term.y_grid
            obs_mask[i, m] = s.term.mask.cpu().numpy()
            term_of[i, m] = names.index(s.name)
            term_w[i, m] = s.weights.cpu().numpy()
            term_frame[i, m] = s.frame
    misfit = {}
    for ti, nm in enumerate(names):
        st = static.get(nm)
        a = acc[nm]
        if st is None or a["n"] == 0:
            continue
        rms = float(np.sqrt(a["ss"] / a["n"]))
        row = {"rms_norm": rms, "rms_phys": rms * float(std[st["channel"]]),
               "rel": rms / st["std_norm"] if st["std_norm"] > 0 else float("nan"),
               "n": int(a["n"])}
        if a["n_alt"]:
            alt = float(np.sqrt(a["ss_alt"] / a["n_alt"]))
            row["alt_detide"] = not st["detide"]
            row["alt_rms_phys"] = alt * float(std[st["channel"]])
        misfit[nm] = row
    log("[case] climatology over a sequence, largest pixel value in sigma units: drift "
        + ", ".join(f"{v} {d:.3f}" for v, d in zip(target, clim_drift) if d > 0)
        + "; error of the two-field interpolation at the middle frame "
        + ", ".join(f"{v} {e:.4f}" for v, e in zip(target, clim_err) if e > 0))
    ref = int(np.median(np.asarray(starts)))
    clim_ref =np.stack([evaluate_climatology(ds.stats[v][0], float(ds.doy_ang[ref]))
                         for v in target]).astype(np.float32)
    out = {k: np.stack(v) for k, v in cols.items()}
    meta = dict(size=str(size), seed=seed, n=n_seq, seq_len=seq_len, split=ds.split,
                target=target, obs_name=obs_spec["name"], term_names=names,
                truth_misfit=misfit, clim_cache=getattr(cfg, "clim_cache", None),
                clim_drift_sigma=dict(zip(target, np.round(clim_drift, 5).tolist())),
                clim_interp_err_sigma=dict(zip(target, np.round(clim_err, 5).tolist())),
                dataset_obs=getattr(spec_obs, "name", None),
                live_terms=[len(l) for l in live_all])
    out.update(
        vars=json.dumps(target), starts=np.asarray(starts, np.int64),
        pos=np.asarray(positions, np.int64).reshape(n_seq, 2), std=std, is_log=is_log,
        clim_ref=clim_ref, mask_full=ocean_full.astype(np.float32), lat_full=lat_full,
        dx_m=np.float64(spec_obs.dx_m()), size=str(size), split=str(ds.split),
        config=json.dumps(cfg.as_dict()), obs_spec=json.dumps(obs_spec),
        terms=json.dumps([static.get(nm) for nm in names]), term_of=term_of, term_w=term_w,
        term_frame=term_frame, term_label=json.dumps(labels), y_grid=y_grid,
        obs_mask=obs_mask, meta=json.dumps(meta))
    return out


def misfit_table(case_meta: dict) -> str:
    rows = ["    term          rms(y - A(truth))   assumed std   ratio      n"]
    for nm, r in case_meta.get("truth_misfit", {}).items():
        line = (f"    {nm:<12s}  {r['rms_phys']:10.4f} phys     "
                f"{r['rms_phys'] / r['rel'] if r['rel'] else float('nan'):8.4f}     "
                f"{r['rel']:5.2f}  {r['n']:>8d}")
        if "alt_rms_phys" in r:
            line += (f"   [{'with' if r['alt_detide'] else 'without'} detide: "
                     f"{r['alt_rms_phys']:.4f}]")
        rows.append(line)
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# reading a case back
# ---------------------------------------------------------------------------
def load_case_video(path: str) -> dict:
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    for k in _JSON_KEYS:
        out[k] = json.loads(str(d[k]))
    out["size"], out["split"] = str(d["size"]), str(d["split"])
    return out


def case_terms(case: dict, i: int, device, *, gamma_scale: float = 1.0,
               names: list[str] | None = None, std_scale: dict | None = None
               ) -> list[OV.SeqTerm]:
    """The terms of sequence ``i`` as :class:`sda.obs_video.SeqTerm` on ``device``.

    ``names`` keeps only those YAML terms; ``std_scale {name: factor}`` scales a
    term's error std (a calibration knob that needs no rebuilt case)."""
    seq_len = case["truth_norm"].shape[1]
    ocean = torch.from_numpy(case["mask"][i] > 0.5).to(device)
    clim_seq = OV.frame_clim(torch.from_numpy(case["clim_first"][i]).to(device),
                             torch.from_numpy(case["clim_last"][i]).to(device), seq_len)
    std = torch.from_numpy(case["std"].astype(np.float32)).to(device)
    ctx_cache: dict = {}
    out = []
    for m in range(case["term_of"].shape[1]):
        ti = int(case["term_of"][i, m])
        if ti < 0:
            continue
        tj = case["terms"][ti]
        if names is not None and tj["name"] not in names:
            continue
        w = torch.from_numpy(case["term_w"][i, m]).to(device)
        key = case["term_w"][i, m].tobytes()
        if key not in ctx_cache:
            ctx_cache[key] = OV.seq_context(ocean, clim_seq, std, list(case["is_log"]),
                                            float(case["dx_m"]) / 1000.0, case["vars"], w)
        mask = torch.from_numpy(case["obs_mask"][i, m]).to(device)
        y = torch.from_numpy(case["y_grid"][i, m]).to(device)[mask].float()
        term = O.ObsTerm(name=tj["name"], var=tj["var"], channel=int(tj["channel"]),
                         kind=tj["kind"], mask=mask,
                         std_norm=float(tj["std_norm"]) * float((std_scale or {}).get(tj["name"], 1.0)),
                         gamma=float(tj["gamma"]) * gamma_scale,
                         sigma_px=float(tj["sigma_px"]), demean=bool(tj["demean"]),
                         anomaly=bool(tj.get("anomaly", False)), y_source=tj["y_source"],
                         y_norm=y)
        out.append(OV.SeqTerm(term=term, weights=w, ctx=ctx_cache[key],
                              label=case["term_label"][i][m],
                              frame=int(case["term_frame"][i, m])))
    return out


def case_ctx(case: dict, i: int, members: int, device, doy_clamp=None) -> dict:
    """Batched network inputs of sequence ``i`` for ``members`` members."""
    from diffusion.video_sequence import clamp_doy
    seq_len, (h, w) = case["truth_norm"].shape[1], case["truth_norm"].shape[-2:]
    one = {"cond": torch.zeros(seq_len, 0, h, w),
           "labels": torch.from_numpy(case["labels"][i]),
           "sod": torch.from_numpy(case["sod"][i]),
           "doy": torch.from_numpy(case["doy"][i].astype(np.float32)),
           "lon": torch.from_numpy(case["lon"][i])}
    one = clamp_doy(one, doy_clamp)
    return {k: torch.stack([v] * members, dim=0).to(device) for k, v in one.items()}


def _atomic_savez(path: str, **payload) -> None:
    tmp = path + ".tmp.npz"
    np.savez(tmp, **payload)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=None, help="the experts' YAML")
    ap.add_argument("--ckpt", default=None, help="or a checkpoint (only its config is read)")
    ap.add_argument("--obs", default=None, help="observing-system YAML")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--n", type=int, default=4, help="sequences")
    ap.add_argument("--seq-len", type=int, default=24)
    ap.add_argument("--split", default="val")
    ap.add_argument("--start-hour", type=int, default=0)
    ap.add_argument("--skip-tail", type=int, default=24)
    ap.add_argument("--place-on", default="ssha_swot",
                    help="store product whose passes choose days and crops ('' = none)")
    ap.add_argument("--min-passes", type=int, default=2)
    ap.add_argument("--min-pass-frac", type=float, default=0.03,
                    help="a pass counts when it covers this fraction of the DOMAIN")
    ap.add_argument("--min-coverage", type=float, default=0.10,
                    help="fraction of the PATCH a pass should cover")
    ap.add_argument("--starts", default=None, help="explicit base steps, comma separated")
    ap.add_argument("--pos", default=None, help="explicit corner y0,x0 for every sequence")
    ap.add_argument("--terms", default=None)
    ap.add_argument("--include-optional", action="store_true")
    ap.add_argument("--min-day-frames", type=int, default=12)
    ap.add_argument("--obs-dataset", default="diffusion/datasets/gulfstream_sssv2.yaml",
                    help="dataset descriptor the observation products are read through")
    ap.add_argument("--cache-dir", default=os.environ.get("CACHE_DIR"))
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        raise SystemExit(_selftest())
    if not (args.obs and args.out_dir):
        ap.error("--obs and --out-dir are required")

    from diffusion.data_video_lazy import LazyVideoDataset
    from diffusion.dataset_spec import resolve_spec
    cfg = load_video_cfg(args.config, args.ckpt, args.cache_dir, args.dataset)
    down = 2 ** (len(cfg.channel_mult) - 1)
    if args.size % down:
        raise SystemExit(f"--size {args.size} is not divisible by {down}")
    spec = resolve_spec(cfg)
    spec_obs = resolve_spec(dataclasses.replace(cfg, dataset=args.obs_dataset))
    ds = LazyVideoDataset(cfg, split=args.split, spec=spec)
    obs_spec = O.load_obs_spec(args.obs)
    reader = StoreReader(spec_obs)

    if args.starts:
        starts = np.array([int(s) for s in args.starts.split(",")], dtype=np.int64)
        cand_passes = {int(s): (pass_footprints(reader, args.place_on,
                                                ds.t_unix[int(s) + np.arange(args.seq_len)],
                                                args.min_pass_frac) if args.place_on else {})
                       for s in starts}
    else:
        cand = sequence_starts(ds, args.seq_len, start_hour=args.start_hour,
                               skip_tail=args.skip_tail)
        if cand.size == 0:
            raise SystemExit(f"no {args.seq_len}-frame sequence starting at "
                             f"{args.start_hour:02d}:00 UTC fits split {args.split!r}")
        cand_passes = {}
        if args.place_on:
            t0 = time.time()
            for s in cand:
                p = pass_footprints(reader, args.place_on,
                                    ds.t_unix[int(s) + np.arange(args.seq_len)],
                                    args.min_pass_frac)
                if len(p) >= args.min_passes:
                    cand_passes[int(s)] = p
            print(f"[case] {len(cand_passes)} of {cand.size} candidate days have >= "
                  f"{args.min_passes} passes of {args.place_on} "
                  f"({time.time() - t0:.0f} s to scan)")
            cand = np.array(sorted(cand_passes), dtype=np.int64)
            if cand.size == 0:
                raise SystemExit("no day satisfies --min-passes / --min-pass-frac")
        pick = np.unique(np.linspace(0, cand.size - 1, min(args.n, cand.size)).round().astype(int))
        starts = cand[pick]
    if args.pos:
        y0, x0 = (int(v) for v in args.pos.split(","))
        positions = [(y0, x0)] * len(starts)
        cover = [{} for _ in starts]
    else:
        positions, cover = [], []
        for s in starts:
            p, fr = place_on_passes(ds.ocean, args.size, cfg.ocean_frac,
                                    cand_passes.get(int(s), {}), [args.seed, int(s)],
                                    args.min_coverage)
            positions.append(p)
            cover.append(fr)
    names = args.terms.split(",") if args.terms else None
    case = build_case_video(cfg, ds, spec_obs, obs_spec, starts, positions, args.size,
                            seq_len=args.seq_len, seed=args.seed, term_names=names,
                            include_optional=args.include_optional,
                            min_day_frames=args.min_day_frames)
    meta = json.loads(case["meta"])
    meta["pass_cover"] = [{str(k): v for k, v in c.items()} for c in cover]
    meta["place_on"] = args.place_on
    case["meta"] = json.dumps(meta)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"case_video_{args.size}.npz")
    _atomic_savez(path, **case)
    print("[case] the truth's own misfit per term (ratio ~ 1 is a consistent error std):\n"
          + misfit_table(meta))
    for s, c in zip(starts, cover):
        if c:
            print(f"[case] start {int(s)}: passes at frames "
                  + ", ".join(f"{k} ({100 * v:.0f}% of the patch)" for k, v in sorted(c.items())))
    print(f"[case] wrote {path}: {len(starts)} sequences x {args.seq_len} frames, "
          f"{case['y_grid'].shape[1]} term slots")


# ---------------------------------------------------------------------------
# selftest: a fake store with the products' real time semantics
# ---------------------------------------------------------------------------
class _Cad:
    def __init__(self, name):
        self.name = name


class _FakeFamily:
    def __init__(self, times: dict, arrays: dict, lat):
        self._t, self._a, self._lat = times, arrays, lat

    def times(self, cad):
        return self._t[cad.name]

    def take(self, cad, var, idx):
        return self._a[var][np.asarray(idx)]

    def coord(self, path):
        return self._lat


class _FakeSpec:
    name = "fake"

    def __init__(self, family, cadence: dict):
        self.family, self._cad = family, cadence
        self.base = _Cad("hourly")

    def cadence_of(self, var):
        return _Cad(self._cad.get(var, "hourly"))

    def dx_m(self):
        return 1818.0


class _FakeDS:
    """The part of ``ZarrVideoDataset`` the builder uses, on random fields."""

    def __init__(self, cfg, norm: np.ndarray, t_unix, ocean, stats, split="val"):
        self.cfg, self.T, self.split = cfg, int(cfg.n_frames), split
        self._norm, self.t_unix, self.ocean, self.stats = norm, t_unix, ocean, stats
        self.NY, self.NX = ocean.shape
        self.doy_ang = 2 * np.pi * np.mod(t_unix / 86400.0, 365.2425) / 365.2425
        n = t_unix.size
        self.valid_days = np.arange(0, n - self.T + 1, dtype=np.int64)
        self.lon = np.tile(np.linspace(-70, -50, self.NX, dtype=np.float32), (self.NY, 1))

    def window(self, start, ysl, xsl):
        f = int(start) + np.arange(self.T)
        return {"target": torch.from_numpy(self._norm[f][:, :, ysl, xsl].copy()),
                "labels": torch.from_numpy(np.stack([np.cos(self.t_unix[f] / 7000.0),
                                                     np.sin(self.t_unix[f] / 7000.0)], 1
                                                    ).astype(np.float32)),
                "sod": torch.from_numpy(np.mod(self.t_unix[f], 86400.0).astype(np.float32)),
                "doy": torch.from_numpy((self.doy_ang[f] / (2 * np.pi)).astype(np.float32)),
                "lon": torch.from_numpy(self.lon[ysl, xsl].copy()),
                "mask": torch.from_numpy(self.ocean[ysl, xsl].astype(np.float32)[None])}


def _fake_world(seed: int = 0, rho: float = 0.9) -> dict:
    """A small store with the real products' time semantics, for the selftests
    of this module, ``sda.assimilate_video`` and ``sda.diagnostics_sda_video``.

    Truth: three channels, unit-variance AR(1) in time (hour-to-hour
    correlation ``rho``), white in space. Products: clouded hourly SST, two
    swaths a day that include a tide and their own reference level, daily means
    stamped 12:00. Returns the pieces ``build_case_video`` takes."""
    from diffusion.config import Config
    rng = np.random.default_rng(seed)
    ny, nx, patch, nh = 48, 80, 32, 24 * 4 + 7
    target = ["ssh_nt", "sst", "sss"]
    cfg = Config(target=target, n_frames=6, patch=patch, ocean_frac=0.5,
                 channel_mult=[1, 2], cond_vars=[], label_vars=[], use_ocean_mask=False,
                 sigma_min=0.002, sigma_max=200.0, rho=7.0, sampler_steps=64, s_churn=10.0,
                 sigma_divide=0.5)
    t0 = 1496275200.0 - 5 * 3600.0                   # 5 h before 2017-06-01 00:00 UTC
    t_unix = t0 + 3600.0 * np.arange(nh)
    ocean = np.ones((ny, nx), np.float32)
    ocean[:3] = 0.0
    std = {"ssh_nt": 0.26, "sst": 0.73, "sss": 0.06}
    clim = {v: (rng.standard_normal((1, ny, nx)) * 0.2).astype(np.float32) for v in target}
    norm = rng.standard_normal((nh, 3, ny, nx)).astype(np.float32)
    # smooth in time so a daily mean differs from a snapshot but is not noise
    for i in range(1, nh):
        norm[i] = rho * norm[i - 1] + np.sqrt(1 - rho ** 2) * norm[i]
    norm[:, :, ocean < 0.5] = 0.0
    stats = {v: (clim[v], std[v], False) for v in target}
    ds = _FakeDS(cfg, norm, t_unix, ocean, stats)
    phys = lambda ch: norm[:, ch] * std[target[ch]] + clim[target[ch]]
    anom = norm[:, 0] * std["ssh_nt"]                           # ssh_nt anomaly, m
    xx = np.linspace(-1, 1, nx, dtype=np.float32)[None, None, :]
    tide = (0.3 * np.cos(2 * np.pi * (t_unix - t0) / 44714.0)[:, None, None] * (1.0 + 0.3 * xx)
            ).astype(np.float32) + np.zeros((nh, ny, nx), np.float32)
    ssh_nt = phys(0)
    swot = np.full((nh, ny, nx), np.nan, np.float32)
    day0 = int(np.flatnonzero(np.mod(t_unix, 86400.0) == 0)[0])          # 00:00 of day 1
    for d in range(4):
        for hr, cols, off in ((9, slice(20, 34), 0.41), (20, slice(44, 58), -0.17)):
            f = day0 + 24 * d + hr
            if f < nh:
                swot[f][:, cols] = (anom[f] + tide[f] + off)[:, cols]
    sst_sat = phys(1).copy()
    sst_sat[:, :, : nx // 3] = np.nan
    sst_sat[::2] = np.nan                                           # clouds every other hour
    days = np.unique(np.floor(t_unix / 86400.0)).astype(np.int64)
    t_day = days * 86400.0 + 43200.0
    day_of = np.floor(t_unix / 86400.0).astype(np.int64)
    oc = torch.from_numpy(ocean > 0.5)
    # blurred over the DOMAIN; the operator blurs inside the crop, so the two agree
    # only where the kernel (radius 5 px) stays inside it: hence border_px 6 below
    aviso = np.stack([O.gaussian_blur(torch.from_numpy(anom[day_of == d].mean(0))[None, None],
                                      3.0 / 1.818, oc)[0, 0].numpy() + 0.05 for d in days])
    sst_day = np.stack([phys(1)[day_of == d].mean(0) for d in days])
    fam = _FakeFamily({"hourly": t_unix, "daily": t_day},
                      {"ssha_swot": swot, "sst_sat": sst_sat, "ssh": ssh_nt + tide,
                       "ssh_nt": ssh_nt, "ssha_aviso": aviso.astype(np.float32),
                       "sst_radiometer": sst_day.astype(np.float32)},
                      np.tile(np.linspace(30, 40, ny, dtype=np.float32)[:, None], (1, nx)))
    spec = _FakeSpec(fam, {"ssha_aviso": "daily", "sst_radiometer": "daily"})
    obs_spec = {"name": "fake_video", "defaults": {"gamma": 0.1, "border_px": 6,
                                                   "tide_vars": ["ssh", "ssh_nt"]},
                "optional_terms": [],
                "terms": [
        {"name": "sst_sat", "var": "sst", "kind": "pointwise", "noise_std": 0.05,
         "y_source": "store:sst_sat", "mask": {"source": "store_finite", "var": "sst_sat"}},
        {"name": "ssh_swot", "var": "ssh_nt", "kind": "pointwise", "demean": True,
         "anomaly": True, "detide": True, "noise_std": 0.05, "y_source": "store:ssha_swot",
         "mask": {"source": "store_finite", "var": "ssha_swot"}},
        {"name": "ssh_aviso", "var": "ssh_nt", "kind": "blur", "sigma_km": 3.0,
         "demean": True, "anomaly": True, "noise_std": 0.03, "time": "day_mean",
         "y_source": "store:ssha_aviso", "mask": {"source": "full"}},
        {"name": "sst_l4", "var": "sst", "kind": "blur", "sigma_km": 0.0, "noise_std": 0.03,
         "time": "day_mean", "y_source": "store:sst_radiometer", "mask": {"source": "full"}},
        {"name": "sss_known", "var": "sss", "kind": "pointwise", "noise_std_norm": 0.01,
         "y_source": "truth", "mask": {"source": "full"}}]}
    return dict(cfg=cfg, ds=ds, spec=spec, obs_spec=obs_spec, t_unix=t_unix, day0=day0,
                ocean=ocean, patch=patch, rho=rho, target=target)


def _fake_case(n: int = 2, seq_len: int = 24, seed: int = 0, rho: float = 0.9,
               terms: list[str] | None = None) -> dict:
    """A loaded case (as :func:`load_case_video` returns it) on the fake world."""
    import tempfile
    w = _fake_world(seed, rho)
    starts = sequence_starts(w["ds"], seq_len, start_hour=0, skip_tail=24)[:n]
    reader = StoreReader(w["spec"])
    pos = []
    for s in starts:
        p = pass_footprints(reader, "ssha_swot", w["t_unix"][int(s) + np.arange(seq_len)], 0.03)
        pos.append(place_on_passes(w["ocean"], w["patch"], 0.5, p, [seed, int(s)], 0.10,
                                   stride=4)[0])
    case = build_case_video(w["cfg"], w["ds"], w["spec"], w["obs_spec"], starts, pos,
                            w["patch"], seq_len=seq_len, seed=seed, term_names=terms,
                            log=lambda *_: None)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, f"case_video_{w['patch']}.npz")
        _atomic_savez(path, **case)
        return load_case_video(path)


def _selftest() -> int:
    import tempfile
    ok = True

    def check(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    print("[sda.case_video] selftest")
    w = _fake_world()
    cfg, ds, spec, obs_spec, t_unix, day0, ocean, patch = (
        w[k] for k in ("cfg", "ds", "spec", "obs_spec", "t_unix", "day0", "ocean", "patch"))

    # 1. sequences start at 00:00 UTC and fit the record
    starts = sequence_starts(ds, 24, start_hour=0, skip_tail=24)
    check(starts.tolist() == [day0, day0 + 24, day0 + 48]
          and bool(np.all(np.mod(t_unix[starts], 86400.0) == 0)),
          f"sequences start at 00:00 UTC, the last day (tail) is left out: {starts.tolist()}")
    check(sequence_starts(ds, 48, skip_tail=24).tolist() == [day0, day0 + 24],
          "a 48 h sequence needs both days inside the record")

    # 2. passes and placement
    reader = StoreReader(spec)
    passes = pass_footprints(reader, "ssha_swot", t_unix[day0 + np.arange(24)], 0.03)
    check(sorted(passes) == [9, 20], f"two passes found, at frames {sorted(passes)}")
    (y0, x0), cov = place_on_passes(ocean, patch, 0.5, passes, [0, day0], 0.10, stride=4)
    check(min(cov.values()) >= 0.10 and x0 + patch > 44 and x0 < 34,
          f"the crop ({y0}, {x0}) holds both passes: {cov}")

    # 3. the case
    positions = [(y0, x0)] * 2
    logs = []
    case = build_case_video(cfg, ds, spec, obs_spec, starts[:2], positions, patch,
                            seq_len=24, seed=1, log=logs.append)
    meta = json.loads(case["meta"])
    n_live = case["y_grid"].shape[1]
    check(case["truth_norm"].shape == (2, 24, 3, patch, patch)
          and case["labels"].shape == (2, 24, 2) and case["time_unix"].shape == (2, 24)
          and case["clim_first"].shape == (2, 3, patch, patch)
          and case["term_w"].shape == (2, n_live, 24),
          f"shapes: truth (2,24,3,{patch},{patch}), {n_live} term slots per sequence")
    labs = json.loads(case["term_label"])[0]
    want = 12 + 2 + 1 + 1 + 24           # clear hours, passes, two daily means, known sss
    check(n_live == want and sum(l.startswith("ssh_swot@") for l in labs) == 2
          and "ssh_aviso@day17318" in labs,
          f"only terms with data are kept: {n_live} (12 sst_sat hours, 2 passes, 2 daily, 24 sss)")
    mf = meta["truth_misfit"]
    check(mf["sst_sat"]["rms_phys"] < 1e-5 and mf["sst_l4"]["rms_phys"] < 1e-5
          and mf["ssh_aviso"]["rms_phys"] < 1e-4,
          f"truth misfit of snapshot and daily-mean products is zero by construction "
          f"(aviso {mf['ssh_aviso']['rms_phys']:.1e} m)")
    check(mf["ssh_swot"]["rms_phys"] < 1e-5 and mf["ssh_swot"]["alt_rms_phys"] > 5e-3
          and mf["ssh_swot"]["alt_detide"] is False,
          f"SWOT: de-tided misfit {mf['ssh_swot']['rms_phys']:.1e} m, without de-tiding "
          f"{mf['ssh_swot']['alt_rms_phys']:.3f} m (the tide's shape across the swath)")
    check(np.array_equal(np.isfinite(case["y_grid"]), case["obs_mask"])
          and not case["obs_mask"][:, :, case["mask"][0] < 0.5].any(),
          "y is finite exactly on the term masks; nothing observed on land")

    # 4. round trip and rebuilt terms
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "case_video_32.npz")
        _atomic_savez(path, **case)
        back = load_case_video(path)
    check(set(CASE_VIDEO_KEYS) <= set(back) and back["meta"]["seq_len"] == 24,
          "npz round trip keeps every key")
    terms = case_terms(back, 0, "cpu")
    truth = torch.from_numpy(back["truth_norm"][0])
    A = OV.build_seq_operator(terms)
    y, sd_, _ = OV.concat_seq_y(terms, 1, "cpu")
    r = (y[0] - A(truth[None])[0]) / sd_
    store_n = sum(s.n for s in terms if s.term.y_source.startswith("store:"))
    check(len(terms) == n_live and float(r[:store_n].abs().max()) < 1e-2
          and 0.8 < float(r[store_n:].std()) < 1.2,
          "rebuilt terms reproduce y: store terms match the truth, the truth-sourced "
          f"term carries its unit noise ({float(r[store_n:].std()):.2f})")
    sub = case_terms(back, 0, "cpu", names=["ssh_swot"], gamma_scale=2.0,
                     std_scale={"ssh_swot": 3.0})
    check(len(sub) == 2 and abs(sub[0].term.gamma - 0.2) < 1e-9
          and abs(sub[0].term.std_norm - 3 * 0.05 / 0.26) < 1e-6 and sub[0].frame == 9,
          "--terms subset, gamma and std scaling apply at load time")
    ctx = case_ctx(back, 1, 3, "cpu", doy_clamp=(0.0, 0.38))
    check(ctx["sod"].shape == (3, 24) and float(ctx["sod"][0, 0]) == 0.0
          and float(ctx["doy"].max()) <= 0.38 + 1e-6 and float(back["doy"].max()) > 0.38
          and ctx["labels"].shape == (3, 24, 2) and ctx["cond"].shape == (3, 24, 0, patch, patch),
          "network inputs per frame; the year-fraction clamp touches the ctx only")
    print(misfit_table(meta))
    print(f"[sda.case_video] {'OK' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    main()
