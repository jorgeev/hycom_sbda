"""Windows from the two-expert video prior, next to the real windows they match.

    python -m eval.gen_video --small <run|.pt> --large <run|.pt> --out-dir <dir> \
        [--size patch|full|N] [--n 64] [--k 2] [--sampler two_stage|asis|vp] \
        [--sigma-divide 0.5] [--real-from <dir|npz>] [--save-trunk] [--trunk-from <dir|npz>]
    python -m eval.gen_video --config <yaml> --real-only --split train --out-dir <dir>

Writes ``<out-dir>/samples_video_<size>.npz`` in NORMALISED anomaly units (the
units the network works in; ``x * std + clim_ref`` is physical):

    gen_norm    (N, K, T, C, H, W) float32   absent with --real-only
    truth_norm  (N, T, C, H, W)    float32   the real window at the same time and place
    labels (N, T, L)  sod (N, T)  doy (N, T)  lon (N, H, W)   the network's inputs
    starts (N,)  time_unix (N, T)  pos (N, 2)  mask (N, H, W)  lat (N, H, W)
    std (C,)  is_log (C,)  clim_ref (C, NY, NX)  mask_full  lat_full  dx_m
    vars, size, split, config_small, config_large, meta (JSON)

The prior is unconditional in the sense that no observation enters; it is still
told the calendar and tidal phase of each frame, which is why every generated
window is tied to a real start time (and gets the real window as its reference).

Samplers
  two_stage  large expert down to the switch sigma, small expert below, with
             the switch on a grid node, capped churn and the sigma guard
             (``diffusion.video_prior``). The state at the first node ("trunk",
             sigma 1.0 by default) can be saved and reused: another switch or
             another small-expert checkpoint then costs only the steps below it.
  asis       ``diffusion.sample_video`` exactly (same seeding), as a baseline.
  vp         ``sda.vpsde.vp_sample`` through the guarded sigma switch.

Real windows are read on demand (``diffusion.data_video_lazy``), so nothing here
waits for the 66 GB preload; ``--real-from`` skips the store entirely. Samples
are written batch by batch under ``<out-dir>/shards_<size>/`` and merged at the
end, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
import torch

from diffusion.config import load_config
from diffusion.data import evaluate_climatology
from diffusion.data_video import ZarrVideoDataset
from diffusion.data_video_lazy import LazyVideoDataset
from diffusion.dataset_spec import resolve_spec
from diffusion.edm_video import heun_sampler_video
from diffusion.networks_video import video_label_dim
from diffusion.sample_video import window_slices
from diffusion.video_prior import (CTX_KEYS, VideoPrior, plan_from_cfg, sample_from_trunk,
                                   sample_trunk, seeded, stack_ctx)

REAL_KEYS = ("truth_norm", "labels", "sod", "doy", "lon", "starts", "time_unix", "pos",
             "mask", "lat", "std", "is_log", "clim_ref", "mask_full", "lat_full", "dx_m")


# ---------------------------------------------------------------------------
# which windows
# ---------------------------------------------------------------------------
def pick_starts(valid: np.ndarray, n: int, skip_tail: int = 24) -> np.ndarray:
    """``n`` window starts on a constant stride that shares no factor with 24.

    Evenly spaced starts on an hourly axis usually land on a handful of hours
    of the day (869 starts / 32 windows = every 27 h: fine; / 37 = every 24 h:
    one hour of day only), which starves anything binned by solar or tidal
    phase. A stride coprime with 24 visits every hour. ``skip_tail`` drops the
    end of the record, whose monthly climatology is poorly constrained (see
    ``eval.gen_prior.pick_real_days``).
    """
    pool = valid[:-skip_tail] if skip_tail > 0 and valid.size > skip_tail else valid
    if pool.size == 0:
        raise ValueError("no window starts to choose from")
    stride = max(pool.size // max(n, 1), 1)
    while stride > 1 and math.gcd(stride, 24) != 1:
        stride -= 1
    return pool[(np.arange(n) * stride) % pool.size]


def lattice_positions(ny: int, nx: int, size: int) -> list[tuple[int, int]]:
    """Corners of a fixed lattice of ``size`` boxes covering the domain (2 x 3
    for 256 boxes on 576 x 936). A few fixed places, each seen at many times,
    is what a per-pixel fit against tidal phase needs."""
    rows = max(ny // size, 1)
    cols = max(nx // size, 1)
    ys = np.linspace(0, ny - size, rows).round().astype(int)
    xs = np.linspace(0, nx - size, cols).round().astype(int)
    return [(int(y), int(x)) for y in ys for x in xs]


def window_boxes(ds, size, starts, positions: str, seed: int):
    if size == "full":
        return [ds.full_slices() for _ in starts]
    n = int(size)
    if positions == "random":
        return [window_slices(ds, n, int(s), seed) for s in starts]
    lat = lattice_positions(ds.NY, ds.NX, n)
    out = []
    for i, _ in enumerate(starts):
        y0, x0 = lat[i % len(lat)]
        out.append((slice(y0, y0 + n), slice(x0, x0 + n)))
    return out


# ---------------------------------------------------------------------------
# real windows
# ---------------------------------------------------------------------------
def read_real(ds, spec, cfg, starts, boxes, log=print) -> dict:
    """Truth, network inputs and geometry of the chosen windows, from the store."""
    lat_full = np.asarray(spec.family.coord("coords/lat"), dtype=np.float32)
    if lat_full.ndim == 1:
        lat_full = np.broadcast_to(lat_full[:, None], (ds.NY, ds.NX)).copy()
    cols = {k: [] for k in ("truth_norm", "labels", "sod", "doy", "lon", "mask",
                            "lat", "time_unix", "pos")}
    t0 = time.time()
    for i, (start, (ysl, xsl)) in enumerate(zip(starts, boxes)):
        item = ds.window(int(start), ysl, xsl)
        cols["truth_norm"].append(item["target"].numpy())
        for k in ("labels", "sod", "doy", "lon"):
            cols[k].append(item[k].numpy())
        cols["mask"].append(item["mask"][0].numpy())
        cols["lat"].append(lat_full[ysl, xsl])
        cols["time_unix"].append(ds.t_unix[ds.frames_of(int(start))])
        cols["pos"].append((ysl.start, xsl.start))
        if (i + 1) % 16 == 0 or i + 1 == len(starts):
            log(f"  real windows {i + 1}/{len(starts)} ({time.time() - t0:.0f} s)")
    out = {k: np.stack(v) for k, v in cols.items()}
    out["pos"] = out["pos"].astype(np.int64)
    out["starts"] = np.array([int(s) for s in starts], dtype=np.int64)
    # one reference climatology for plots in physical units: the middle of the
    # sampled period (a monthly climatology moves < 0.01 sigma across a window)
    ref = int(np.median(out["starts"]))
    out["clim_ref"] = np.stack([
        evaluate_climatology(ds.stats[v][0], float(ds.doy_ang[ref])) for v in cfg.target
    ]).astype(np.float32)
    out["std"] = np.array([ds.stats[v][1] for v in cfg.target], dtype=np.float64)
    out["is_log"] = np.array([bool(ds.stats[v][2]) for v in cfg.target])
    out["mask_full"] = ds.ocean.astype(np.float32)
    out["lat_full"] = lat_full
    out["dx_m"] = np.float64(spec.dx_m())
    return out


def load_real(path: str, size, target: list[str], n: int | None) -> dict:
    """The real side of an earlier ``samples_video_<size>.npz`` (``--real-from``)."""
    if os.path.isdir(path):
        path = os.path.join(path, f"samples_video_{size}.npz")
    with np.load(path) as z:
        have = json.loads(str(z["vars"]))
        if have != list(target):
            raise SystemExit(f"[gen] {path} holds {have}, the model generates {target}")
        if str(z["size"]) != str(size):
            raise SystemExit(f"[gen] {path} is size {z['size']}, asked for {size}")
        out = {k: z[k] for k in REAL_KEYS}
        out["_split"] = str(z["split"])
        out["_fingerprint"] = json.loads(str(z["meta"])).get("cache")
    total = out["starts"].shape[0]
    if n is not None and n > total:
        raise SystemExit(f"[gen] {path} has {total} windows, asked for {n}")
    if n is not None and n < total:
        for k in ("truth_norm", "labels", "sod", "doy", "lon", "starts", "time_unix",
                  "pos", "mask", "lat"):
            out[k] = out[k][:n]
    out["_path"] = path
    return out


# ---------------------------------------------------------------------------
# shards
# ---------------------------------------------------------------------------
def _atomic_save(path: str, arr: np.ndarray) -> None:
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def _atomic_savez(path: str, **payload) -> None:
    tmp = path + ".tmp.npz"
    np.savez(tmp, **payload)
    os.replace(tmp, path)


def shard_dir(out_dir: str, size, key: dict) -> str:
    """The shard folder of this run; refuses one left by a different setup."""
    d = os.path.join(out_dir, f"shards_{size}")
    os.makedirs(d, exist_ok=True)
    man = os.path.join(d, "manifest.json")
    text = json.dumps(key, sort_keys=True)
    if os.path.exists(man):
        with open(man) as f:
            old = f.read()
        if old != text:
            raise SystemExit(
                f"[gen] {d} holds shards of a different run (sampler, seeds, windows "
                "or batch size changed). Delete that folder to start over.")
    else:
        with open(man, "w") as f:
            f.write(text)
    return d


# ---------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------
def make_batches(n: int, k: int, batch: int, per_window: bool) -> list[list[tuple[int, int]]]:
    """Rows ``(window, member)`` grouped into batches. ``per_window`` keeps a
    batch inside one window (the grouping ``diffusion.sample_video`` seeds by)."""
    if per_window:
        return [[(i, j) for j in range(lo, min(lo + batch, k))]
                for i in range(n) for lo in range(0, k, batch)]
    rows = [(i, j) for i in range(n) for j in range(k)]
    return [rows[lo:lo + batch] for lo in range(0, len(rows), batch)]


def rows_ctx(real: dict, rows, device) -> dict:
    t, h, w = real["truth_norm"].shape[1], *real["truth_norm"].shape[-2:]
    ctxs = []
    for i, _ in rows:
        ctxs.append({"cond": torch.zeros(t, 0, h, w),
                     "labels": torch.from_numpy(real["labels"][i]),
                     "sod": torch.from_numpy(real["sod"][i]),
                     "doy": torch.from_numpy(real.get("doy_net", real["doy"])[i]),
                     "lon": torch.from_numpy(real["lon"][i])})
    return stack_ctx(ctxs, device)


@torch.no_grad()
def two_stage_rows(prior, plan, k_node, real, rows, device, seed, *, s_noise,
                   trunk=None, want_trunk=False, guard=True):
    """``(x, x_trunk, calls)`` for a batch of rows; halves the batch on OOM.

    Every row has its own noise streams (trunk: ``(seed, start, member, 1)``,
    below the trunk: ``(..., 2)``), so the split changes nothing but memory.
    """
    try:
        ctx = rows_ctx(real, rows, device)
        d_l = prior.denoiser(ctx, "large" if prior.two_experts else "small", guard=guard)
        d_s = prior.denoiser(ctx, "small")
        t, c = real["truth_norm"].shape[1:3]
        h, w = real["truth_norm"].shape[-2:]
        keys = [(seed, int(real["starts"][i]), j) for i, j in rows]
        if trunk is None:
            g1 = [seeded(device, *kk, 1) for kk in keys]
            x_t = sample_trunk(d_l, (len(rows), t, c, h, w), plan, k_node,
                               s_noise=s_noise, generator=g1, device=device)
        else:
            x_t = torch.from_numpy(trunk).to(device)
        g2 = [seeded(device, *kk, 2) for kk in keys]
        x = sample_from_trunk(d_l, d_s, x_t, plan, k_node, s_noise=s_noise, generator=g2)
        calls = {"large": d_l.summary(), "small": d_s.summary()}
        return (x.float().cpu().numpy(),
                x_t.float().cpu().numpy() if want_trunk else None, calls)
    except torch.cuda.OutOfMemoryError:
        if len(rows) == 1:
            raise
        torch.cuda.empty_cache()
        h_ = len(rows) // 2
        print(f"  [oom] batch of {len(rows)} does not fit; splitting", flush=True)
        a = two_stage_rows(prior, plan, k_node, real, rows[:h_], device, seed,
                           s_noise=s_noise, trunk=None if trunk is None else trunk[:h_],
                           want_trunk=want_trunk, guard=guard)
        b = two_stage_rows(prior, plan, k_node, real, rows[h_:], device, seed,
                           s_noise=s_noise, trunk=None if trunk is None else trunk[h_:],
                           want_trunk=want_trunk, guard=guard)
        return (np.concatenate([a[0], b[0]]),
                np.concatenate([a[1], b[1]]) if want_trunk else None, b[2])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--small", default=None, help="small-sigma expert (run dir or .pt)")
    ap.add_argument("--large", default=None, help="large-sigma expert (run dir or .pt)")
    ap.add_argument("--single", default=None, help="one network for all sigma")
    ap.add_argument("--config", default=None,
                    help="YAML config, for --real-only without loading a checkpoint")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--size", default="patch", help="'patch', 'full' or an integer N")
    ap.add_argument("--n", type=int, default=None,
                    help="windows (default 64 for patches, 16 for full)")
    ap.add_argument("--k", type=int, default=None,
                    help="members per window (default 2 for patches, 3 for full)")
    ap.add_argument("--batch", type=int, default=None,
                    help="samples per network call (default 8 for patches, 1 for full)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--skip-tail", type=int, default=24)
    ap.add_argument("--positions", default="lattice", choices=["lattice", "random"])
    ap.add_argument("--real-only", action="store_true",
                    help="write the real windows only (a reference file)")
    ap.add_argument("--real-from", default=None,
                    help="reuse the real windows of an earlier file (no store access)")
    ap.add_argument("--preload", action="store_true",
                    help="use the preloading dataset (it can fit a missing climatology)")
    ap.add_argument("--sampler", default="two_stage", choices=["two_stage", "asis", "vp"])
    ap.add_argument("--sigma-divide", type=float, default=None)
    ap.add_argument("--nodes", default="1.0,0.5,0.3",
                    help="sigmas put on grid nodes (the switch is always added)")
    ap.add_argument("--save-trunk", action="store_true",
                    help="also write trunk_<size>.npz, the state at the first node")
    ap.add_argument("--trunk-from", default=None, help="continue from a saved trunk")
    ap.add_argument("--no-guard", action="store_true")
    ap.add_argument("--doy-clamp", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="clip the year fraction GIVEN TO THE NETWORK to [LO, HI] (the "
                         "range it was trained on); the file keeps the true `doy`. For "
                         "windows whose dates lie outside the training period")
    ap.add_argument("--sampler-steps", type=int, default=None)
    ap.add_argument("--sigma-min", type=float, default=None)
    ap.add_argument("--sigma-max", type=float, default=None)
    ap.add_argument("--s-churn", type=float, default=None)
    ap.add_argument("--s-noise", type=float, default=None)
    ap.add_argument("--vp-steps", type=int, default=256)
    ap.add_argument("--corrections", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--weights", default="ema", choices=["ema", "model"])
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--cache-dir", default=os.environ.get("CACHE_DIR"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--zarr-path", default=None)
    ap.add_argument("--max-days", type=int, default=None)
    ap.add_argument("--keep-shards", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    overrides = {"dataset": args.dataset, "zarr_path": args.zarr_path,
                 "max_days": args.max_days}
    two = bool(args.small and args.large)
    prior = None
    if args.real_only and args.config:
        cfg = load_config(args.config, **{k: v for k, v in overrides.items() if v is not None})
        if args.cache_dir:
            cfg.clim_cache = os.path.join(args.cache_dir, os.path.basename(cfg.clim_cache))
    else:
        if not two and not args.single:
            raise SystemExit("pass --small and --large, or --single "
                             "(or --config with --real-only)")
        prior = VideoPrior.load(args.small if two else args.single,
                                args.large if two else None, device,
                                weights=args.weights, cache_dir=args.cache_dir,
                                sigma_divide=args.sigma_divide, precision=args.precision,
                                overrides=overrides)
        cfg = prior.cfg
        for k, v in (("sampler_steps", args.sampler_steps), ("sigma_min", args.sigma_min),
                     ("sigma_max", args.sigma_max), ("s_churn", args.s_churn),
                     ("s_noise", args.s_noise)):
            if v is not None:
                setattr(cfg, k, v)

    if args.size == "patch":
        size = cfg.patch
    elif args.size == "full":
        size = "full"
    else:
        size = int(args.size)
        down = 2 ** (len(cfg.channel_mult) - 1)
        if size % down:
            raise SystemExit(f"--size {size} is not divisible by {down}")
    full = size == "full"
    n = args.n if args.n is not None else (16 if full else 64)
    k = args.k if args.k is not None else (3 if full else 2)
    batch = args.batch if args.batch is not None else (1 if full else 8)
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"samples_video_{size}.npz")

    # -- the real side ---------------------------------------------------------
    if args.real_from:
        real = load_real(args.real_from, size, cfg.target, args.n)
        n = real["starts"].shape[0]
        split = real.pop("_split")
        fingerprint = real.pop("_fingerprint")
        print(f"[gen] {n} real windows reused from {real.pop('_path')}")
    else:
        spec = resolve_spec(cfg)
        ds_cls = ZarrVideoDataset if args.preload else LazyVideoDataset
        ds = ds_cls(cfg, split=args.split, spec=spec)
        starts = pick_starts(ds.valid_days, n, args.skip_tail)
        boxes = window_boxes(ds, size, starts, args.positions, args.seed)
        hours = np.unique(np.mod(ds.t_unix[starts], 86400.0) // 3600).size
        print(f"[gen] {n} windows of split {args.split!r}, stride "
              f"{int(starts[1] - starts[0]) if n > 1 else 0} h, {hours} distinct start "
              f"hours, positions={'full frame' if full else args.positions}")
        real = read_real(ds, spec, cfg, starts, boxes)
        split = args.split
        fingerprint = ({v: {"std": float(ds.stats[v][1]),
                            "clim_sha1": hashlib.sha1(np.ascontiguousarray(
                                ds.stats[v][0]).tobytes()).hexdigest()[:12]}
                        for v in cfg.target})

    base = {"vars": json.dumps(list(cfg.target)), "size": str(size), "split": split}
    base.update({kk: real[kk] for kk in REAL_KEYS})
    meta = {"n": int(n), "split": split, "seed": args.seed, "size": str(size),
            "positions": "full" if full else args.positions, "cache": fingerprint,
            "clim_cache": cfg.clim_cache, "real_from": args.real_from}

    if args.real_only:
        meta["real_only"] = True
        base["config_small"] = json.dumps(cfg.as_dict())
        base["config_large"] = json.dumps(None)
        _atomic_savez(out_path, meta=json.dumps(meta), **base)
        print(f"[gen] wrote {out_path} (real windows only)")
        return

    # -- the sampler -------------------------------------------------------------
    div = prior.sigma_divide
    t_frames, c = prior.state_shape
    h, w = real["truth_norm"].shape[-2:]
    n_lab = video_label_dim(cfg)
    if real["truth_norm"].shape[1] != t_frames or real["labels"].shape[-1] != n_lab:
        raise SystemExit(
            f"[gen] the real windows have {real['truth_norm'].shape[1]} frames and "
            f"{real['labels'].shape[-1]} labels per frame; the model takes {t_frames} "
            f"and {n_lab}. They were written for another configuration (frames, "
            "label_vars or tidal_labels): rebuild them with this model's config.")
    guard = not args.no_guard
    sampler_meta: dict = {"sampler": args.sampler, "guard": guard}
    doy_clamp = None
    if args.doy_clamp is not None:
        doy_clamp = [float(min(args.doy_clamp)), float(max(args.doy_clamp))]
        real = dict(real)
        real["doy_net"] = np.clip(real["doy"], *doy_clamp).astype(real["doy"].dtype)
        moved = float(np.mean(real["doy_net"] != real["doy"]))
        print(f"[gen] year fraction given to the network clipped to {doy_clamp}: "
              f"{100 * moved:.0f} % of the frames moved (true range "
              f"{float(real['doy'].min()):.3f}..{float(real['doy'].max()):.3f})")
        sampler_meta["doy_clamp"] = doy_clamp
    plan = k_node = None
    if args.sampler == "two_stage":
        nodes = sorted({float(v) for v in args.nodes.split(",") if v} | {div}, reverse=True)
        plan = plan_from_cfg(cfg, prior, nodes=nodes, device=device)
        k_node = plan.index(div)
        sampler_meta.update({
            "nodes": {str(v): i for v, i in plan.node.items()}, "trunk_node": plan.trunk,
            "trunk_sigma": float(plan.sigmas[plan.trunk]), "switch_node": k_node,
            "sigmas": [float(v) for v in plan.sigmas], "gammas": plan.gammas(k_node),
            "num_steps": cfg.sampler_steps, "s_churn": cfg.s_churn, "s_noise": cfg.s_noise,
            "nfe": 2 * plan.n - 1})
    elif args.sampler == "asis":
        heun_kw = dict(num_steps=cfg.sampler_steps, sigma_min=cfg.sigma_min,
                       sigma_max=cfg.sigma_max, rho=cfg.rho, s_churn=cfg.s_churn,
                       s_noise=cfg.s_noise, s_tmin=cfg.s_tmin, s_tmax=cfg.s_tmax)
        sampler_meta.update({**heun_kw, "s_tmax": str(cfg.s_tmax),
                             "nfe": 2 * cfg.sampler_steps - 1, "guard": False})
    else:
        sampler_meta.update({"steps": args.vp_steps, "corrections": args.corrections,
                             "tau": args.tau, "nfe": args.vp_steps * (1 + args.corrections)})

    batches = make_batches(n, k, batch, per_window=args.sampler == "asis")
    key = {"sampler": sampler_meta, "seed": args.seed, "n": int(n), "k": int(k),
           "batch": int(batch), "starts": [int(s) for s in real["starts"]],
           "pos": real["pos"].tolist(), "prior": prior.meta(),
           "trunk_from": args.trunk_from}
    sdir = shard_dir(args.out_dir, size, key)

    trunk_in = None
    if args.trunk_from:
        if args.sampler != "two_stage":
            raise SystemExit("--trunk-from needs --sampler two_stage")
        tp = args.trunk_from
        if os.path.isdir(tp):
            tp = os.path.join(tp, f"trunk_{size}.npz")
        z = np.load(tp)
        tm = json.loads(str(z["meta"]))
        same_grid = np.allclose(tm["sigmas"][: plan.trunk + 1],
                                sampler_meta["sigmas"][: plan.trunk + 1], rtol=1e-6)
        if (not same_grid or tm["trunk_node"] != plan.trunk or tm["seed"] != args.seed
                or not np.array_equal(z["starts"], real["starts"])
                or not np.array_equal(z["pos"], real["pos"]) or z["x_trunk"].shape[1] < k
                or tm.get("doy_clamp") != doy_clamp):
            raise SystemExit(f"[gen] {tp} was made on another grid, seed, window set "
                             "or --doy-clamp")
        trunk_in = z["x_trunk"]                                   # (N, K, T, C, H, W)
        sampler_meta["trunk_from"] = tp
        sampler_meta["trunk_step_large"] = tm.get("step_large")
        if tm.get("step_large") != prior.step_large:
            print(f"[warn] the trunk was made by the large expert at step "
                  f"{tm.get('step_large')}, this run loaded step {prior.step_large}")

    print(f"[gen] {'two experts, switch at ' + str(div) if prior.two_experts else 'single network'}; "
          f"{n} windows x {k} members x {t_frames} frames x {c} channels at {h}x{w}; "
          f"sampler {args.sampler} ({sampler_meta['nfe']} network calls per sample), "
          f"{len(batches)} batches of <= {batch}")

    calls = None
    t0 = time.time()
    done_before = 0
    for bi, rows in enumerate(batches):
        gpath = os.path.join(sdir, f"gen_{bi:05d}.npy")
        tpath = os.path.join(sdir, f"trunk_{bi:05d}.npy")
        if os.path.exists(gpath) and (not args.save_trunk or os.path.exists(tpath)):
            done_before += 1
            continue
        if args.sampler == "two_stage":
            tr = (None if trunk_in is None
                  else np.stack([trunk_in[i, j] for i, j in rows]))
            x, x_t, calls = two_stage_rows(prior, plan, k_node, real, rows, device,
                                           args.seed, s_noise=cfg.s_noise, trunk=tr,
                                           want_trunk=args.save_trunk, guard=guard)
            if args.save_trunk:
                _atomic_save(tpath, x_t)
        else:
            ctx = rows_ctx(real, rows, device)
            shape = (len(rows), t_frames, c, h, w)
            if args.sampler == "asis":
                # diffusion.sample_video's seeding: one generator per member batch
                i0, j0 = rows[0]
                g = torch.Generator(device=device)
                g.manual_seed(args.seed + 1000 * int(real["starts"][i0]) + j0 // batch)
                d = prior.denoiser(ctx, "auto", guard=False)
                x = heun_sampler_video(d, shape, generator=g, device=device, **heun_kw)
            else:
                from sda.vpsde import vp_sample
                d = prior.denoiser(ctx, "auto", guard=guard)
                x = vp_sample(d, shape, steps=args.vp_steps, corrections=args.corrections,
                              tau=args.tau, generator=seeded(device, args.seed, bi, 3),
                              device=device)
            calls = {"auto": d.summary()}
            x = x.float().cpu().numpy()
        _atomic_save(gpath, x)
        made = bi + 1 - done_before
        el = time.time() - t0
        print(f"  batch {bi + 1}/{len(batches)} ({len(rows)} samples) "
              f"{el / made:.1f} s/batch, about {el / made * (len(batches) - bi - 1) / 60:.0f} "
              f"min left", flush=True)
    if done_before:
        print(f"[gen] {done_before} batches were already on disk")

    # -- merge ---------------------------------------------------------------------
    gen = np.empty((n, k, t_frames, c, h, w), dtype=np.float32)
    trunk_out = np.empty_like(gen) if args.save_trunk else None
    for bi, rows in enumerate(batches):
        x = np.load(os.path.join(sdir, f"gen_{bi:05d}.npy"))
        xt = np.load(os.path.join(sdir, f"trunk_{bi:05d}.npy")) if args.save_trunk else None
        for r, (i, j) in enumerate(rows):
            gen[i, j] = x[r]
            if xt is not None:
                trunk_out[i, j] = xt[r]
    meta.update({"k": int(k), "batch": int(batch), "prior": prior.meta(),
                 "sampler": sampler_meta, "calls": calls,
                 "seconds": round(time.time() - t0, 1),
                 "small": args.small or args.single, "large": args.large})
    base["config_small"] = json.dumps(prior.cfg_small.as_dict())
    base["config_large"] = json.dumps(prior.cfg_large.as_dict() if prior.two_experts else None)
    _atomic_savez(out_path, gen_norm=gen, meta=json.dumps(meta), **base)
    print(f"[gen] wrote {out_path}  gen_norm {gen.shape}")
    if args.save_trunk:
        tmeta = {"sigmas": sampler_meta["sigmas"], "trunk_node": plan.trunk,
                 "trunk_sigma": sampler_meta["trunk_sigma"], "seed": args.seed,
                 "step_large": prior.step_large, "large": args.large,
                 "doy_clamp": doy_clamp}
        tp = os.path.join(args.out_dir, f"trunk_{size}.npz")
        _atomic_savez(tp, x_trunk=trunk_out, starts=real["starts"], pos=real["pos"],
                      meta=json.dumps(tmeta))
        print(f"[gen] wrote {tp} (state at sigma {tmeta['trunk_sigma']:g})")
    if not args.keep_shards:
        for f in os.listdir(sdir):
            os.remove(os.path.join(sdir, f))
        os.rmdir(sdir)


if __name__ == "__main__":
    main()
